//! Collectives over the clients of several devices: queued by one caller for every member at
//! once, or by each member for itself.

use super::{Client, exchange::Exchange, group_queuer::GroupQueuer, part::MemberPart};
use crate::server::{DeviceTransport, Handle, ReduceOperation, Reduction, Server};
use alloc::vec::Vec;
use cubecl_common::{device::DeviceId, device_handle::DeviceHandle};
use cubecl_ir::ElemType;
use thiserror::Error;

/// The clients of distinct devices of one runtime that run collectives together: for a caller
/// holding every member's buffers, or through [`parts`](Self::parts) for each member queueing its
/// own part.
///
/// Per-device `all_reduce` calls are not ordered against the group's collectives, and on a
/// device both use the two can hang. A member whose part fails, such as one whose source an
/// earlier failure left stale, leaves the others waiting in it and runs no later collective over
/// the group.
///
/// # Assumptions
///
/// - A collective of the group, [`all_reduce`](Self::all_reduce),
///   [`all_gather`](Self::all_gather), [`reduce_scatter`](Self::reduce_scatter),
///   [`broadcast`](Self::broadcast) or [`all_to_all`](Self::all_to_all), is handed one part per
///   member, and a broadcast's source is on a member's device.
/// - Every buffer handed to a collective fits it: on its member's device, of the size the
///   collective takes, and not [imported](Client::import_host_memory) host memory.
/// - A member's source and destination are disjoint, or the very same bytes for a collective
///   that runs in place ([`all_reduce`](Self::all_reduce), or a broadcast's root).
/// - A collective that cuts its source into chunks ([`reduce_scatter`](Self::reduce_scatter),
///   [`all_to_all`](Self::all_to_all)) is handed a source whose bytes split evenly over the
///   members. Buffers move as bytes, so a pitched handle's row padding counts toward its chunks.
/// - A collective that reduces is of an element type the members [reduce](Self::reduces).
///
/// # Guarantees
///
/// - Member `i` is rank `i`, in ascending device order.
/// - Work queued after a collective reads its result.
#[derive(Clone)]
pub struct ClientGroup {
    /// The members' clients, read by rank, and walked in rank order to queue each part.
    clients: Vec<Client>,
    /// The members' devices, read by rank, and handed whole to each member's part.
    device_ids: Vec<DeviceId>,
    transport: DeviceTransport,
}

/// One member's buffers in a collective.
#[derive(Debug)]
pub struct MemberBuffers {
    /// What the member contributes.
    pub src: Handle,
    /// Where the member's result lands.
    pub dst: Handle,
}

/// Why clients cannot form a [`ClientGroup`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ClientGroupError {
    /// There are no clients.
    #[error("a client group needs at least one client")]
    Empty,
    /// The device handle blocks the caller, which collectives cannot run on.
    #[error("collectives cannot run on a blocking device handle")]
    BlockingDeviceHandle,
    /// The clients run different runtimes, which share no transport.
    #[error("the clients run different runtimes")]
    MixedRuntimes,
    /// The runtime has no transport between its devices.
    #[error("{runtime} has no transport between its devices")]
    NoDeviceTransport {
        /// The runtime's name.
        runtime: &'static str,
    },
    /// The devices are not in strictly ascending order, so a member would not be its rank, or a
    /// device would hold two ranks.
    #[error("the devices are not in strictly ascending order: {devices:?}")]
    NotAscending {
        /// The devices, in the order given.
        devices: Vec<DeviceId>,
    },
}

impl ClientGroup {
    /// A group of `clients`, one per member.
    ///
    /// # Errors
    ///
    /// When there are none, when the device handle blocks, when they mix runtimes, when their
    /// devices are not in strictly ascending order, and when their runtime has no device
    /// transport.
    pub fn new(clients: Vec<Client>) -> Result<Self, ClientGroupError> {
        let first = clients.first().ok_or(ClientGroupError::Empty)?;
        if DeviceHandle::<dyn Server>::is_blocking() {
            return Err(ClientGroupError::BlockingDeviceHandle);
        }
        let runtime = first.service_id().service;
        if clients
            .iter()
            .any(|client| client.service_id().service != runtime)
        {
            return Err(ClientGroupError::MixedRuntimes);
        }
        let device_ids: Vec<DeviceId> = clients
            .iter()
            .map(|client| client.device().device_id())
            .collect();
        if !is_strictly_ascending(&device_ids) {
            return Err(ClientGroupError::NotAscending {
                devices: device_ids,
            });
        }
        let Some(transports) = clients
            .iter()
            .map(|client| client.utilities().device_transport.as_ref())
            .collect::<Option<Vec<_>>>()
        else {
            return Err(ClientGroupError::NoDeviceTransport {
                runtime: first.name(),
            });
        };
        let transport = shared_transport(&transports);
        Ok(Self {
            clients,
            device_ids,
            transport,
        })
    }

    /// The members' clients, member `i` first being rank `i`.
    pub fn clients(&self) -> &[Client] {
        &self.clients
    }

    /// The transport the members share: what runs it, and the element types every member reduces.
    pub fn transport(&self) -> &DeviceTransport {
        &self.transport
    }

    /// Whether any member's device skips communication, which makes every collective over the
    /// group skip it: a member that queues its part waits on its device for every peer.
    pub fn skips_communication(&self) -> bool {
        self.clients.iter().any(Client::skips_communication)
    }

    /// Whether any member discards communication ([`Client::discards_communication`]), which
    /// makes every collective over the group skip it.
    pub fn discards_communication(&self) -> bool {
        self.clients.iter().any(Client::discards_communication)
    }

    /// Whether the members reduce elements of `dtype` together. Every other collective moves bytes,
    /// whatever their type.
    pub fn reduces(&self, dtype: ElemType) -> bool {
        self.transport.reduces.contains(&dtype)
    }

    /// Every member's `dst` receives every member's `src` reduced by `op`. A member's `src` may be
    /// its `dst`.
    ///
    /// # Panics
    ///
    /// When the buffers or `dtype` break the [group's Assumptions](Self), before anything is
    /// queued.
    pub fn all_reduce(&self, buffers: Vec<MemberBuffers>, dtype: ElemType, op: ReduceOperation) {
        GroupQueuer::new(self).exchange(Exchange::AllReduce(Reduction { dtype, op }), buffers);
    }

    /// Every member's `dst` receives every member's `src`, concatenated in member order.
    ///
    /// # Panics
    ///
    /// When the buffers break the [group's Assumptions](Self), before anything is queued.
    pub fn all_gather(&self, buffers: Vec<MemberBuffers>) {
        GroupQueuer::new(self).exchange(Exchange::AllGather, buffers);
    }

    /// Member `i`'s `dst` receives chunk `i` of every member's `src` reduced by `op`.
    ///
    /// # Panics
    ///
    /// When the buffers or `dtype` break the [group's Assumptions](Self), before anything is
    /// queued.
    pub fn reduce_scatter(
        &self,
        buffers: Vec<MemberBuffers>,
        dtype: ElemType,
        op: ReduceOperation,
    ) {
        GroupQueuer::new(self).exchange(Exchange::ReduceScatter(Reduction { dtype, op }), buffers);
    }

    /// Every member's `dst` receives `src`, sent by the member whose device holds it. That
    /// member's `dst` may be `src`.
    ///
    /// # Panics
    ///
    /// When the buffers break the [group's Assumptions](Self), before anything is queued.
    pub fn broadcast(&self, src: Handle, dst: Vec<Handle>) {
        GroupQueuer::new(self).broadcast(src, dst);
    }

    /// Member `i`'s `dst` receives chunk `i` of every member's `src`, concatenated in member
    /// order.
    ///
    /// # Panics
    ///
    /// When the buffers break the [group's Assumptions](Self), before anything is queued.
    pub fn all_to_all(&self, buffers: Vec<MemberBuffers>) {
        GroupQueuer::new(self).exchange(Exchange::AllToAll, buffers);
    }

    /// Every member's part of one `exchange` over sources of `bytes` each, rank `i` at position
    /// `i`: for a caller that reaches each member's buffers from somewhere else, such as that
    /// device's own thread. The collective is recorded here, once, and each part belongs to it
    /// whichever thread queues it.
    ///
    /// Sets the group up on every device first, so that no part queued afterwards reaches its
    /// device before the group it runs over. Every member queues its part, and the members queue
    /// their parts of successive collectives in one order: a part dropped unqueued, or queued out
    /// of order, hangs its peers. Two callers making parts over one group agree on that order
    /// themselves.
    ///
    /// # Panics
    ///
    /// When `exchange` reduces an element type the members do not [reduce](Self::reduces).
    #[must_use = "every member queues its part, or its peers wait for it forever"]
    pub fn parts(&self, exchange: Exchange, bytes: u64) -> Vec<MemberPart> {
        GroupQueuer::new(self).parts(exchange, bytes)
    }
}

impl ClientGroup {
    /// The members' devices, member `i` first being rank `i`.
    pub(crate) fn device_ids(&self) -> &[DeviceId] {
        &self.device_ids
    }
}

/// Whether `device_ids` are in strictly ascending order, so each member is its rank and no
/// device holds two ranks.
fn is_strictly_ascending(device_ids: &[DeviceId]) -> bool {
    device_ids.windows(2).all(|pair| pair[0] < pair[1])
}

/// The transport every one of `transports` offers: its provider, and only the element types
/// every one reduces, since NCCL refuses a reduction unless every member's device supports it.
fn shared_transport(transports: &[&DeviceTransport]) -> DeviceTransport {
    let mut shared = transports[0].clone();
    for member in &transports[1..] {
        shared
            .reduces
            .retain(|dtype| member.reduces.contains(dtype));
    }
    shared
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::TransportProvider;
    use alloc::collections::BTreeSet;
    use cubecl_ir::FloatKind;

    fn transport(reduces: &[ElemType]) -> DeviceTransport {
        DeviceTransport {
            provider: TransportProvider::Nccl,
            reduces: reduces.iter().copied().collect::<BTreeSet<_>>(),
        }
    }

    #[test]
    fn a_group_of_no_client_is_empty() {
        assert_eq!(
            ClientGroup::new(Vec::new()).err(),
            Some(ClientGroupError::Empty)
        );
    }

    #[test]
    fn ascending_devices_are_strictly_ascending() {
        assert!(is_strictly_ascending(&[
            DeviceId::new(0, 0),
            DeviceId::new(0, 1)
        ]));
    }

    #[test]
    fn a_repeated_device_is_not_strictly_ascending() {
        assert!(!is_strictly_ascending(&[
            DeviceId::new(0, 1),
            DeviceId::new(0, 1)
        ]));
    }

    #[test]
    fn descending_devices_are_not_strictly_ascending() {
        assert!(!is_strictly_ascending(&[
            DeviceId::new(0, 1),
            DeviceId::new(0, 0)
        ]));
    }

    #[test]
    fn shared_transport_reduces_what_every_member_reduces() {
        let f32 = ElemType::Float(FloatKind::F32);
        let f16 = ElemType::Float(FloatKind::F16);
        let first = transport(&[f32, f16]);
        let second = transport(&[f32]);
        let shared = shared_transport(&[&first, &second]);
        assert_eq!(shared.reduces, transport(&[f32]).reduces);
    }
}
