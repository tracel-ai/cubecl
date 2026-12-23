use alloc::string::String;
use alloc::vec::Vec;
use cubecl_common::device::{DeviceId, ServiceId};
use cubecl_environment::stream::StreamId;

use crate::kernel::BufferIOAttr;
use crate::server::{Collective, CubeCount, KernelArguments, KernelResource, TransportProvider};

/// Names one [`Execution`] among those issued while the process was observed.
///
/// Minted only while an observer is installed, so an unobserved run pays nothing for it.
///
/// # Guarantees
///
/// Unique for the process's lifetime, and increasing in the order they were minted, which is
/// the order executions were issued on each thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExecutionId(u64);

impl ExecutionId {
    /// An id greater than every one minted before it.
    pub(crate) fn mint() -> Self {
        use core::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// Something the runtime was asked to run, as an observer is told of it: on the thread that
/// issued it, before it was submitted.
///
/// A record rather than a callback per kind, so an observer keeps what it was told and walks it
/// later: a communication's per-device cost is the walk over its parts filtered by device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Execution {
    /// This execution.
    pub id: ExecutionId,
    /// The execution this one is part of: the communication a part belongs to, or the
    /// [`ExecutionScope`](super::ExecutionScope) open on the issuing thread.
    pub parent: Option<ExecutionId>,
    /// What runs.
    pub kind: ExecutionKind,
}

/// What an [`Execution`] runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionKind {
    /// A kernel, named as it names itself. Pass the name through
    /// [`TypeNameFormatLevel::format`](crate::config::TypeNameFormatLevel::format) to shorten it.
    Kernel {
        /// Where it runs.
        place: ExecutionPlace,
        /// The kernel's name.
        name: &'static str,
        /// What it is launched over and with.
        shape: LaunchShape,
    },
    /// A collective or a transfer, as its caller asked for it. It has no place of its own: a
    /// native collective runs once per member, and an emulated one is the transfers and kernels
    /// issued under it, each placed.
    Communication(Communication),
    /// One device's share of its parent communication, on that device's collective or transfer
    /// stream.
    Part {
        /// Where it runs.
        place: ExecutionPlace,
    },
    /// A compute stream reaching the point where it needs what it awaits.
    Wait {
        /// The compute stream that waits.
        place: ExecutionPlace,
        /// What it waits for.
        awaits: WaitTarget,
    },
}

/// The grid and buffers of one kernel launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchShape {
    /// The cubes along each axis, or `None` when the device reads them from a buffer.
    pub cube_count: Option<[u32; 3]>,
    /// The buffers bound, in binding order.
    pub bindings: Vec<LaunchBinding>,
}

/// One buffer a kernel launch binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchBinding {
    /// The bytes bound.
    pub size_bytes: u64,
    /// What the caller declared the kernel does with them.
    pub io: BufferIOAttr,
    /// The device owning the buffer, when it is not the launching one.
    pub peer: Option<DeviceId>,
}

impl LaunchShape {
    /// The shape of a launch over `count` with `arguments`, whose `Peer` arguments of the
    /// launching device are already bound as buffers.
    pub(crate) fn new(count: &CubeCount, arguments: &KernelArguments) -> Self {
        let cube_count = match count {
            CubeCount::Static(x, y, z) => Some([*x, *y, *z]),
            CubeCount::Dynamic(_) => None,
        };
        let bindings = arguments
            .resources
            .iter()
            .enumerate()
            .map(|(position, resource)| {
                let declared = arguments.declared_io.get(position);
                LaunchBinding::new(resource, declared.copied())
            })
            .collect();

        Self {
            cube_count,
            bindings,
        }
    }
}

impl LaunchBinding {
    fn new(resource: &KernelResource, declared: Option<BufferIOAttr>) -> Self {
        let (binding, peer) = match resource {
            KernelResource::Buffer(binding) => (binding, None),
            KernelResource::TensorMap(map) => (&map.binding, None),
            KernelResource::Peer(peer) => (peer.binding(), Some(peer.binding().service.device)),
        };

        Self {
            size_bytes: binding.size_in_used(),
            io: declared.unwrap_or(BufferIOAttr::ReadWrite),
            peer,
        }
    }
}

/// Where an execution runs: a device, and which of its streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExecutionPlace {
    /// The device, with the runtime serving it: two runtimes can number their devices alike.
    pub service: ServiceId,
    /// The stream on it.
    pub stream: StreamRole,
}

/// Which stream of a device an execution runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamRole {
    /// A compute stream, the one kernels are launched on.
    Compute(StreamId),
    /// The stream the device's collectives run on.
    Collective,
    /// The stream the device's transfers to and from its peers run on.
    Transfer,
}

/// Data moved between devices, as its caller asked for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Communication {
    /// A collective over a group of devices.
    Collective {
        /// Which collective.
        operation: Collective,
        /// The group's devices with their runtime, rank `i` at position `i`.
        members: Vec<ServiceId>,
        /// The size of one member's source: the root's for a broadcast.
        bytes: u64,
        /// How it runs.
        path: CollectivePath,
    },
    /// One buffer copied from one device to another.
    Transfer {
        /// The device holding the source, with its runtime.
        from: ServiceId,
        /// The device receiving it, with its runtime.
        to: ServiceId,
        /// The size of the buffer.
        bytes: u64,
        /// How the bytes travel.
        route: TransferRoute,
    },
}

/// How a collective runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollectivePath {
    /// Over the runtime's device transport, one part per member.
    Native(TransportProvider),
    /// Without one: transfers and kernels issued by the caller, each a child of the collective.
    Emulated {
        /// Why the device transport does not run it.
        why: String,
    },
    /// Not at all: a [`CommunicationSkipGuard`](crate::benchmark::CommunicationSkipGuard) holds
    /// one of its devices, so the collective was checked and queued nothing.
    Skipped,
}

/// How a transfer's bytes travel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(serializable, derive(serde::Serialize, serde::Deserialize))]
pub enum TransferRoute {
    /// Device to device, over the runtime's device transport, as a send part and a receive part.
    Device,
    /// Read back to the host and written to the destination. The read blocks the issuing thread,
    /// so it has no part: its cost is host time.
    Host,
}

/// What a [`Wait`](ExecutionKind::Wait) waits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaitTarget {
    /// One part, on another stream of the same device.
    Part(ExecutionId),
    /// Every collective queued on the device so far, so its time belongs to the last part issued
    /// on that device.
    QueuedCollectives,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{Handle, PeerAccess, PeerBinding, PeerMemory};

    #[test]
    fn an_id_is_greater_than_every_one_minted_before_it() {
        let before = ExecutionId::mint();
        assert!(ExecutionId::mint() > before);
    }

    fn handle(device: u16, size_bytes: u64) -> Handle {
        let service = ServiceId::of::<()>(DeviceId::new(0, device));
        Handle::new(service, StreamId { value: 0 }, size_bytes)
    }

    #[test]
    fn a_dynamic_grid_has_no_cube_count() {
        let count = CubeCount::Dynamic(handle(0, 12).to_binding());

        let shape = LaunchShape::new(&count, &KernelArguments::default());

        assert_eq!(shape.cube_count, None);
    }

    #[test]
    fn an_undeclared_buffer_is_read_and_written() {
        let arguments = KernelArguments::new().with_buffer(handle(0, 64).to_binding());

        let shape = LaunchShape::new(&CubeCount::Static(1, 2, 3), &arguments);

        assert_eq!(
            shape.bindings,
            [LaunchBinding {
                size_bytes: 64,
                io: BufferIOAttr::ReadWrite,
                peer: None,
            }]
        );
    }

    #[test]
    fn a_peer_buffer_is_listed_with_its_owner() {
        let mut shared = handle(1, 64);
        shared.peer = Some(PeerMemory::new(shared.to_binding().memory, 0x1000));
        let binding = PeerBinding::new(shared.to_binding(), PeerAccess::Memory)
            .expect("the buffer should be shared");
        let mut arguments = KernelArguments::default();
        arguments.resources.push(KernelResource::Peer(binding));

        let shape = LaunchShape::new(&CubeCount::Static(1, 1, 1), &arguments);

        assert_eq!(shape.bindings[0].peer, Some(DeviceId::new(0, 1)));
    }
}
