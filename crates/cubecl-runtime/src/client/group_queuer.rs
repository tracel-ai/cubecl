use super::{
    Client,
    collective_queuer::{CollectiveQueuer, PEER_ORDER, expect_whole_elements},
    communication_issuer::CommunicationIssuer,
    exchange::{CollectiveRun, Exchange, InPlaceUse},
    group::{ClientGroup, MemberBuffers},
    part::MemberPart,
};
use crate::{
    logging::{CollectivePath, ExecutionScope},
    server::{Collective, CollectiveBuffer, Handle, Overlap},
};
use alloc::vec::Vec;
use cubecl_common::device::DeviceId;
use cubecl_ir::ElemType;

/// Checks and queues the parts of the collectives over a [`ClientGroup`], on every member at
/// once or member by member.
pub struct GroupQueuer<'a> {
    group: &'a ClientGroup,
}

impl<'a> GroupQueuer<'a> {
    pub fn new(group: &'a ClientGroup) -> Self {
        Self { group }
    }

    /// Checks every member's part of `exchange`, with sources of one size, then queues them all.
    pub fn exchange(&self, exchange: Exchange, buffers: Vec<MemberBuffers>) {
        let collective = exchange.collective();
        self.expect_parts(collective, buffers.len());
        let src = buffers[0].src.size_in_used();
        expect_sizes(
            collective,
            CollectiveBuffer::Source,
            buffers.iter().map(|it| &it.src),
            src,
        );
        for (rank, buffers) in buffers.iter().enumerate() {
            self.expect_part(exchange, rank, buffers);
            expect_shareable(collective, rank, &buffers.src);
            expect_shareable(collective, rank, &buffers.dst);
        }
        self.queue(
            collective,
            src,
            buffers,
            |_, client, buffers, device_ids| {
                CollectiveQueuer::new(client).queue_exchange(exchange, buffers, device_ids);
            },
        );
    }

    /// Checks a broadcast of `src` into every member's `dst`, then queues it.
    pub fn broadcast(&self, src: Handle, dst: Vec<Handle>) {
        let collective = Collective::Broadcast;
        self.expect_parts(collective, dst.len());
        let root = self.root_of(&src);
        self.expect_member_buffers(collective, root, &src, &dst[root], InPlaceUse::Allowed);
        expect_shareable(collective, root, &src);
        for (member, dst) in dst.iter().enumerate() {
            self.expect_on_member(member, dst);
            expect_shareable(collective, member, dst);
        }
        expect_sizes(
            collective,
            CollectiveBuffer::Destination,
            dst.iter(),
            src.size_in_used(),
        );

        let root_id = self.group.device_ids()[root];
        let bytes = src.size_in_used();
        self.queue(collective, bytes, dst, |member, client, dst, device_ids| {
            let src = (member == root).then(|| src.clone());
            CollectiveQueuer::new(client).queue_broadcast(src, dst, root_id, device_ids)
        });
    }

    /// Every member's part of `exchange` over sources of `bytes`, recorded once.
    pub fn parts(&self, exchange: Exchange, bytes: u64) -> Vec<MemberPart> {
        self.expect_exchange_reduces(exchange);
        let run = self.record(exchange.collective(), bytes);
        (0..self.group.clients().len())
            .map(|rank| MemberPart::new(self.group.clone(), rank, exchange, bytes, run))
            .collect()
    }

    /// Checks and queues member `rank`'s part of `exchange` over sources of `bytes`, run as
    /// `run` decided, then hands it to its device at once.
    pub fn queue_part(
        &self,
        rank: usize,
        exchange: Exchange,
        bytes: u64,
        run: CollectiveRun,
        buffers: MemberBuffers,
    ) {
        expect_size(
            exchange.collective(),
            CollectiveBuffer::Source,
            rank,
            &buffers.src,
            bytes,
        );
        self.expect_part(exchange, rank, &buffers);
        let CollectiveRun::Native { recorded } = run else {
            return;
        };
        let _collective = ExecutionScope::under(recorded);
        let client = &self.group.clients()[rank];
        CollectiveQueuer::new(client).queue_exchange(
            exchange,
            buffers,
            self.group.device_ids().to_vec(),
        );
        client.device().flush_queue();
    }
}

impl GroupQueuer<'_> {
    /// The member whose device holds `src`.
    fn root_of(&self, src: &Handle) -> usize {
        self.group
            .clients()
            .iter()
            .position(|client| client.service_id() == src.service)
            .unwrap_or_else(|| {
                panic!(
                    "a broadcast's source is on {}, which is no member's device",
                    src.service
                )
            })
    }

    /// Checks member `rank`'s buffers: on its device, apart unless the collective runs in place,
    /// and sized for its source.
    fn expect_part(&self, exchange: Exchange, rank: usize, buffers: &MemberBuffers) {
        let collective = exchange.collective();
        self.expect_exchange_reduces(exchange);
        self.expect_member_buffers(
            collective,
            rank,
            &buffers.src,
            &buffers.dst,
            exchange.in_place_use(),
        );
        let src = buffers.src.size_in_used();
        self.expect_chunks(exchange, src);
        let dst = exchange.destination_bytes(src, self.member_count());
        expect_reduced_elements(exchange, dst);
        expect_size(
            collective,
            CollectiveBuffer::Destination,
            rank,
            &buffers.dst,
            dst,
        );
    }

    fn member_count(&self) -> u64 {
        self.group.clients().len() as u64
    }

    fn expect_parts(&self, collective: Collective, parts: usize) {
        let members = self.group.clients().len();
        assert!(
            parts == members,
            "{collective} over {members} members takes one part each, not {parts}"
        );
    }

    /// Checks the members reduce the element type `exchange` reduces, when it reduces.
    fn expect_exchange_reduces(&self, exchange: Exchange) {
        if let Some(reduction) = exchange.reduction() {
            self.expect_reduces(exchange.collective(), reduction.dtype);
        }
    }

    fn expect_reduces(&self, collective: Collective, dtype: ElemType) {
        assert!(
            self.group.reduces(dtype),
            "{collective} on {} cannot reduce {dtype:?}",
            self.group.clients()[0].name()
        );
    }

    /// Checks a source of `size` bytes splits evenly over the members, when `exchange` cuts its
    /// source into chunks.
    fn expect_chunks(&self, exchange: Exchange, size: u64) {
        if !exchange.is_chunked() {
            return;
        }
        let members = self.member_count();
        let collective = exchange.collective();
        assert!(
            size.is_multiple_of(members),
            "{collective} over {members} members cannot split {size} bytes evenly"
        );
    }

    /// Checks a member's source and destination are on its device, and apart unless the
    /// collective runs in place on exactly the same bytes.
    fn expect_member_buffers(
        &self,
        collective: Collective,
        member: usize,
        src: &Handle,
        dst: &Handle,
        in_place: InPlaceUse,
    ) {
        self.expect_on_member(member, src);
        self.expect_on_member(member, dst);
        expect_apart(collective, member, src, dst, in_place);
    }

    fn expect_on_member(&self, member: usize, handle: &Handle) {
        let device = self.group.clients()[member].service_id();
        assert!(
            handle.service == device,
            "member {member}'s buffer is on {}, not on its device {device}",
            handle.service
        );
    }

    /// Decides whether `collective` over the group runs, setting the group up when it does, and
    /// records it with `bytes` per member.
    fn record(&self, collective: Collective, bytes: u64) -> CollectiveRun {
        let first = &self.group.clients()[0];
        let device_ids = self.group.device_ids();
        let issuer = CommunicationIssuer::new(first);
        if self.group.discards_communication() {
            issuer.issue_collective(collective, device_ids, bytes, CollectivePath::Skipped);
            return CollectiveRun::Skipped;
        }
        // Outside any lock: setting the group up takes the peer-ordering lock itself.
        CollectiveQueuer::new(first).prepare(collective, device_ids.to_vec());
        let recorded = issuer.issue_collective(
            collective,
            device_ids,
            bytes,
            CollectivePath::Native(self.group.transport().provider),
        );
        CollectiveRun::Native { recorded }
    }

    /// Prepares every member, then queues each member's part before anything else can queue.
    fn queue<Part>(
        &self,
        collective: Collective,
        bytes: u64,
        parts: Vec<Part>,
        mut queue_part: impl FnMut(usize, &Client, Part, Vec<DeviceId>),
    ) {
        let CollectiveRun::Native { recorded } = self.record(collective, bytes) else {
            return;
        };
        let _collective = ExecutionScope::under(recorded);
        let _order = PEER_ORDER.lock();
        let clients = self.group.clients();
        for (member, (client, part)) in clients.iter().zip(parts).enumerate() {
            queue_part(member, client, part, self.group.device_ids().to_vec());
        }
        // A part waits in its client's queue until flushed, and a member blocked reading its
        // result would wait on a peer whose part never reached the device.
        for client in clients {
            client.device().flush_queue();
        }
    }
}

/// Checks the bytes an exchange reduces cut into whole elements of its type, when it reduces.
fn expect_reduced_elements(exchange: Exchange, bytes: u64) {
    if let Some(reduction) = exchange.reduction() {
        expect_whole_elements(exchange.collective(), reduction.dtype, bytes);
    }
}

/// Checks a member's source and destination are disjoint, or exactly the same bytes where the
/// collective runs in place.
fn expect_apart(
    collective: Collective,
    member: usize,
    src: &Handle,
    dst: &Handle,
    in_place: InPlaceUse,
) {
    let overlap = src.overlap(dst);
    assert!(
        matches!(
            (overlap, in_place),
            (Overlap::Disjoint, _) | (Overlap::Same, InPlaceUse::Allowed)
        ),
        "member {member}'s {collective} source and destination should be disjoint, or the same \
         bytes where it runs in place, not {overlap:?}"
    );
}

/// The server refuses memory that is not shareable too, but only on its own member: the others
/// would wait in the collective for it forever.
fn expect_shareable(collective: Collective, member: usize, handle: &Handle) {
    assert!(
        handle.memory.is_shareable(),
        "member {member}'s {collective} buffer is imported host memory, which collectives refuse"
    );
}

fn expect_sizes<'h>(
    collective: Collective,
    buffer: CollectiveBuffer,
    handles: impl Iterator<Item = &'h Handle>,
    expected: u64,
) {
    for (member, handle) in handles.enumerate() {
        expect_size(collective, buffer, member, handle, expected);
    }
}

fn expect_size(
    collective: Collective,
    buffer: CollectiveBuffer,
    member: usize,
    handle: &Handle,
    expected: u64,
) {
    let size = handle.size_in_used();
    assert!(
        size == expected,
        "member {member}'s {collective} {buffer} holds {size} bytes where it needs {expected}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_management::{IMPORTED_POOL_POS, MemoryLocation};
    use cubecl_common::device::ServiceId;
    use cubecl_environment::stream::StreamId;

    fn handle(size: u64) -> Handle {
        let service = ServiceId::of::<()>(DeviceId::new(0, 0));
        Handle::new(service, StreamId::current(), size)
    }

    #[test]
    fn a_buffer_of_the_size_expected_fits() {
        expect_size(
            Collective::AllGather,
            CollectiveBuffer::Source,
            0,
            &handle(64),
            64,
        );
    }

    #[test]
    #[should_panic(expected = "holds 32 bytes where it needs 64")]
    fn a_buffer_of_another_size_is_refused() {
        expect_size(
            Collective::AllGather,
            CollectiveBuffer::Source,
            0,
            &handle(32),
            64,
        );
    }

    #[test]
    fn device_memory_is_shareable() {
        expect_shareable(Collective::AllGather, 0, &handle(64));
    }

    #[test]
    #[should_panic(expected = "imported host memory")]
    fn imported_memory_is_refused() {
        let imported = handle(64);
        imported
            .memory
            .descriptor()
            .update_location(MemoryLocation::new(IMPORTED_POOL_POS, 0, 0));
        expect_shareable(Collective::AllGather, 0, &imported);
    }

    #[test]
    fn distinct_buffers_are_apart() {
        expect_apart(
            Collective::AllGather,
            0,
            &handle(64),
            &handle(64),
            InPlaceUse::Refused,
        );
    }

    #[test]
    fn one_buffer_runs_in_place_where_allowed() {
        let buffer = handle(64);
        expect_apart(
            Collective::AllReduce,
            0,
            &buffer,
            &buffer,
            InPlaceUse::Allowed,
        );
    }

    #[test]
    #[should_panic(expected = "should be disjoint")]
    fn one_buffer_is_refused_where_in_place_is_refused() {
        let buffer = handle(64);
        expect_apart(
            Collective::AllGather,
            0,
            &buffer,
            &buffer,
            InPlaceUse::Refused,
        );
    }
}
