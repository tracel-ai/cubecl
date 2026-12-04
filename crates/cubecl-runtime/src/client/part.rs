use super::{
    exchange::{CollectiveRun, Exchange},
    group::{ClientGroup, MemberBuffers},
    group_queuer::GroupQueuer,
};

/// One member's part of a collective over a [`ClientGroup`], made by [`ClientGroup::parts`] and
/// queued by that member.
///
/// The members wait for each other on their devices, so every part is queued, and in one order on
/// every member, which is the caller's to keep: the order the parts were made does not set it.
#[must_use = "every member queues its part, or its peers wait for it forever"]
pub struct MemberPart {
    group: ClientGroup,
    rank: usize,
    exchange: Exchange,
    bytes: u64,
    run: CollectiveRun,
}

impl MemberPart {
    /// Checks and queues this member's part, then hands it to its device at once: the peers
    /// queueing theirs wait in it on their devices until it arrives.
    ///
    /// # Assumptions
    ///
    /// - Every buffer fits this member's part: on its device, and of the size the part takes,
    ///   the source of the size its collective was recorded with.
    /// - The source and destination are disjoint, or the very same bytes for a collective that
    ///   runs in place.
    /// - A source the collective cuts into chunks splits evenly over the members.
    ///
    /// # Guarantees
    ///
    /// - The part is checked against this member's own buffers before it is queued.
    /// - A part queued with an [imported](super::Client::import_host_memory) buffer fails: its
    ///   destination carries
    ///   [`IoError::HostMemoryRefused`](crate::server::IoError::HostMemoryRefused).
    ///
    /// # Panics
    ///
    /// When the buffers break the Assumptions. Peers that queued their parts are left waiting.
    pub fn queue(self, buffers: MemberBuffers) {
        GroupQueuer::new(&self.group).queue_part(
            self.rank,
            self.exchange,
            self.bytes,
            self.run,
            buffers,
        );
    }
}

impl MemberPart {
    /// Member `rank`'s part of `exchange` over `group`, over sources of `bytes`, run as `run`
    /// decided.
    pub(crate) fn new(
        group: ClientGroup,
        rank: usize,
        exchange: Exchange,
        bytes: u64,
        run: CollectiveRun,
    ) -> Self {
        Self {
            group,
            rank,
            exchange,
            bytes,
            run,
        }
    }
}

impl core::fmt::Debug for MemberPart {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MemberPart")
            .field("rank", &self.rank)
            .field("exchange", &self.exchange)
            .field("bytes", &self.bytes)
            .field("run", &self.run)
            .finish()
    }
}
