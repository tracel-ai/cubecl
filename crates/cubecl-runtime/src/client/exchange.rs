use crate::{
    logging::ExecutionId,
    server::{Collective, Reduction},
};

/// A collective every member contributes a source to and receives a destination from, as
/// [`ClientGroup`](super::ClientGroup)'s methods of the same name run it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exchange {
    /// [`ClientGroup::all_reduce`](super::ClientGroup::all_reduce).
    AllReduce(Reduction),
    /// [`ClientGroup::all_gather`](super::ClientGroup::all_gather).
    AllGather,
    /// [`ClientGroup::reduce_scatter`](super::ClientGroup::reduce_scatter).
    ReduceScatter(Reduction),
    /// [`ClientGroup::all_to_all`](super::ClientGroup::all_to_all).
    AllToAll,
}

impl Exchange {
    /// The collective the exchange runs.
    pub(crate) fn collective(self) -> Collective {
        match self {
            Self::AllReduce(_) => Collective::AllReduce,
            Self::AllGather => Collective::AllGather,
            Self::ReduceScatter(_) => Collective::ReduceScatter,
            Self::AllToAll => Collective::AllToAll,
        }
    }

    /// The reduction the exchange runs, for the two that reduce.
    pub(crate) fn reduction(self) -> Option<Reduction> {
        match self {
            Self::AllReduce(reduction) | Self::ReduceScatter(reduction) => Some(reduction),
            Self::AllGather | Self::AllToAll => None,
        }
    }

    /// Whether a member's source and destination may be the same bytes.
    pub(crate) fn in_place_use(self) -> InPlaceUse {
        match self {
            Self::AllReduce(_) => InPlaceUse::Allowed,
            Self::AllGather | Self::ReduceScatter(_) | Self::AllToAll => InPlaceUse::Refused,
        }
    }

    /// Whether a member's source is cut into one chunk per member.
    pub(crate) fn is_chunked(self) -> bool {
        matches!(self, Self::ReduceScatter(_) | Self::AllToAll)
    }

    /// The bytes a member's destination holds, for a source of `src_bytes` over
    /// `member_count` members.
    pub(crate) fn destination_bytes(self, src_bytes: u64, member_count: u64) -> u64 {
        match self {
            Self::AllReduce(_) | Self::AllToAll => src_bytes,
            Self::AllGather => src_bytes * member_count,
            Self::ReduceScatter(_) => src_bytes / member_count,
        }
    }
}

/// Whether a collective may run with a member's source and destination on the same bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InPlaceUse {
    Allowed,
    Refused,
}

/// How a collective over a [`ClientGroup`](super::ClientGroup) runs, decided once when it was
/// recorded.
#[derive(Debug, Clone, Copy)]
pub enum CollectiveRun {
    /// Over the device transport, its parts under the collective recorded while observed.
    Native { recorded: Option<ExecutionId> },
    /// Not at all: a member's device skips communication.
    Skipped,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::ReduceOperation;
    use cubecl_ir::{ElemType, FloatKind};

    fn sum() -> Reduction {
        Reduction {
            dtype: ElemType::Float(FloatKind::F32),
            op: ReduceOperation::Sum,
        }
    }

    #[test]
    fn all_reduce_destination_holds_the_source() {
        assert_eq!(Exchange::AllReduce(sum()).destination_bytes(64, 4), 64);
    }

    #[test]
    fn all_gather_destination_holds_every_source() {
        assert_eq!(Exchange::AllGather.destination_bytes(64, 4), 256);
    }

    #[test]
    fn reduce_scatter_destination_holds_one_chunk() {
        assert_eq!(Exchange::ReduceScatter(sum()).destination_bytes(64, 4), 16);
    }

    #[test]
    fn all_to_all_destination_holds_the_source() {
        assert_eq!(Exchange::AllToAll.destination_bytes(64, 4), 64);
    }

    #[test]
    fn all_reduce_runs_in_place() {
        assert_eq!(
            Exchange::AllReduce(sum()).in_place_use(),
            InPlaceUse::Allowed
        );
    }

    #[test]
    fn all_gather_refuses_to_run_in_place() {
        assert_eq!(Exchange::AllGather.in_place_use(), InPlaceUse::Refused);
    }

    #[test]
    fn all_to_all_cuts_its_source() {
        assert!(Exchange::AllToAll.is_chunked());
    }

    #[test]
    fn all_gather_keeps_its_source_whole() {
        assert!(!Exchange::AllGather.is_chunked());
    }

    #[test]
    fn reductions_reduce() {
        assert_eq!(Exchange::ReduceScatter(sum()).reduction(), Some(sum()));
    }
}
