//! How many stages a walk keeps in flight ([`Pipelining`]), how a contraction loads its fragments
//! against its instructions ([`FragmentLoads`]), and the boundary between a pipeline's steps
//! ([`PipelineBoundary`]).

use core::fmt;
use core::num::NonZeroUsize;
use cubecl::ir::Scope;
use cubecl::prelude::*;
use cubecl::unexpanded;

use crate::comptime_only;

/// How many of a walk's stages are in flight at once, the one being contracted and those loading
/// behind it, and how a contraction loads its fragments against its instructions. A Kernel
/// Selection chooses it; the Lowering chooses where each waiting stage is held, the engine that
/// moves it and the slots its stages take in shared memory.
///
/// # Guarantees
///
/// - [`SINGLE`](Pipelining::SINGLE) overlaps no load with a contraction: each stage is filled,
///   then contracted.
/// - Past one, the loads of the next `in_flight_stage_count - 1` stages are issued before the
///   current stage is contracted.
/// - Every constant loads fragments [`Whole`](FragmentLoads::Whole).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Pipelining {
    /// The stages in flight at once, the one being contracted included.
    pub in_flight_stage_count: NonZeroUsize,
    /// How a contraction out of shared memory loads its fragments into registers.
    pub fragments: FragmentLoads,
}

/// How a contraction out of shared memory loads its factors' fragments into registers. A step is
/// one instruction deep along the contraction.
///
/// # Guarantees
///
/// - [`Ahead`](FragmentLoads::Ahead) changes the kernel only for a manual-mma contraction deeper
///   than its instruction whose factors are plain, unscaled windows in shared memory; for a grid
///   of manual-mma fragments, whose cells then each load their own fragments at that cell; and
///   for a walk of the contraction a level below the accumulator, whose steps are then each
///   closed by the fragment pipeline boundary. Anywhere else it compiles what
///   [`Whole`](FragmentLoads::Whole) does.
/// - `Ahead { steps_ahead }` past the contraction's last step loads as the last step does: a
///   contraction `s` steps deep compiles the same for every `steps_ahead` of `s - 1` or more.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FragmentLoads {
    /// Every step's fragments, of both factors, before the first instruction: the compiler
    /// schedules them freely, and a unit holds them all at once.
    Whole,
    /// Each step's fragments `steps_ahead` steps before its instruction, every step's
    /// instruction between two marks of the fragment pipeline boundary so each load stays where it
    /// was issued: a unit holds at most `steps_ahead + 1` steps of each factor (`steps_ahead = 0`
    /// streams one step at a time rather than holding the whole contraction).
    Ahead {
        /// The steps whose fragments load while one is contracted.
        steps_ahead: usize,
    },
}

/// The boundary between two steps of a pipeline through registers, made by the setting that
/// pipelines them ([`Pipelining::boundary`], [`FragmentLoads::boundary`]).
///
/// A pipeline through registers issues a later step's loads, marks the boundary, computes the
/// current step and marks it again: the loads stay ahead of the compute that hides their latency,
/// and the compute ahead of the loads after it. Unmarked, the order is only the source's, and
/// AMDGPU's scheduler sinks each load to its first use, after the compute it was issued ahead of,
/// which leaves nothing overlapped.
///
/// # Guarantees
///
/// - Made by a setting that pipelines, a mark is a point no instruction moves across, on a target
///   whose scheduler can be fenced (AMDGPU); it compiles to nothing elsewhere.
/// - Made by a setting that pipelines nothing, a mark compiles to nothing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PipelineBoundary {
    pipelined: bool,
}

// Written by hand: a comptime-only type has no `{Name}Expand` for `#[cube]` to target. A kernel
// marks a boundary it takes as an argument rather than a `#[comptime]` one, so the call reaches
// the expand method.
impl PipelineBoundary {
    /// Mark this boundary where the kernel stands.
    pub fn mark(self) {
        unexpanded!()
    }

    pub fn __expand_mark_method(self, scope: &Scope) {
        if self.pipelined {
            schedule_barrier::expand(scope);
        }
    }
}

impl PipelineBoundary {
    /// The boundary of a setting that pipelines nothing.
    pub(crate) const UNPIPELINED: Self = Self { pipelined: false };
    /// The boundary between the steps of a pipeline.
    pub(crate) const BETWEEN_STEPS: Self = Self { pipelined: true };
}

comptime_only!(PipelineBoundary);

impl FragmentLoads {
    /// The boundary between this schedule's steps: marked only where fragments load ahead.
    pub(crate) fn boundary(self) -> PipelineBoundary {
        match self {
            FragmentLoads::Whole => PipelineBoundary::UNPIPELINED,
            FragmentLoads::Ahead { .. } => PipelineBoundary::BETWEEN_STEPS,
        }
    }
}

impl Pipelining {
    /// One stage at a time: no load overlaps a contraction.
    pub const SINGLE: Self = Self::of(1);
    /// The next stage loads while the current one is contracted.
    pub const DOUBLE: Self = Self::of(2);
    /// The next two stages load while the current one is contracted.
    pub const TRIPLE: Self = Self::of(3);
    /// The next three stages load while the current one is contracted.
    pub const QUAD: Self = Self::of(4);

    /// These stages in flight, loading fragments as `fragments` says.
    pub const fn with_fragments(self, fragments: FragmentLoads) -> Self {
        Self {
            in_flight_stage_count: self.in_flight_stage_count,
            fragments,
        }
    }

    /// The stages in flight at once, as a count.
    pub fn stage_count(self) -> usize {
        self.in_flight_stage_count.get()
    }
}

impl Pipelining {
    /// The boundary between this schedule's stages: marked only where more than one stage is in
    /// flight.
    pub(crate) fn boundary(self) -> PipelineBoundary {
        match self.stage_count() {
            1 => PipelineBoundary::UNPIPELINED,
            _ => PipelineBoundary::BETWEEN_STEPS,
        }
    }

    const fn of(count: usize) -> Self {
        match NonZeroUsize::new(count) {
            Some(in_flight_stage_count) => Self {
                in_flight_stage_count,
                fragments: FragmentLoads::Whole,
            },
            None => panic!("Pipelining: a walk keeps at least one stage in flight"),
        }
    }
}

impl Default for Pipelining {
    fn default() -> Self {
        Self::SINGLE
    }
}

/// Nothing for one stage in flight, ` stages_in_flight=N` past it, then ` fragments_ahead=N`
/// where fragments load ahead: the suffix a name carrying the setting takes.
impl fmt::Display for Pipelining {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.stage_count() > 1 {
            write!(f, " stages_in_flight={}", self.stage_count())?;
        }
        match self.fragments {
            FragmentLoads::Whole => Ok(()),
            FragmentLoads::Ahead { steps_ahead } => write!(f, " fragments_ahead={steps_ahead}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One stage in flight names nothing; past it the count is named.
    #[test]
    fn a_name_carries_the_count_past_one() {
        assert_eq!(Pipelining::SINGLE.to_string(), "");
        assert_eq!(Pipelining::TRIPLE.to_string(), " stages_in_flight=3");
    }

    /// Fragments loading ahead are named after the stages.
    #[test]
    fn a_name_carries_fragments_ahead() {
        let ahead = FragmentLoads::Ahead { steps_ahead: 1 };
        assert_eq!(
            Pipelining::DOUBLE.with_fragments(ahead).to_string(),
            " stages_in_flight=2 fragments_ahead=1"
        );
        assert_eq!(
            Pipelining::SINGLE.with_fragments(ahead).to_string(),
            " fragments_ahead=1"
        );
    }

    /// The default overlaps nothing.
    #[test]
    fn the_default_is_one_stage() {
        assert_eq!(Pipelining::default().stage_count(), 1);
    }

    /// A single stage in flight pipelines nothing; past one, stages are bounded between steps.
    #[test]
    fn pipelining_boundary_is_unpipelined_only_for_one_stage() {
        assert_eq!(Pipelining::SINGLE.boundary(), PipelineBoundary::UNPIPELINED);
        assert_eq!(
            Pipelining::DOUBLE.boundary(),
            PipelineBoundary::BETWEEN_STEPS
        );
        assert_eq!(
            Pipelining::TRIPLE.boundary(),
            PipelineBoundary::BETWEEN_STEPS
        );
        assert_eq!(Pipelining::QUAD.boundary(), PipelineBoundary::BETWEEN_STEPS);
    }

    /// Whole fragment loads pipeline nothing; ahead loads mark boundaries between steps.
    #[test]
    fn fragment_loads_boundary_marks_only_ahead() {
        assert_eq!(
            FragmentLoads::Whole.boundary(),
            PipelineBoundary::UNPIPELINED
        );
        assert_eq!(
            FragmentLoads::Ahead { steps_ahead: 0 }.boundary(),
            PipelineBoundary::BETWEEN_STEPS
        );
        assert_eq!(
            FragmentLoads::Ahead { steps_ahead: 1 }.boundary(),
            PipelineBoundary::BETWEEN_STEPS
        );
    }
}
