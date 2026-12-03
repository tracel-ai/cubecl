//! How many stages a walk keeps in flight ([`Pipelining`]).

use core::fmt;
use core::num::NonZeroUsize;

/// How many of a walk's stages are in flight at once: the one being contracted and those loading
/// behind it. A Kernel Selection chooses it; the Lowering chooses where each waiting stage is
/// held, the engine that moves it and the slots its stages take in shared memory.
///
/// # Guarantees
///
/// - [`SINGLE`](Pipelining::SINGLE) overlaps no load with a contraction: each stage is filled,
///   then contracted.
/// - Past one, the loads of the next `in_flight_stage_count - 1` stages are issued before the
///   current stage is contracted.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Pipelining {
    /// The stages in flight at once, the one being contracted included.
    pub in_flight_stage_count: NonZeroUsize,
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

    /// The stages in flight at once, as a count.
    pub fn stage_count(self) -> usize {
        self.in_flight_stage_count.get()
    }

    const fn of(count: usize) -> Self {
        match NonZeroUsize::new(count) {
            Some(in_flight_stage_count) => Self {
                in_flight_stage_count,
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

/// Nothing for one stage in flight, ` stages_in_flight=N` past it: the suffix a name carrying
/// the setting takes.
impl fmt::Display for Pipelining {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.stage_count() {
            1 => Ok(()),
            count => write!(f, " stages_in_flight={count}"),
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

    /// The default overlaps nothing.
    #[test]
    fn the_default_is_one_stage() {
        assert_eq!(Pipelining::default().stage_count(), 1);
    }
}
