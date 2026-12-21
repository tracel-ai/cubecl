//! The runtime side of a [`Projection`](crate::Projection): [`RuntimeMap`].

use cubecl::prelude::*;

use crate::space::coords::Coords;

/// The runtime half of a [`Projection`](crate::Projection): its dynamic coefficients and divisors,
/// the window origin's phase under each divisor, where the tile starts along each dimension read
/// as digits, and the digits' place values and extents read off the buffer.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct RuntimeMap {
    /// Dynamic coefficients and divisors, physical axis major, each dimension's divisor last.
    pub coefficients: Coords<u32>,
    /// The window origin's phase within its divisor per physical axis, `0` when integer.
    pub residues: Coords<u32>,
    /// Where the tile starts along each dimension the projection reads digits of, in
    /// [`digit_dimensions`](crate::Projection::digit_dimensions) order: a window is never moved
    /// along a digit, so a read adds this before taking it.
    pub digit_starts: Coords<u32>,
    /// The [`Radix::Dynamic`](crate::Radix) place values and extents of the digits, in
    /// [`digit_radix_index`](crate::Projection::digit_radix_index) order.
    pub digit_radices: Coords<u32>,
}

#[cube]
impl RuntimeMap {
    /// The runtime map of an integer mapping: no coefficients, zero phases, no flattened dimension.
    pub fn integral(#[comptime] physical_rank: usize) -> RuntimeMap {
        RuntimeMap {
            coefficients: Coords::<u32>::new(),
            residues: Coords::constant(comptime!(vec![0; physical_rank])),
            digit_starts: Coords::<u32>::new(),
            digit_radices: Coords::<u32>::new(),
        }
    }

    /// This map copied into mutable registers that survive a sibling slot's refill.
    pub fn stored(&self) -> RuntimeMap {
        RuntimeMap {
            coefficients: self.coefficients.stored(),
            residues: self.residues.stored(),
            digit_starts: self.digit_starts.stored(),
            digit_radices: self.digit_radices.stored(),
        }
    }
}
