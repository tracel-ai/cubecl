//! The share of a shared-memory allocation one plane of a cube owns.

use cubecl::prelude::*;

/// The indices of a shared-memory allocation one plane owns, `start..end`.
#[derive(CubeType, Clone, Copy)]
pub struct PlaneSpan {
    /// The first index the plane owns.
    pub start: usize,
    /// One past the last index the plane owns.
    pub end: usize,
}

/// The span plane `plane` owns of an allocation every plane owns `cells` cells of, each plane's
/// share starting `stride` cells after the one before it: `stride` is `cells`, or more where each
/// share is padded to an alignment.
#[cube]
pub fn plane_span(plane: u32, #[comptime] stride: usize, #[comptime] cells: usize) -> PlaneSpan {
    let start = plane as usize * stride;
    PlaneSpan {
        start,
        end: start + cells,
    }
}
