//! The share of a shared-memory allocation one plane of a cube owns.

use cubecl::prelude::*;

/// The indices of a shared-memory allocation one plane owns, `start..end`.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneSpan {
    /// The first index the plane owns.
    pub start: usize,
    /// One past the last index the plane owns.
    pub end: usize,
}

/// The span plane `plane` owns of an allocation every plane owns `cells` cells of, each plane's
/// share starting `stride` cells after the one before it: `stride` is `cells`, or more where each
/// share is padded to an alignment.
#[cube(harness)]
pub fn plane_span(plane: u32, #[comptime] stride: usize, #[comptime] cells: usize) -> PlaneSpan {
    let start = plane as usize * stride;
    PlaneSpan {
        start,
        end: start + cells,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    check!(name = a_plane_owns_its_cells_a_stride_on_from_the_one_before, plane_span,
        comptime(stride in [8usize, 12, 16], cells in [4usize, 8]),
        plane in 0..8u32,
        holds = |PlaneSpan { start, end }| start / stride == plane as usize
            && start % stride == 0
            && end - start == cells);
}
