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
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn the_first_plane_owns_the_first_cells() {
        assert_eq!(
            plane_span::harness::<TestRuntime>(0, 8, 8),
            PlaneSpan { start: 0, end: 8 }
        );
    }

    #[test]
    fn each_plane_starts_a_stride_after_the_one_before() {
        assert_eq!(
            plane_span::harness::<TestRuntime>(3, 8, 8),
            PlaneSpan { start: 24, end: 32 }
        );
    }

    #[test]
    fn a_padded_share_spans_its_cells_not_its_stride() {
        assert_eq!(
            plane_span::harness::<TestRuntime>(2, 12, 8),
            PlaneSpan { start: 24, end: 32 }
        );
    }
}
