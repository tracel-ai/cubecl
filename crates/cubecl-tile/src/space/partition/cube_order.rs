//! The order the cube level hands its boxes to the grid ([`CubeOrder`]).

use crate::{Integer, IntegerExpand};
use cubecl::prelude::*;
use cubecl_std::tensor::layout::Coords2d;

/// The order a cube level distributes its boxes to the grid. A swizzle width need not divide
/// the grid; the last strip is ragged.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum CubeOrder {
    /// The box at `(x, y)` goes to the cube at `(x, y)`.
    #[default]
    RowMajor,
    /// Cubes snake down the second dimension in strips `width` wide along the first.
    SwizzleRow(usize),
    /// Cubes snake along the first dimension in strips `width` wide along the second.
    SwizzleCol(usize),
}

impl CubeOrder {
    /// A strip one box wide is [`RowMajor`](CubeOrder::RowMajor).
    ///
    /// # Assumptions
    ///
    /// A swizzle's strips are at least one box wide.
    ///
    /// # Panics
    ///
    /// On a swizzle zero boxes wide.
    pub fn canonicalize(self) -> Self {
        assert!(
            !matches!(self, CubeOrder::SwizzleRow(0) | CubeOrder::SwizzleCol(0)),
            "CubeOrder: a swizzle's strip should be at least one box wide"
        );
        match self {
            CubeOrder::SwizzleRow(1) | CubeOrder::SwizzleCol(1) => CubeOrder::RowMajor,
            other => other,
        }
    }
}

#[cube]
impl CubeOrder {
    /// Maps a linear `index` to 2D zigzag coordinates `(x, y)` within strips of `num_steps` steps
    /// of `step_length` elements each; the last strip is ragged.
    ///
    /// # Assumptions
    ///
    /// `step_length` is at least one.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where `step_length` is zero.
    pub fn swizzle(index: usize, num_steps: usize, #[comptime] step_length: u32) -> Coords2d {
        swizzle(index, num_steps, step_length)
    }
}

impl CubeOrder {
    /// Whether this order permutes anything.
    pub(crate) fn swizzles(self) -> bool {
        !matches!(self.canonicalize(), CubeOrder::RowMajor)
    }
}

/// The two in-plane positions this order gives the cube at flat dispatch index `flat`.
#[cube]
pub fn cube_positions(
    flat: usize,
    cubes: (usize, usize),
    #[comptime] order: CubeOrder,
) -> (usize, usize) {
    let (count_x, count_y) = cubes;
    match order.canonicalize() {
        CubeOrder::RowMajor => (flat.remainder(count_x), flat.divided_by(count_x)),
        CubeOrder::SwizzleRow(width) => along_first(swizzle_ragged(
            flat,
            count_y,
            comptime!(width as u32),
            count_x,
        )),
        CubeOrder::SwizzleCol(width) => step_first(swizzle_ragged(
            flat,
            count_x,
            comptime!(width as u32),
            count_y,
        )),
    }
}

/// A swizzle's `(step, along)` as positions, in that order.
#[cube]
fn step_first(swizzled: Coords2d) -> (usize, usize) {
    let (step, along) = swizzled;
    (step as usize, along as usize)
}

/// A swizzle's `(step, along)` as positions, `along` first.
#[cube]
fn along_first(swizzled: Coords2d) -> (usize, usize) {
    let (step, along) = swizzled;
    (along as usize, step as usize)
}

/// [`swizzle`](fn@swizzle) over strips cut from a dimension of `strip_dimension` elements that
/// `step_length` need not divide; the last strip holds what is left.
#[cube]
fn swizzle_ragged(
    index: usize,
    num_steps: usize,
    #[comptime] step_length: u32,
    strip_dimension: usize,
) -> Coords2d {
    comptime!(assert!(
        step_length > 0,
        "swizzle: a strip holds at least one box"
    ));
    let full = num_steps as u32 * step_length;
    let index = index as u32;
    let strip_index = index / full;
    let strip_offset = step_length * strip_index;
    // An index past the grid leaves nothing, and takes a whole width rather than divide by zero.
    let left = (strip_dimension as u32).saturating_sub(strip_offset);
    let width = if left < step_length && left > 0 {
        left
    } else {
        step_length.runtime()
    };
    snake(
        strip_index,
        index - strip_index * full,
        num_steps,
        width,
        strip_offset,
    )
}

/// [`CubeOrder::swizzle`].
#[cube]
pub fn swizzle(index: usize, num_steps: usize, #[comptime] step_length: u32) -> Coords2d {
    comptime!(assert!(
        step_length > 0,
        "swizzle: a strip holds at least one box"
    ));
    let full = num_steps as u32 * step_length;
    let index = index as u32;
    let strip_index = index / full;
    snake(
        strip_index,
        index - strip_index * full,
        num_steps,
        step_length,
        step_length * strip_index,
    )
}

/// The snake both swizzles walk.
#[cube]
fn snake(
    strip_index: u32,
    pos_in_strip: u32,
    num_steps: usize,
    width: u32,
    strip_offset: u32,
) -> Coords2d {
    let abs_step_index = pos_in_strip / width;
    let abs_pos_in_step = pos_in_strip % width;

    let strip_direction = strip_index % 2;
    let step_direction = abs_step_index % 2;

    let step_index = strip_direction * (num_steps as u32 - abs_step_index - 1)
        + (1 - strip_direction) * abs_step_index;
    let pos_in_step =
        step_direction * (width - abs_pos_in_step - 1) + (1 - step_direction) * abs_pos_in_step;

    (step_index, pos_in_step + strip_offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every order is a permutation of the grid, divisible or ragged.
    #[test]
    fn every_order_is_a_permutation_of_the_grid() {
        for &(x, y) in &[
            (8usize, 8usize),
            (16, 4),
            (4, 16),
            (32, 8),
            (6, 10),
            (1, 7),
            (7, 5),
            (10, 3),
            (3, 9),
            (13, 1),
        ] {
            for order in [
                CubeOrder::RowMajor,
                CubeOrder::SwizzleRow(2),
                CubeOrder::SwizzleRow(4),
                CubeOrder::SwizzleCol(2),
                CubeOrder::SwizzleCol(8),
            ] {
                let mut seen = vec![false; x * y];
                for flat in 0..x * y {
                    let (px, py) = positions_host(flat, (x, y), order);
                    assert!(
                        px < x && py < y,
                        "{order:?} on {x}x{y}: ({px}, {py}) is off the grid"
                    );
                    let at = py * x + px;
                    assert!(
                        !seen[at],
                        "{order:?} on {x}x{y}: two cubes hold ({px}, {py})"
                    );
                    seen[at] = true;
                }
            }
        }
    }

    /// A strip one box wide is the grid's own order.
    #[test]
    fn a_strip_one_box_wide_is_the_grids_own_order() {
        assert_eq!(CubeOrder::SwizzleRow(1).canonicalize(), CubeOrder::RowMajor);
        assert_eq!(CubeOrder::SwizzleCol(1).canonicalize(), CubeOrder::RowMajor);
        assert!(!CubeOrder::SwizzleRow(1).swizzles());
        assert!(CubeOrder::SwizzleRow(4).swizzles());
    }

    /// An index past the grid lands off it without dividing by zero.
    #[test]
    fn an_index_past_the_grid_lands_off_it() {
        for index in [12, 18, 30] {
            let (_, along) = swizzle_ragged(index, 3, 2, 4);
            assert!(
                along >= 4,
                "index {index}, past the grid, landed on it at {along}"
            );
        }
    }

    /// Over a 16x16 grid, the first sixteen cubes of `SwizzleRow(4)` span four columns.
    #[test]
    fn a_swizzle_keeps_the_cubes_that_run_together_close() {
        let span = |order: CubeOrder| {
            let boxes: Vec<_> = (0..16)
                .map(|f| positions_host(f, (16, 16), order))
                .collect();
            let xs = boxes.iter().map(|b| b.0);
            xs.clone().max().unwrap() - xs.min().unwrap() + 1
        };
        assert_eq!(span(CubeOrder::RowMajor), 16);
        assert_eq!(span(CubeOrder::SwizzleRow(4)), 4);
    }

    /// The host twin of [`cube_positions`].
    fn positions_host(flat: usize, cubes: (usize, usize), order: CubeOrder) -> (usize, usize) {
        let (count_x, count_y) = cubes;
        match order.canonicalize() {
            CubeOrder::RowMajor => (flat % count_x, flat / count_x),
            CubeOrder::SwizzleRow(width) => {
                along_first(swizzle_ragged(flat, count_y, width as u32, count_x))
            }
            CubeOrder::SwizzleCol(width) => {
                step_first(swizzle_ragged(flat, count_x, width as u32, count_y))
            }
        }
    }
}
