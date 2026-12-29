//! The order the cube level hands its boxes to the grid ([`CubeOrder`]).

use crate::algebra::constant::{Integer, IntegerExpand};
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
#[cube(harness)]
fn swizzle_ragged(
    index: usize,
    num_steps: usize,
    #[comptime] step_length: u32,
    strip_dimension: usize,
) -> (u32, u32) {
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
#[cube(harness)]
pub fn swizzle(index: usize, num_steps: usize, #[comptime] step_length: u32) -> (u32, u32) {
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

/// The snake both swizzles walk: the `(step, along)` of position `pos_in_strip` of strip
/// `strip_index`, a strip of `num_steps` steps of `width` boxes each, `strip_offset` boxes along
/// from the first. Even strips run their steps forward and odd ones back, and even steps run
/// along forward and odd ones back.
#[cube(harness)]
fn snake(
    strip_index: u32,
    pos_in_strip: u32,
    num_steps: usize,
    width: u32,
    strip_offset: u32,
) -> (u32, u32) {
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
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// The cube each flat index of a `count_x` by `count_y` grid lands on under a swizzle `width`
    /// boxes wide, snaking down `y` in strips along `x` ([`CubeOrder::SwizzleRow`]) or,
    /// `transposed`, along `x` in strips down `y` ([`CubeOrder::SwizzleCol`]).
    fn swizzled_grid(
        count_x: usize,
        count_y: usize,
        width: u32,
        transposed: bool,
    ) -> Vec<(usize, usize)> {
        let (steps, strips) = match transposed {
            false => (count_y, count_x),
            true => (count_x, count_y),
        };
        (0..count_x * count_y)
            .map(|flat| {
                let (step, along) =
                    swizzle_ragged::harness::<TestRuntime>(flat, steps, width, strips);
                match transposed {
                    false => (along as usize, step as usize),
                    true => (step as usize, along as usize),
                }
            })
            .collect()
    }

    /// Every swizzle is a permutation of the grid, divisible or ragged.
    #[test]
    fn every_swizzle_is_a_permutation_of_the_grid() {
        for &(x, y) in &[(8usize, 8usize), (6, 10), (7, 5), (3, 9), (13, 1)] {
            for (width, transposed) in [(2, false), (4, false), (2, true), (8, true)] {
                let mut seen = vec![false; x * y];
                for (px, py) in swizzled_grid(x, y, width, transposed) {
                    assert!(
                        px < x && py < y,
                        "width {width} on {x}x{y}: ({px}, {py}) is off the grid"
                    );
                    let at = py * x + px;
                    assert!(
                        !seen[at],
                        "width {width} on {x}x{y}: two cubes hold ({px}, {py})"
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
            let (_, along) = swizzle_ragged::harness::<TestRuntime>(index, 3, 2, 4);
            assert!(
                along >= 4,
                "index {index}, past the grid, landed on it at {along}"
            );
        }
    }

    /// Over a 16x16 grid, the first sixteen cubes of a swizzle four boxes wide span four columns.
    #[test]
    fn a_swizzle_keeps_the_cubes_that_run_together_close() {
        let xs: Vec<usize> = swizzled_grid(16, 16, 4, false)
            .into_iter()
            .take(16)
            .map(|(x, _)| x)
            .collect();
        assert_eq!(xs.iter().max().unwrap() - xs.iter().min().unwrap() + 1, 4);
    }

    /// A grid whose strips divide it swizzles as the ragged swizzle does.
    #[test]
    fn a_divided_grid_swizzles_as_a_ragged_one() {
        for index in 0..32 {
            assert_eq!(
                swizzle::harness::<TestRuntime>(index, 4, 2),
                swizzle_ragged::harness::<TestRuntime>(index, 4, 2, 8),
                "index {index}"
            );
        }
    }

    /// An even strip runs its steps forward, an even step along forward and an odd one back.
    #[test]
    fn an_even_strip_runs_forward() {
        assert_eq!(snake::harness::<TestRuntime>(0, 0, 4, 2, 0), (0, 0));
        assert_eq!(snake::harness::<TestRuntime>(0, 1, 4, 2, 0), (0, 1));
        assert_eq!(snake::harness::<TestRuntime>(0, 2, 4, 2, 0), (1, 1));
        assert_eq!(snake::harness::<TestRuntime>(0, 3, 4, 2, 0), (1, 0));
    }

    /// An odd strip runs its steps back from the last, offset along by the strips before it.
    #[test]
    fn an_odd_strip_runs_back() {
        assert_eq!(snake::harness::<TestRuntime>(1, 0, 4, 2, 2), (3, 2));
        assert_eq!(snake::harness::<TestRuntime>(1, 7, 4, 2, 2), (0, 2));
    }
}
