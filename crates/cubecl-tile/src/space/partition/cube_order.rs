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
///
/// # Assumptions
///
/// `num_steps` is at least one.
///
/// # Guarantees
///
/// An index past the grid lands off it.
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
///
/// # Assumptions
///
/// `num_steps` is at least one.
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

    check!(name = swizzle_ragged_walks_the_snake_over_a_ragged_last_strip, swizzle_ragged,
        comptime(step_length in [1u32, 2, 3, 4, 8]),
        num_steps in 1..17usize,
        strip_dimension in 1..17usize,
        index in 0..num_steps * strip_dimension,
        args(index, num_steps, strip_dimension),
        oracle = walked(num_steps, step_length, strip_dimension)[index]);

    check!(name = swizzle_ragged_lands_off_the_grid_past_it, swizzle_ragged,
        comptime(step_length in [1u32, 2, 4]),
        num_steps in 1..6usize,
        strip_dimension in 1..9usize,
        index in num_steps * strip_dimension..num_steps * (strip_dimension + 4 * step_length as usize),
        args(index, num_steps, strip_dimension),
        holds = |(step, along)| step as usize >= num_steps || along as usize >= strip_dimension);

    check!(name = swizzle_walks_the_snake_over_whole_strips, swizzle,
        comptime(step_length in [1u32, 2, 3, 4]),
        num_steps in 1..6usize,
        index in 0..num_steps * 4 * step_length as usize,
        args(index, num_steps),
        oracle = walked(num_steps, step_length, 4 * step_length as usize)[index]);

    check!(name = snake_runs_strips_and_steps_back_and_forth, snake,
        strip_index in 0..4u32,
        num_steps in 1..5usize,
        width in 1..4u32,
        pos_in_strip in 0..num_steps as u32 * width,
        strip_offset in [0u32, 6],
        args(strip_index, pos_in_strip, num_steps, width, strip_offset),
        oracle = snaked(strip_index, num_steps, width, strip_offset)[pos_in_strip as usize]);

    use std::{cell::RefCell, collections::HashMap, rc::Rc};

    /// The `(step, along)` of every box of strip `strip`, in the order the snake walks them: its
    /// steps first to last on an even strip and last to first on an odd one, each step's `width`
    /// boxes first to last on an even turn and last to first on an odd one, `offset` boxes along.
    fn snaked(strip: u32, steps: usize, width: u32, offset: u32) -> Vec<(u32, u32)> {
        let steps = 0..steps as u32;
        let steps: Vec<u32> = match strip % 2 {
            0 => steps.collect(),
            _ => steps.rev().collect(),
        };
        let mut boxes = Vec::new();
        for (turn, step) in steps.into_iter().enumerate() {
            let along: Vec<u32> = match turn % 2 {
                0 => (0..width).collect(),
                _ => (0..width).rev().collect(),
            };
            boxes.extend(along.into_iter().map(|along| (step, along + offset)));
        }
        boxes
    }

    /// Every box of a grid of `steps` steps by `strip_dimension` boxes, in the order the swizzle
    /// walks them: strips `step_length` wide, the last holding what is left, each snaked in turn.
    /// Built once per grid, since a check reads it once per box.
    fn walked(steps: usize, step_length: u32, strip_dimension: usize) -> Rc<[(u32, u32)]> {
        thread_local! {
            static WALKS: RefCell<HashMap<(usize, u32, usize), Rc<[(u32, u32)]>>> =
                RefCell::default();
        }
        WALKS.with_borrow_mut(|walks| {
            walks
                .entry((steps, step_length, strip_dimension))
                .or_insert_with(|| {
                    let strip_dimension = strip_dimension as u32;
                    (0..strip_dimension.div_ceil(step_length))
                        .flat_map(|strip| {
                            let offset = strip * step_length;
                            let width = step_length.min(strip_dimension - offset);
                            snaked(strip, steps, width, offset)
                        })
                        .collect()
                })
                .clone()
        })
    }

    /// A strip one box wide is the grid's own order.
    #[test]
    fn a_strip_one_box_wide_is_the_grids_own_order() {
        assert_eq!(CubeOrder::SwizzleRow(1).canonicalize(), CubeOrder::RowMajor);
        assert_eq!(CubeOrder::SwizzleCol(1).canonicalize(), CubeOrder::RowMajor);
        assert!(!CubeOrder::SwizzleRow(1).swizzles());
        assert!(CubeOrder::SwizzleRow(4).swizzles());
    }
}
