//! A plane's window of shared memory, cut into slices along its innermost dimension: the verbs
//! [`DimensionSlices`] runs on it, the plane's units taking each slice's cells in turns and meeting
//! on the slice's partials.

use crate::tile::accumulator::base::line_cell;
use cubecl::prelude::*;

use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::partition::compute_scope::ComputeScope;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::view::flat::FlatViewMut;
use crate::tile::kind::procedural::kind::{Procedural, ProceduralBinaryOp, combine_procedural};
use crate::tile::slices::{Broadcast, DimensionSlices};

/// Load `load` of slice `slice` of a window of `loads` loads a slice, slices laid one after another.
#[cube(harness)]
fn slice_load(#[comptime] slice: usize, load: usize, #[comptime] loads: usize) -> usize {
    slice * loads + load
}

/// The cell of a broadcast tile that `position` along a slice reads, the slice's first at `first`
/// and each position `step` cells on.
#[cube(harness)]
fn broadcast_slot(#[comptime] first: usize, position: usize, #[comptime] step: usize) -> usize {
    first + position * step
}

#[cube]
pub(crate) fn apply_procedural<T: Numeric>(
    this: &mut Memory,
    rhs: &Procedural,
    #[comptime] space: &Space,
    #[comptime] holder: ComputeScope,
    #[comptime] op: ProceduralBinaryOp,
) {
    let dimension = comptime!(space.dimension_at(space.rank() - 1));
    let (slices, length) = comptime!((
        space.shape().slices_along(dimension),
        space.extent(dimension)
    ));
    let width = this.load_width(space, length, "Tile::apply_procedural");
    let loads = comptime!(length / width);
    let size!(W) = width;
    let mut view = this.flat_mut::<T, W>();
    let total = comptime!(slices * loads);
    match holder {
        ComputeScope::Unit =>
        {
            #[unroll]
            for i in 0..slices {
                #[unroll]
                for l in 0..loads {
                    let at = slice_load(i, l, loads);
                    let mut line = view.read(at);
                    #[unroll]
                    for lane in 0..width {
                        let cell =
                            rhs.value_at::<T>(i as u32, line_cell(l, width, lane) as u32, space);
                        line.insert(lane, combine_procedural::<T>(line.extract(lane), cell, op));
                    }
                    view.write(at, line);
                }
            }
        }
        ComputeScope::Plane => {
            let mut at = UNIT_POS_PLANE as usize;
            while at < total {
                let i = at / loads;
                let l = at % loads;
                let mut line = view.read(at);
                #[unroll]
                for lane in 0..width {
                    let cell = rhs.value_at::<T>(i as u32, line_cell(l, width, lane) as u32, space);
                    line.insert(lane, combine_procedural::<T>(line.extract(lane), cell, op));
                }
                view.write(at, line);
                at += PLANE_DIM as usize;
            }
            sync_plane();
        }
        ComputeScope::Cube | ComputeScope::PlaneGroup { .. } => {
            let mut at = UNIT_POS as usize;
            while at < total {
                let i = at / loads;
                let l = at % loads;
                let mut line = view.read(at);
                #[unroll]
                for lane in 0..width {
                    let cell = rhs.value_at::<T>(i as u32, line_cell(l, width, lane) as u32, space);
                    line.insert(lane, combine_procedural::<T>(line.extract(lane), cell, op));
                }
                view.write(at, line);
                at += CUBE_DIM as usize;
            }
            sync_cube();
        }
    }
}

#[cube]
pub fn scale_add_along<E: Float>(
    this: &mut Memory,
    scale: E,
    bias: &Procedural,
    #[comptime] space: &Space,
    #[comptime] dimension: Dimension,
) {
    let (slices, length) = comptime!((
        space.shape().slices_along(dimension),
        space.extent(dimension)
    ));
    let width = this.load_width(space, length, "DimensionSlices::scale_add");
    let loads = comptime!(length / width);
    let size!(W) = width;
    let mut view = this.flat_mut::<E, W>();
    #[unroll]
    for i in 0..slices {
        let mut l = UNIT_POS_PLANE as usize;
        while l < loads {
            let at = slice_load(i, l, loads);
            let mut line = view.read(at);
            #[unroll]
            for lane in 0..width {
                let cell = bias.value_at::<E>(i as u32, line_cell(l, width, lane) as u32, space);
                line.insert(lane, line.extract(lane) * scale + cell);
            }
            view.write(at, line);
            l += PLANE_DIM as usize;
        }
    }
}

#[cube]
pub fn mul_exp_along<E: Float>(
    this: &mut Memory,
    bias: &Procedural,
    #[comptime] space: &Space,
    #[comptime] dimension: Dimension,
) {
    let (slices, length) = comptime!((
        space.shape().slices_along(dimension),
        space.extent(dimension)
    ));
    let width = this.load_width(space, length, "DimensionSlices::mul_exp");
    let loads = comptime!(length / width);
    let size!(W) = width;
    let mut view = this.flat_mut::<E, W>();
    #[unroll]
    for i in 0..slices {
        let mut l = UNIT_POS_PLANE as usize;
        while l < loads {
            let at = slice_load(i, l, loads);
            let mut line = view.read(at);
            #[unroll]
            for lane in 0..width {
                let cell = bias.value_at::<E>(i as u32, line_cell(l, width, lane) as u32, space);
                line.insert(
                    lane,
                    DimensionSlices::mul_exp_cell::<E>(line.extract(lane), cell),
                );
            }
            view.write(at, line);
            l += PLANE_DIM as usize;
        }
    }
}

#[cube]
pub fn maxima_along<E: Float>(
    this: &Memory,
    seed: &Array<E>,
    #[comptime] space: &Space,
    #[comptime] dimension: Dimension,
) -> Array<E> {
    let (slices, length) = comptime!((
        space.shape().slices_along(dimension),
        space.extent(dimension)
    ));
    let width = this.load_width(space, length, "DimensionSlices::maxima");
    let loads = comptime!(length / width);
    let size!(W) = width;
    let view = this.flat::<E, W>();
    let mut maxima = Array::<E>::new(slices);
    #[unroll]
    for i in 0..slices {
        let mut partial = seed[i];
        let mut l = UNIT_POS_PLANE as usize;
        while l < loads {
            let line = view.read(slice_load(i, l, loads));
            #[unroll]
            for lane in 0..width {
                partial = max(partial, line.extract(lane));
            }
            l += PLANE_DIM as usize;
        }
        maxima[i] = plane_max(partial);
    }
    maxima
}

#[cube]
pub fn exp2_scaled_minus_along<E: Float>(
    this: &mut Memory,
    scale: E,
    offsets: &Array<E>,
    #[comptime] space: &Space,
    #[comptime] dimension: Dimension,
) {
    let (count, length) = comptime!((
        space.shape().slices_along(dimension),
        space.extent(dimension)
    ));
    let width = this.load_width(space, length, "DimensionSlices::exp2_scaled_minus");
    let loads = comptime!(length / width);
    let size!(W) = width;
    let mut view = this.flat_mut::<E, W>();
    #[unroll]
    for i in 0..count {
        let mut l = UNIT_POS_PLANE as usize;
        while l < loads {
            let at = slice_load(i, l, loads);
            let mut line = view.read(at);
            #[unroll]
            for lane in 0..width {
                line.insert(
                    lane,
                    DimensionSlices::exp2_scaled_minus_cell::<E>(
                        line.extract(lane),
                        scale,
                        offsets[i],
                    ),
                );
            }
            view.write(at, line);
            l += PLANE_DIM as usize;
        }
    }
}

#[cube]
pub fn sums_along<E: Float>(
    this: &Memory,
    #[comptime] space: &Space,
    #[comptime] dimension: Dimension,
) -> Array<E> {
    let (slices, length) = comptime!((
        space.shape().slices_along(dimension),
        space.extent(dimension)
    ));
    let width = this.load_width(space, length, "DimensionSlices::sums");
    let loads = comptime!(length / width);
    let size!(W) = width;
    let view = this.flat::<E, W>();
    let mut sums = Array::<E>::new(slices);
    #[unroll]
    for i in 0..slices {
        let mut partial = E::from_int(0);
        let mut l = UNIT_POS_PLANE as usize;
        while l < loads {
            let line = view.read(slice_load(i, l, loads));
            #[unroll]
            for lane in 0..width {
                partial += line.extract(lane);
            }
            l += PLANE_DIM as usize;
        }
        sums[i] = plane_sum(partial);
    }
    sums
}

#[cube]
pub fn mul_along<E: Float>(
    this: &mut Memory,
    factors: &Array<E>,
    #[comptime] space: &Space,
    #[comptime] dimension: Dimension,
) {
    let (length, cells) = comptime!((space.extent(dimension), space.cells()));
    let width = this.load_width(space, length, "DimensionSlices::mul");
    let loads = comptime!(length / width);
    let size!(W) = width;
    let mut view = this.flat_mut::<E, W>();
    // One flat walk over every slice's loads, so every lane of the plane works even where a
    // slice holds fewer loads than the plane has lanes: load `at` lies in slice `at / loads`.
    let mut at = UNIT_POS_PLANE as usize;
    while at < cells / width {
        view.write(at, view.read(at) * Vector::cast_from(factors[at / loads]));
        at += PLANE_DIM as usize;
    }
}

#[cube]
pub fn probabilities_along<E: Float>(
    this: &mut Memory,
    scale: E,
    bias: &Procedural,
    logsumexp: &Array<E>,
    #[comptime] space: &Space,
    #[comptime] broadcast: Broadcast,
) {
    let (slices, length) = comptime!((
        space
            .shape()
            .slices_along(space.dimension_at(space.rank() - 1)),
        space.extent_at(space.rank() - 1)
    ));
    let step = broadcast.position;
    let width = this.load_width(space, length, "DimensionSlices::probabilities");
    let loads = comptime!(length / width);
    let size!(W) = width;
    let mut view = this.flat_mut::<E, W>();
    #[unroll]
    for i in 0..slices {
        let first = broadcast.at(i, 0);
        let mut l = UNIT_POS_PLANE as usize;
        while l < loads {
            let at = slice_load(i, l, loads);
            let mut line = view.read(at);
            #[unroll]
            for lane in 0..width {
                let s = line_cell(l, width, lane);
                let score =
                    line.extract(lane) * scale + bias.value_at::<E>(i as u32, s as u32, space);
                line.insert(
                    lane,
                    DimensionSlices::exp_minus_cell::<E>(
                        score,
                        logsumexp[broadcast_slot(first, s, step)],
                    ),
                );
            }
            view.write(at, line);
            l += PLANE_DIM as usize;
        }
    }
}

#[cube]
pub fn softmax_gradient_along<E: Float>(
    this: &mut Memory,
    probabilities: &Memory,
    delta: &Array<E>,
    #[comptime] space: &Space,
    #[comptime] broadcast: Broadcast,
) {
    let (slices, length) = comptime!((
        space
            .shape()
            .slices_along(space.dimension_at(space.rank() - 1)),
        space.extent_at(space.rank() - 1)
    ));
    let step = broadcast.position;
    let width = this.load_width(space, length, "DimensionSlices::softmax_gradient");
    let loads = comptime!(length / width);
    let probabilities_width =
        probabilities.load_width(space, length, "DimensionSlices::softmax_gradient");
    comptime!(assert!(
        probabilities_width == width,
        "DimensionSlices::softmax_gradient: the gradient loads {width} values and the \
         probabilities {probabilities_width}: read both windows at one width"
    ));
    let size!(W) = width;
    let read = probabilities.flat::<E, W>();
    let mut view = this.flat_mut::<E, W>();
    #[unroll]
    for i in 0..slices {
        let first = broadcast.at(i, 0);
        let mut l = UNIT_POS_PLANE as usize;
        while l < loads {
            let at = slice_load(i, l, loads);
            let mut line = view.read(at);
            let probability = read.read(at);
            #[unroll]
            for lane in 0..width {
                let gradient = line.extract(lane)
                    - delta[broadcast_slot(first, line_cell(l, width, lane), step)];
                line.insert(lane, probability.extract(lane) * gradient);
            }
            view.write(at, line);
            l += PLANE_DIM as usize;
        }
    }
}

#[cube]
pub fn cells<E: Float>(this: &Memory, #[comptime] count: usize) -> Array<E> {
    let width = comptime!(this.store().vector_size());
    comptime!(assert!(
        width == 1,
        "Tile::cells reads one value a load, and this window loads {width}"
    ));
    let size!(W) = 1usize;
    let view = this.flat::<E, W>();
    let mut cells = Array::<E>::new(count);
    #[unroll]
    for i in 0..count {
        cells[i] = view.read(i).extract(0usize);
    }
    cells
}

#[cube]
pub fn set_cells<E: Float>(
    this: &mut Memory,
    values: &Array<E>,
    #[comptime] count: usize,
    #[comptime] holder: ComputeScope,
) {
    let width = comptime!(this.store().vector_size());
    comptime!(assert!(
        width == 1,
        "Tile::set_cells reads one value a load, and this window loads {width}"
    ));
    let size!(W) = 1usize;
    let mut view = this.flat_mut::<E, W>();
    if holder == ComputeScope::Unit || UNIT_POS_PLANE == 0 {
        write_cells::<E, W>(&mut view, values, count);
    }
}

/// Write `values` over the first `count` cells of `view`.
#[cube]
fn write_cells<E: Float, W: Size>(
    view: &mut FlatViewMut<'_, Vector<E, W>>,
    values: &Array<E>,
    #[comptime] count: usize,
) {
    #[unroll]
    for i in 0..count {
        view.write(i, Vector::cast_from(values[i]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn the_first_slice_starts_at_its_first_load() {
        assert_eq!(slice_load::harness::<TestRuntime>(0, 3, 5), 3);
    }

    #[test]
    fn a_slice_starts_after_the_slices_before_it() {
        assert_eq!(slice_load::harness::<TestRuntime>(2, 3, 5), 13);
    }

    #[test]
    fn the_first_position_reads_the_slice_first_cell() {
        assert_eq!(broadcast_slot::harness::<TestRuntime>(4, 0, 2), 4);
    }

    #[test]
    fn each_position_reads_a_step_further() {
        assert_eq!(broadcast_slot::harness::<TestRuntime>(4, 3, 2), 10);
    }
}
