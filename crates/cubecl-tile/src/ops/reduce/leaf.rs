//! The register nest behind [`Tile::reduce_dimension`](crate::Tile::reduce_dimension): reduce an
//! input's contracted dimensions into one accumulator cell at a time, under a [`Monoid`].

use cubecl::prelude::*;
use cubecl_std::tensor::layout::CoordsDyn;

use crate::ops::contraction::{AccCoords, coord_along, resolve_nd_coords};
use crate::*;

#[cube]
pub fn register_data<Acc: Numeric, In: Numeric>(
    acc: &mut RegisterData,
    input: &Tile,
    #[comptime] acc_space: &Space,
    #[comptime] monoid: Monoid,
) {
    // Drain the block the way it was built to reduce; the partials fit no other operator.
    comptime!(assert!(
        acc.accumulation().monoid() == monoid,
        "reduce: this accumulator sums under {:?} (stated at `Tile::accumulate`) but is being \
         reduced under {monoid:?}",
        acc.accumulation().monoid()
    ));

    let size!(V) = input.vector_size();
    // A sum reads its input placed: an `e2m1` value decoded without its lift, which the line's
    // scale carries, one multiply a line rather than one a value.
    if comptime!(monoid == Monoid::Sum) {
        register_data_placed::<Acc, In, V>(acc, input, acc_space, monoid);
    } else {
        register_data_body::<Acc, In, V>(acc, input, acc_space, monoid, f32::new(1.0), false);
    }
}

/// [`register_data`] reading its input placed.
#[cube]
fn register_data_placed<Acc: Numeric, In: Numeric, V: Size>(
    acc: &mut RegisterData,
    input: &Tile,
    #[comptime] acc_space: &Space,
    #[comptime] monoid: Monoid,
) {
    let placed = input.placed();
    let lift = placed_lift(&placed);
    register_data_body::<Acc, In, V>(acc, &placed, acc_space, monoid, lift, true);
}

/// The lift a value of the `placed` tile is read without, which its line's scale carries.
#[cube]
fn placed_lift(placed: &Tile) -> f32 {
    let packing = placed.packing();
    f32::new(comptime!(packing.lift()))
}

#[cube]
fn register_data_body<Acc: Numeric, In: Numeric, V: Size>(
    acc: &mut RegisterData,
    input: &Tile,
    #[comptime] acc_space: &Space,
    #[comptime] monoid: Monoid,
    lift: f32,
    #[comptime] placed: bool,
) {
    let in_space = comptime!(input.placement().space.clone());
    let vw = input.vector_size();
    let layout = comptime!(ReduceLayout::new(&in_space, acc_space));
    let total_acc = layout.total_acc;

    let count = comptime!(acc.mr() * acc.nr());
    comptime!(assert!(
        total_acc == count * acc.vector_size(),
        "reduce: RegisterData shape mismatch with accumulator space"
    ));
    let in_view = input.nd_packed::<In, V>(comptime!(Guard::Checked));
    let vector_size = comptime!(acc.vector_size());
    let data = acc.lines_mut::<Acc>();

    #[unroll]
    for a in 0..total_acc {
        let acc_coords = Coords::constant(layout.acc_extents.clone()).unravel(comptime!(a as u32));

        let line_idx = comptime!(a / vector_size);
        let component_idx = comptime!(a % vector_size);
        let seed = data[line_idx].extract(comptime!(component_idx));

        let curr_val: Acc = element::<Acc, In, V>(
            &in_view,
            &in_space,
            acc_space,
            &layout,
            &acc_coords,
            input.carried_scales(),
            lift,
            placed,
            vw,
            seed,
            monoid,
        );

        let mut vec_line = data[line_idx];
        vec_line.insert(comptime!(component_idx), curr_val);
        data[line_idx] = vec_line;
    }
}

#[cube]
pub fn memory<Acc: Numeric, In: Numeric>(
    acc: &mut Memory,
    input: &Tile,
    #[comptime] acc_space: &Space,
    #[comptime] monoid: Monoid,
) {
    let size!(V) = input.vector_size();
    // Read placed under a sum, as [`register_data`] does.
    if comptime!(monoid == Monoid::Sum) {
        memory_placed::<Acc, In, V>(acc, input, acc_space, monoid);
    } else {
        memory_body::<Acc, In, V>(acc, input, acc_space, monoid, f32::new(1.0), false);
    }
}

/// [`memory`] reading its input placed.
#[cube]
fn memory_placed<Acc: Numeric, In: Numeric, V: Size>(
    acc: &mut Memory,
    input: &Tile,
    #[comptime] acc_space: &Space,
    #[comptime] monoid: Monoid,
) {
    let placed = input.placed();
    let lift = placed_lift(&placed);
    memory_body::<Acc, In, V>(acc, &placed, acc_space, monoid, lift, true);
}

#[cube]
fn memory_body<Acc: Numeric, In: Numeric, V: Size>(
    acc: &mut Memory,
    input: &Tile,
    #[comptime] acc_space: &Space,
    #[comptime] monoid: Monoid,
    lift: f32,
    #[comptime] placed: bool,
) {
    let in_space = comptime!(input.placement().space.clone());
    let vw = input.vector_size();
    let layout = comptime!(ReduceLayout::new(&in_space, acc_space));
    let total_acc = layout.total_acc;

    let ws = comptime!(acc.store().vector_size());
    // Preserve the native store width: retyping it as another vector width cannot lower on WGSL.
    let size!(W) = ws;
    comptime!(assert!(
        total_acc % ws == 0,
        "reduce: Memory total_acc must be divisible by store.vector_size"
    ));
    let total_lines = total_acc / ws;
    let mut acc_view = acc.flat_accumulate::<Acc, W>(monoid);
    let in_view = input.nd_packed::<In, V>(comptime!(Guard::Checked));

    for line_idx in 0..total_lines {
        let seed_vec = acc_view.seed(line_idx);
        let mut result = seed_vec;

        #[unroll]
        for component_idx in 0..comptime!(ws) {
            let a = line_idx * comptime!(ws) + comptime!(component_idx);
            let acc_coords = Coords::constant(layout.acc_extents.clone()).unravel(a.cast::<u32>());

            let seed = seed_vec.extract(comptime!(component_idx));
            let curr_val: Acc = element::<Acc, In, V>(
                &in_view,
                &in_space,
                acc_space,
                &layout,
                &acc_coords,
                input.carried_scales(),
                lift,
                placed,
                vw,
                seed,
                monoid,
            );

            result.insert(comptime!(component_idx), curr_val);
        }

        acc_view.commit(line_idx, result);
    }
}

/// Reduce `in_view` across the contracted dimensions into `seed` for the cell at `acc_coords`.
#[cube]
fn element<Acc: Numeric, In: Numeric, V: Size>(
    in_view: &Masked<'_, Vector<In, V>, CoordsDyn>,
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] layout: &ReduceLayout,
    acc_coords: &Coords<u32>,
    factor: &Factor,
    lift: f32,
    #[comptime] placed: bool,
    #[comptime] vw: usize,
    seed: Acc,
    #[comptime] monoid: Monoid,
) -> Acc {
    let contracted_per_step = in_space.contracted_per_step(&layout.reduce_dimensions, vw);
    if contracted_per_step > 1 {
        element_lines::<Acc, In, V>(
            in_view,
            in_space,
            acc_space,
            layout,
            acc_coords,
            factor,
            lift,
            placed,
            contracted_per_step,
            seed,
            monoid,
        )
    } else {
        element_scalars::<Acc, In, V>(
            in_view, in_space, acc_space, layout, acc_coords, factor, lift, placed, vw, seed,
            monoid,
        )
    }
}

/// The coordinates, one per dimension of `operand`, of the first value a read at `reduce_coords` of
/// the cell at `acc_coords` brings: what [`resolve_nd_coords`] addresses, in values rather than
/// lines, which is where a scale is looked up.
#[cube]
// `#[cube]` converts each comptime argument with `From`, which gives no `&[Dimension]` from a
// `&Vec`.
#[allow(clippy::ptr_arg)]
fn value_coords(
    #[comptime] operand: &Space,
    #[comptime] acc: &Space,
    #[comptime] reduce: &Vec<Dimension>,
    acc_coords: &Coords<u32>,
    reduce_coords: &Coords<u32>,
) -> Coords<u32> {
    let mut out = Coords::<u32>::new();
    #[unroll]
    for p in 0..operand.rank() {
        let dimension = operand.dimension_at(p);
        let coord = coord_along(acc, reduce, acc_coords, reduce_coords, dimension);
        out.push(coord);
    }
    out
}

/// Lines a reduce leaf's walk unrolls up to, so its loads are in flight together.
const UNROLLED_LINES: usize = 16;

/// [`element`]'s line path: one read serves `contracted_per_step` values.
#[cube]
fn element_lines<Acc: Numeric, In: Numeric, V: Size>(
    in_view: &Masked<'_, Vector<In, V>, CoordsDyn>,
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] layout: &ReduceLayout,
    acc_coords: &Coords<u32>,
    factor: &Factor,
    lift: f32,
    #[comptime] placed: bool,
    #[comptime] contracted_per_step: usize,
    seed: Acc,
    #[comptime] monoid: Monoid,
) -> Acc {
    let mut acc_vec = Vector::<Acc, V>::cast_from(Monoid::identity::<Acc>(monoid));
    let lines = layout.kc / contracted_per_step;
    // Unrolled, every line's load is issued before the first is summed; a rolled loop waits on
    // each. A walk longer than the budget stays rolled rather than grow the kernel without end.
    #[unroll(lines <= UNROLLED_LINES)]
    for p in 0..lines {
        let reduce_coords = Coords::constant(layout.reduce_extents.clone())
            .unravel((p * comptime!(contracted_per_step)).cast::<u32>());

        let in_coords = resolve_nd_coords(
            in_space,
            acc_space,
            &layout.reduce_dimensions,
            acc_coords,
            &reduce_coords,
            contracted_per_step,
            AccCoords::Cells,
        );

        let in_vec = Vector::<Acc, V>::cast_from(read_or_identity::<In, V>(
            in_view,
            in_coords.clone(),
            monoid,
        ));
        // A line lies under one scale (a scaled operand's lines never straddle one), read at
        // its first value; values the tile carries no scales for are read as they are.
        let scaled = comptime!(factor.scaled());
        acc_vec = if scaled || placed {
            scaled_line_step::<Acc, In, V>(
                acc_vec,
                in_vec,
                in_view,
                in_coords,
                Vector::<Acc, V>::cast_from(value_scale(
                    factor,
                    lift,
                    in_space,
                    acc_space,
                    layout,
                    acc_coords,
                    &reduce_coords,
                    scaled,
                )),
                monoid,
            )
        } else {
            monoid.combine::<Vector<Acc, V>>(acc_vec, in_vec)
        };
    }
    monoid.combine::<Acc>(
        seed,
        Monoid::reduce::<Acc, V>(acc_vec, contracted_per_step, monoid),
    )
}

/// The scale of the value `reduce_coords` brings to the cell at `acc_coords`: its scale times
/// `lift` where `scaled`, `lift` alone otherwise.
#[cube]
#[allow(clippy::too_many_arguments)]
fn value_scale(
    factor: &Factor,
    lift: f32,
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] layout: &ReduceLayout,
    acc_coords: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    #[comptime] scaled: bool,
) -> f32 {
    if scaled {
        scale_at(
            factor,
            in_space,
            acc_space,
            layout,
            acc_coords,
            reduce_coords,
        ) * lift
    } else {
        lift
    }
}

/// The scale `factor` holds for the value `reduce_coords` brings to the cell at `acc_coords`.
#[cube]
fn scale_at(
    factor: &Factor,
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] layout: &ReduceLayout,
    acc_coords: &Coords<u32>,
    reduce_coords: &Coords<u32>,
) -> f32 {
    let at = value_coords(
        in_space,
        acc_space,
        &layout.reduce_dimensions,
        acc_coords,
        reduce_coords,
    );
    factor.at_coords(&at, in_space.clone(), comptime!(Guard::Checked))
}

/// `acc_vec` combined with the line `in_vec` under `scale`.
#[cube]
fn scaled_line_step<Acc: Numeric, In: Numeric, V: Size>(
    acc_vec: Vector<Acc, V>,
    in_vec: Vector<Acc, V>,
    in_view: &Masked<'_, Vector<In, V>, CoordsDyn>,
    in_coords: CoordsDyn,
    scale: Vector<Acc, V>,
    #[comptime] monoid: Monoid,
) -> Vector<Acc, V> {
    if comptime!(monoid == Monoid::Sum) {
        // One fused multiply-add a value; past the edge the value is zero, its identity.
        Semiring::SumProd.step::<Vector<Acc, V>>(in_vec, scale, acc_vec)
    } else {
        masked_line_step::<Acc, In, V>(acc_vec, in_vec, in_view, in_coords, scale, monoid)
    }
}

/// [`scaled_line_step`] under a monoid whose identity is not zero: past the edge the line is the
/// identity, whatever scale lies there.
#[cube]
fn masked_line_step<Acc: Numeric, In: Numeric, V: Size>(
    acc_vec: Vector<Acc, V>,
    in_vec: Vector<Acc, V>,
    in_view: &Masked<'_, Vector<In, V>, CoordsDyn>,
    in_coords: CoordsDyn,
    scale: Vector<Acc, V>,
    #[comptime] monoid: Monoid,
) -> Vector<Acc, V> {
    let valid = in_view.is_in_bounds(in_coords);
    let identity = Vector::<Acc, V>::new(Monoid::identity::<Acc>(monoid));
    monoid.combine::<Vector<Acc, V>>(acc_vec, select(valid, in_vec * scale, identity))
}

/// `in_view` at `in_coords`, reading `monoid`'s identity out of bounds. A masked read returns
/// zero there, Sum's identity; other monoids need theirs read in.
#[cube]
fn read_or_identity<In: Numeric, V: Size>(
    in_view: &Masked<'_, Vector<In, V>, CoordsDyn>,
    in_coords: CoordsDyn,
    #[comptime] monoid: Monoid,
) -> Vector<In, V> {
    match monoid {
        Monoid::Sum => in_view.read(in_coords),
        Monoid::Prod | Monoid::Max | Monoid::Min => select(
            in_view.is_in_bounds(in_coords.clone()),
            in_view.read(in_coords),
            Vector::<In, V>::cast_from(Monoid::identity::<In>(monoid)),
        ),
    }
}

/// [`element`]'s scalar path: one extract per contracted element.
#[cube]
fn element_scalars<Acc: Numeric, In: Numeric, V: Size>(
    in_view: &Masked<'_, Vector<In, V>, CoordsDyn>,
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] layout: &ReduceLayout,
    acc_coords: &Coords<u32>,
    factor: &Factor,
    lift: f32,
    #[comptime] placed: bool,
    #[comptime] vw: usize,
    seed: Acc,
    #[comptime] monoid: Monoid,
) -> Acc {
    let mut curr_val = seed;
    let kc = layout.kc;
    for p in 0..kc {
        let reduce_coords =
            Coords::constant(layout.reduce_extents.clone()).unravel(p.cast::<u32>());

        let in_coords = resolve_nd_coords(
            in_space,
            acc_space,
            &layout.reduce_dimensions,
            acc_coords,
            &reduce_coords,
            vw,
            AccCoords::Cells,
        );

        let in_vec = read_or_identity::<In, V>(in_view, in_coords.clone(), monoid);
        let in_val = in_value::<In, V>(
            in_vec,
            in_space,
            acc_space,
            layout,
            acc_coords,
            &reduce_coords,
            vw,
        );
        let in_cast = Acc::cast_from(in_val);
        let scaled = comptime!(factor.scaled());
        let in_cast = scaled_value::<Acc>(
            in_cast,
            factor,
            lift,
            in_space,
            acc_space,
            layout,
            acc_coords,
            &reduce_coords,
            scaled,
            placed,
        );
        // Past the edge the value is the identity, whatever scale lies there.
        let in_cast = identity_past_edge::<Acc, In, V>(
            in_cast,
            in_view,
            in_coords,
            comptime!(monoid != Monoid::Sum && (scaled || placed)),
            monoid,
        );

        curr_val = monoid.combine::<Acc>(curr_val, in_cast);
    }

    curr_val
}

/// The value of `in_vec` the cell at `acc_coords` reads at `reduce_coords`: its one component
/// where it is one wide, the component the input's innermost coordinate lands on otherwise.
#[cube]
fn in_value<In: Numeric, V: Size>(
    in_vec: Vector<In, V>,
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] layout: &ReduceLayout,
    acc_coords: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    #[comptime] vw: usize,
) -> In {
    if vw <= 1 {
        in_vec.extract(0usize)
    } else {
        in_vec.extract_dynamic(resolve_reduce_component(
            in_space,
            acc_space,
            &layout.reduce_dimensions,
            acc_coords,
            reduce_coords,
            vw,
        ))
    }
}

/// `value` under its scale where it is `scaled` or read `placed`, as it is otherwise.
#[cube]
#[allow(clippy::too_many_arguments)]
fn scaled_value<Acc: Numeric>(
    value: Acc,
    factor: &Factor,
    lift: f32,
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] layout: &ReduceLayout,
    acc_coords: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    #[comptime] scaled: bool,
    #[comptime] placed: bool,
) -> Acc {
    if scaled || placed {
        value
            * Acc::cast_from(value_scale(
                factor,
                lift,
                in_space,
                acc_space,
                layout,
                acc_coords,
                reduce_coords,
                scaled,
            ))
    } else {
        value
    }
}

/// `value`, or `monoid`'s identity where `masks` and `in_coords` lies past the edge.
#[cube]
fn identity_past_edge<Acc: Numeric, In: Numeric, V: Size>(
    value: Acc,
    in_view: &Masked<'_, Vector<In, V>, CoordsDyn>,
    in_coords: CoordsDyn,
    #[comptime] masks: bool,
    #[comptime] monoid: Monoid,
) -> Acc {
    if masks {
        select(
            in_view.is_in_bounds(in_coords),
            value,
            Monoid::identity::<Acc>(monoid),
        )
    } else {
        value
    }
}

/// Every cell of a tile over `acc_space`, in order: the dot product of `lhs`'s and `rhs`'s runs
/// across the dimensions they span beyond it ([`Tile::dot`](crate::Tile::dot)).
///
/// Where the run spans the factors' innermost dimension, as a row of the output does along its
/// value axis, each line read is summed whole, its components in turn; otherwise each cell reads
/// one component of each line it meets.
#[cube]
pub fn dot_cells<E: Float, Lhs: Numeric, Rhs: Numeric, V: Size>(
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] acc_space: &Space,
) -> Array<E> {
    let in_space = comptime!(lhs.placement().space.clone());
    let vw = lhs.vector_size();
    let layout = comptime!(ReduceLayout::new(&in_space, acc_space));
    let total_acc = layout.total_acc;
    let lhs_view = lhs.nd_packed::<Lhs, V>(comptime!(Guard::Checked));
    let rhs_view = rhs.nd_packed::<Rhs, V>(comptime!(Guard::Checked));
    let whole_lines = comptime!(layout.sums_whole_lines(&in_space, vw));
    let mut cells = Array::<E>::new(total_acc);
    #[unroll]
    for a in 0..total_acc {
        let acc_coords = Coords::constant(layout.acc_extents.clone()).unravel(comptime!(a as u32));
        let sum = if whole_lines {
            dot_whole_lines::<E, Lhs, Rhs, V>(
                &lhs_view,
                &rhs_view,
                &in_space,
                acc_space,
                &layout,
                &acc_coords,
                vw,
            )
        } else {
            dot_components::<E, Lhs, Rhs, V>(
                &lhs_view,
                &rhs_view,
                &in_space,
                acc_space,
                &layout,
                &acc_coords,
                vw,
            )
        };
        cells[a] = sum;
    }
    cells
}

/// [`dot_cells`]'s cell at `acc_coords` where the run spans the factors' innermost dimension in
/// whole lines: each line read summed whole, its components in turn.
#[cube]
fn dot_whole_lines<E: Float, Lhs: Numeric, Rhs: Numeric, V: Size>(
    lhs_view: &Masked<'_, Vector<Lhs, V>, CoordsDyn>,
    rhs_view: &Masked<'_, Vector<Rhs, V>, CoordsDyn>,
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] layout: &ReduceLayout,
    acc_coords: &Coords<u32>,
    #[comptime] vw: usize,
) -> E {
    let mut sum = E::from_int(0);
    // The innermost run counted in lines: its coordinate is already the line's.
    let line_extents = comptime!(layout.line_extents(vw));
    for p in 0..comptime!(layout.kc / vw) {
        let reduce_coords = Coords::constant(line_extents.clone()).unravel(p.cast::<u32>());
        let coords = resolve_nd_coords(
            in_space,
            acc_space,
            &layout.reduce_dimensions,
            acc_coords,
            &reduce_coords,
            1usize,
            AccCoords::Cells,
        );
        let (left, right) = (lhs_view.read(coords.clone()), rhs_view.read(coords));
        #[unroll]
        for c in 0..vw {
            sum += E::cast_from(left.extract(c)) * E::cast_from(right.extract(c));
        }
    }
    sum
}

/// [`dot_cells`]'s cell at `acc_coords` read a component of each line it meets at a time.
#[cube]
fn dot_components<E: Float, Lhs: Numeric, Rhs: Numeric, V: Size>(
    lhs_view: &Masked<'_, Vector<Lhs, V>, CoordsDyn>,
    rhs_view: &Masked<'_, Vector<Rhs, V>, CoordsDyn>,
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] layout: &ReduceLayout,
    acc_coords: &Coords<u32>,
    #[comptime] vw: usize,
) -> E {
    let mut sum = E::from_int(0);
    for p in 0..layout.kc {
        let reduce_coords =
            Coords::constant(layout.reduce_extents.clone()).unravel(p.cast::<u32>());
        let coords = resolve_nd_coords(
            in_space,
            acc_space,
            &layout.reduce_dimensions,
            acc_coords,
            &reduce_coords,
            vw,
            AccCoords::Cells,
        );
        let component = resolve_reduce_component(
            in_space,
            acc_space,
            &layout.reduce_dimensions,
            acc_coords,
            &reduce_coords,
            vw,
        );
        let left = E::cast_from(lhs_view.read(coords.clone()).extract_dynamic(component));
        let right = E::cast_from(rhs_view.read(coords).extract_dynamic(component));
        sum += left * right;
    }
    sum
}

/// Comptime bookkeeping: the dimensions of `in_space` contracted against `acc_space`, and extents.
#[derive(Clone)]
struct ReduceLayout {
    pub reduce_dimensions: Vec<Dimension>,
    pub reduce_extents: Vec<usize>,
    pub kc: usize,
    pub acc_extents: Vec<usize>,
    pub total_acc: usize,
}

impl ReduceLayout {
    fn new(in_space: &Space, acc_space: &Space) -> Self {
        let reduce_dimensions = Space::contracted(&[in_space], acc_space).to_vec();
        let reduce_extents = reduce_dimensions
            .iter()
            .map(|&a| in_space.extent(a))
            .collect::<Vec<usize>>();
        let kc = reduce_extents.iter().product::<usize>();
        let acc_extents = (0..acc_space.rank())
            .map(|p| acc_space.extent_at(p))
            .collect::<Vec<usize>>();
        let total_acc = acc_extents.iter().product::<usize>();
        Self {
            reduce_dimensions,
            reduce_extents,
            kc,
            acc_extents,
            total_acc,
        }
    }

    /// Whether the run spans `in_space`'s innermost dimension, in whole lines of `width`: the last
    /// dimension it contracts is the input's innermost, and its extent a multiple of the width.
    fn sums_whole_lines(&self, in_space: &Space, width: usize) -> bool {
        let innermost = in_space.dimension_at(in_space.rank() - 1);
        width > 1
            && self.reduce_dimensions.last() == Some(&innermost)
            && self
                .reduce_extents
                .last()
                .is_some_and(|extent| extent % width == 0)
    }

    /// The run's extents with its innermost one counted in lines of `width`.
    fn line_extents(&self, width: usize) -> Vec<usize> {
        let mut extents = self.reduce_extents.clone();
        if let Some(last) = extents.last_mut() {
            *last /= width;
        }
        extents
    }
}

/// The line component for the input's innermost dimension, contracted or surviving.
#[cube]
// `#[cube]` converts each comptime argument with `From`, which gives no `&[Dimension]` from a
// `&Vec`.
#[allow(clippy::ptr_arg)]
fn resolve_reduce_component(
    #[comptime] in_space: &Space,
    #[comptime] acc_space: &Space,
    #[comptime] reduce_dimensions: &Vec<Dimension>,
    acc_coords: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    #[comptime] width: usize,
) -> usize {
    let in_rank = in_space.rank();
    let fastest_dimension = in_space.dimension_at(in_rank - 1);
    let raw_coord = if acc_space.contains(fastest_dimension) {
        acc_coords.at(comptime!(acc_space.position(fastest_dimension)))
    } else {
        reduce_coords.at(comptime!(
            reduce_dimensions
                .iter()
                .position(|&r| r == fastest_dimension)
                .unwrap()
        ))
    };
    raw_coord.remainder(comptime!(width as u32)).cast::<usize>()
}
