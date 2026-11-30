//! The general N-D gather nest, K-major with each operand read hoisted to its widest reuse scope.

use cubecl::prelude::*;
use cubecl_std::tensor::layout::CoordsDyn;

use super::super::super::registers;
use crate::*;

use super::base::{GatherProblem, LhsRole, LhsVectorDimension, RhsRole};
use super::coords::{cell_read, step_coords};
use super::row_vectors::RowVectors;
use crate::ops::matmul::leaf::Side;

/// The nest at fixed vector widths: `L` the lhs's, `V` the rhs's and block's, `A` the
/// accumulator's.
#[cube]
pub fn nest<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, A: Size>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] problem: GatherProblem,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let matrices = problem.block.matrices();
    let batch_extents = problem.block.batch_extents();

    let lhs_view = lhs.nd_packed::<EL, L>(comptime!(Guard::Checked));
    let rhs_view = rhs.nd_packed::<ER, V>(comptime!(Guard::Checked));
    // `comptime!`-bound so `#[unroll(flag)]` sees a comptime flag; otherwise it silently rolls.
    let lhs_check = comptime!(lhs_view.check());
    let rhs_check = comptime!(rhs_view.check());

    let eligible = problem.block.scalars() <= config.budget;
    // A clamp guard can't be retired by the corner check; see `Tile::guard_provable`.
    let lhs_provable = lhs.guard_provable();
    let rhs_provable = rhs.guard_provable();
    let provable = comptime!(lhs_provable && rhs_provable);
    // A spread block's last column reads past the proven box, so keep the leaf checked.
    let spread_overhang = comptime!(registers::spread_guard(
        problem.block.spread,
        problem.block.cols
    ));
    let split_operands =
        config.split_edge && eligible && provable && !spread_overhang && (lhs_check || rhs_check);
    let operands_inside =
        operands_inside::<EL, L, ER, V>(&lhs_view, &rhs_view, split_operands, problem.clone());

    for mat in 0..matrices {
        let batch = Coords::constant(batch_extents.clone()).unravel(mat.cast::<u32>());

        let mut acc = acc.matrix_accumulate::<E, A>(
            mat,
            problem.block.acc_dimensions,
            &problem.block.space,
            semiring.add(),
        );

        let acc_check = acc.check();
        let unroll = comptime!(eligible && !lhs_check && !rhs_check && !acc_check);

        // Interior instances prove the operand box once and read unguarded. The accumulator stays
        // guarded on both sides: it must never write outside the output.
        if split_operands {
            walk_split_at_box::<E, EL, L, ER, V, A>(
                lhs,
                rhs,
                &lhs_view,
                &rhs_view,
                &mut acc,
                &batch,
                operands_inside,
                problem.clone(),
                config,
                semiring,
            );
        } else {
            walk::<E, EL, L, ER, V, A>(
                lhs,
                &lhs_view,
                &rhs_view,
                &mut acc,
                &batch,
                problem.clone(),
                config,
                unroll,
                semiring,
            );
        }
    }
}

/// Whether every read of both operands lands inside them, where the walk is `split` at their box;
/// `false` otherwise.
#[cube]
fn operands_inside<EL: Numeric, L: Size, ER: Numeric, V: Size>(
    lhs_view: &Masked<'_, Vector<EL, L>, CoordsDyn>,
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    #[comptime] split: bool,
    #[comptime] problem: GatherProblem,
) -> bool {
    if split {
        box_in_bounds::<EL, L>(lhs_view, &problem.lhs_space, problem.block.lw)
            && box_in_bounds::<ER, V>(rhs_view, &problem.rhs_space, problem.block.vw)
    } else {
        comptime!(false).runtime()
    }
}

/// [`walk`] split at the operands' box: unguarded where they lie `inside` it, checked otherwise.
///
/// The split implies the block is in budget, and a proved walk reads no operand check, so only
/// the checked fallback stays rolled.
#[cube]
#[allow(clippy::too_many_arguments)]
fn walk_split_at_box<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, A: Size>(
    lhs: &Tile,
    rhs: &Tile,
    lhs_view: &Masked<'_, Vector<EL, L>, CoordsDyn>,
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    acc: &mut AccumulateView<'_, E, A>,
    batch: &Coords<u32>,
    inside: bool,
    #[comptime] problem: GatherProblem,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    if inside {
        walk::<E, EL, L, ER, V, A>(
            lhs,
            &lhs.nd_packed::<EL, L>(comptime!(Guard::Proved)),
            &rhs.nd_packed::<ER, V>(comptime!(Guard::Proved)),
            acc,
            batch,
            problem.clone(),
            config,
            comptime!(true),
            semiring,
        );
    } else {
        walk::<E, EL, L, ER, V, A>(
            lhs,
            lhs_view,
            rhs_view,
            acc,
            batch,
            problem.clone(),
            config,
            comptime!(false),
            semiring,
        );
    }
}

/// Whether every read the walk takes through `view` lands inside it, proven at the box's two
/// extreme corners. Does not cover columns overhanging the extent (a spread block's `nr`).
#[cube]
#[allow(clippy::needless_range_loop)]
fn box_in_bounds<T: Numeric, W: Size>(
    view: &Masked<'_, Vector<T, W>, CoordsDyn>,
    #[comptime] space: &Space,
    #[comptime] width: usize,
) -> bool {
    let rank = space.rank();
    let extents = comptime!(crate::line_extents(space, width, 0, rank));

    let mut near = CoordsDyn::new();
    let mut far = CoordsDyn::new();
    #[unroll]
    for p in 0..rank {
        near.push(0u32.runtime());
        far.push(comptime!(extents[p] as u32 - 1).runtime());
    }

    view.is_in_bounds(near) && view.is_in_bounds(far)
}

/// The `K` walk over one batch matrix: seed the block, sum `kc` rank-1 updates, commit it back.
#[cube]
fn walk<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, A: Size>(
    lhs: &Tile,
    lhs_view: &Masked<'_, Vector<EL, L>, CoordsDyn>,
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    acc: &mut AccumulateView<'_, E, A>,
    batch: &Coords<u32>,
    #[comptime] problem: GatherProblem,
    #[comptime] config: SoftwareMatmul,
    #[comptime] unroll: bool,
    #[comptime] semiring: Semiring,
) {
    // Comptime locals: `#[unroll(flag)]` and `0..n` bounds silently roll otherwise.
    let mr = problem.block.mr;
    let nr = problem.block.nr;
    let cols = problem.block.cols;
    let contracted_per_step = problem.block.contracted_per_step;
    let spread = problem.block.spread;
    let aw = problem.block.aw;
    let kc = problem.block.kc;

    let groups = comptime!(StepGroups::of(&problem, config));
    let source = comptime!(ComponentSource::new(&problem));

    let mut c = registers::seed::<E, V, A>(
        acc,
        contracted_per_step,
        spread,
        aw,
        comptime!(mr),
        comptime!(nr),
        comptime!(cols),
        unroll,
    );

    // One rhs vector per column, reused by every row; allocated once for the whole K walk.
    let mut b = Array::<Vector<E, V>>::new(comptime!(nr));
    let mut row_vectors = RowVectors::<EL, L>::new(lhs, &problem);

    // Tap by tap over the contracted dimensions before the fastest, so only the fastest one moves
    // in the step loop.
    let extents = problem.block.reduce_extents.clone();
    let tap_extents = comptime!(extents[..extents.len() - 1].to_vec());
    let run = problem.block.fastest_extent();
    let taps = tap_extents.iter().product::<usize>();
    comptime!(assert!(
        run.is_multiple_of(contracted_per_step),
        "contract gather: a step contracts {contracted_per_step} values of the fastest contracted \
         dimension, whose extent is {run}"
    ));
    // Scalars of the fastest dimension one read covers, and the steps it serves.
    let group = groups.steps_per_read(&problem) * contracted_per_step;
    let full_groups = run / group;
    let tail = run % group / contracted_per_step;
    // A small register block can still contract a large filter (e.g. a depthwise weight
    // gradient). Bound tap expansion separately while keeping the cells in registers.
    // See https://github.com/tracel-ai/burn/issues/6054.
    let unroll_taps = unroll && taps <= config.budget;
    let unroll_steps = unroll && kc <= config.budget && contracted_per_step == 1;

    #[unroll(unroll_taps)]
    for tap in 0..taps {
        let tap_coords = Coords::constant(tap_extents.clone()).unravel(tap.cast::<u32>());
        row_vectors.anchor(lhs_view, batch, &tap_coords, problem.clone(), unroll);
        #[unroll(unroll_steps)]
        for read in 0..full_groups {
            read_steps::<E, EL, L, ER, V>(
                lhs_view,
                rhs_view,
                &mut row_vectors,
                &mut c,
                &mut b,
                batch,
                &tap_coords,
                read * group,
                groups.steps_per_read(&problem),
                comptime!(groups),
                comptime!(source),
                unroll,
                problem.clone(),
                semiring,
            );
        }
        if tail > 0 {
            read_steps::<E, EL, L, ER, V>(
                lhs_view,
                rhs_view,
                &mut row_vectors,
                &mut c,
                &mut b,
                batch,
                &tap_coords,
                full_groups * group,
                comptime!(tail),
                comptime!(groups),
                comptime!(source),
                unroll,
                problem.clone(),
                semiring,
            );
        }
    }

    registers::commit::<E, V, A>(
        acc,
        c,
        contracted_per_step,
        spread,
        aw,
        comptime!(mr),
        comptime!(nr),
        comptime!(cols),
        unroll,
    );
}

/// `steps` consecutive contracted steps of the tap `tap_coords` from scalar `first` of the fastest
/// dimension, served by one read of the row vectors.
#[cube]
fn read_steps<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size>(
    lhs_view: &Masked<'_, Vector<EL, L>, CoordsDyn>,
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    row_vectors: &mut RowVectors<'_, EL, L>,
    c: &mut Array<Vector<E, V>>,
    b: &mut Array<Vector<E, V>>,
    batch: &Coords<u32>,
    tap_coords: &Coords<u32>,
    first: usize,
    #[comptime] steps: usize,
    #[comptime] groups: StepGroups,
    #[comptime] source: ComponentSource,
    #[comptime] unroll: bool,
    #[comptime] problem: GatherProblem,
    #[comptime] semiring: Semiring,
) {
    let contracted_per_step = problem.block.contracted_per_step;
    row_vectors.read(
        lhs_view,
        batch,
        &step_coords(tap_coords, first.cast::<u32>()),
        problem.clone(),
        unroll,
    );
    #[unroll]
    for step in 0..steps {
        let reduce_coords = step_coords(
            tap_coords,
            (first + step * comptime!(contracted_per_step)).cast::<u32>(),
        );
        rank1_update::<E, EL, L, ER, V>(
            lhs_view,
            rhs_view,
            row_vectors,
            c,
            b,
            batch,
            &reduce_coords,
            groups.component(step, source),
            unroll,
            problem.clone(),
            semiring,
        );
    }
}

/// One gathered rank-1 update over the row vectors already read, each other read hoisted to the
/// coarsest cell its operand is invariant over.
#[cube]
#[allow(clippy::too_many_arguments)]
fn rank1_update<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size>(
    lhs_view: &Masked<'_, Vector<EL, L>, CoordsDyn>,
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    row_vectors: &mut RowVectors<'_, EL, L>,
    c: &mut Array<Vector<E, V>>,
    b: &mut Array<Vector<E, V>>,
    batch: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    #[comptime] source: ComponentSource,
    #[comptime] unroll: bool,
    #[comptime] problem: GatherProblem,
    #[comptime] semiring: Semiring,
) {
    let rows_per_vector = problem.rows_per_vector();
    read_shared_rhs::<E, ER, V>(rhs_view, b, batch, reduce_coords, unroll, problem.clone());
    #[unroll(unroll)]
    for row_vector in 0..problem.row_vector_count() {
        #[unroll]
        for component in 0..rows_per_vector {
            row_update::<E, EL, L, ER, V>(
                lhs_view,
                rhs_view,
                &*row_vectors,
                c,
                &*b,
                batch,
                reduce_coords,
                row_vector,
                component,
                source,
                unroll,
                problem.clone(),
                semiring,
            );
        }
    }
}

/// The rhs vectors every row reuses into `b`, where the rhs is free of the rows.
#[cube]
fn read_shared_rhs<E: Numeric, ER: Numeric, V: Size>(
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    b: &mut Array<Vector<E, V>>,
    batch: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    #[comptime] unroll: bool,
    #[comptime] problem: GatherProblem,
) {
    if comptime!(problem.rhs == RhsRole::FreeOfRow) {
        read_rhs_row::<E, ER, V>(rhs_view, b, batch, reduce_coords, unroll, problem);
    }
}

/// The rhs vector of each column at the first row, into `b`.
#[cube]
fn read_rhs_row<E: Numeric, ER: Numeric, V: Size>(
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    b: &mut Array<Vector<E, V>>,
    batch: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    #[comptime] unroll: bool,
    #[comptime] problem: GatherProblem,
) {
    #[unroll(unroll)]
    for n in 0..problem.block.nr {
        b[n] = Vector::<E, V>::cast_from(cell_read::<ER, V>(
            rhs_view,
            batch,
            0u32,
            n as u32,
            reduce_coords,
            comptime!(Side::Rhs),
            problem.clone(),
        ));
    }
}

/// [`rank1_update`] of the block row the `component`-th row of row vector `row_vector` is, its
/// row-invariant reads taken once.
#[cube]
#[allow(clippy::too_many_arguments)]
fn row_update<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size>(
    lhs_view: &Masked<'_, Vector<EL, L>, CoordsDyn>,
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    row_vectors: &RowVectors<'_, EL, L>,
    c: &mut Array<Vector<E, V>>,
    b: &Array<Vector<E, V>>,
    batch: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    row_vector: usize,
    #[comptime] component: usize,
    #[comptime] source: ComponentSource,
    #[comptime] unroll: bool,
    #[comptime] problem: GatherProblem,
    #[comptime] semiring: Semiring,
) {
    let nr = problem.block.nr;
    let i = row_vector * comptime!(problem.rows_per_vector()) + component;
    let a_row = row_lhs::<E, EL, L, V>(
        row_vectors,
        reduce_coords,
        row_vector,
        component,
        source,
        problem.clone(),
    );
    let b_row = row_rhs::<E, ER, V>(rhs_view, batch, reduce_coords, i, problem.clone());
    #[unroll(unroll)]
    for n in 0..nr {
        let a = cell_lhs::<E, EL, L, V>(
            lhs_view,
            batch,
            reduce_coords,
            a_row,
            i,
            n,
            component,
            source,
            problem.clone(),
        );
        let v = cell_rhs::<E, ER, V>(
            rhs_view,
            b,
            batch,
            reduce_coords,
            b_row,
            i,
            n,
            problem.clone(),
        );
        // One semiring step, for the reason [`registers::rank1_update`] gives.
        c[i * nr + n] = semiring.step::<Vector<E, V>>(a, v, c[i * nr + n]);
    }
}

/// The lhs value of a row free of the columns, read once for the row; zero, evaluated away,
/// where the cell loop reads it.
#[cube]
fn row_lhs<E: Numeric, EL: Numeric, L: Size, V: Size>(
    row_vectors: &RowVectors<'_, EL, L>,
    reduce_coords: &Coords<u32>,
    row_vector: usize,
    #[comptime] component: usize,
    #[comptime] source: ComponentSource,
    #[comptime] problem: GatherProblem,
) -> Vector<E, V> {
    if comptime!(problem.lhs == LhsRole::FreeOfColumn) {
        vector_component::<E, EL, L, V>(
            row_vectors.vector(row_vector),
            reduce_coords,
            source,
            component,
            problem.block.lw,
            problem.block.reduce.len() - 1,
        )
    } else {
        Vector::<E, V>::cast_from(E::from_int(0))
    }
}

/// The rhs value of a row it holds for the whole of, read once for the row; zero, evaluated
/// away, where it is read otherwise.
#[cube]
fn row_rhs<E: Numeric, ER: Numeric, V: Size>(
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    batch: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    i: usize,
    #[comptime] problem: GatherProblem,
) -> Vector<E, V> {
    if comptime!(problem.rhs == RhsRole::PerRow) {
        Vector::<E, V>::cast_from(cell_read::<ER, V>(
            rhs_view,
            batch,
            i as u32,
            0u32,
            reduce_coords,
            comptime!(Side::Rhs),
            problem.clone(),
        ))
    } else {
        Vector::<E, V>::cast_from(E::from_int(0))
    }
}

/// The lhs value of the cell at row `i`, column `n`: read for the cell where each column is a
/// different value, the row's `a_row` otherwise.
#[cube]
#[allow(clippy::too_many_arguments)]
fn cell_lhs<E: Numeric, EL: Numeric, L: Size, V: Size>(
    lhs_view: &Masked<'_, Vector<EL, L>, CoordsDyn>,
    batch: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    a_row: Vector<E, V>,
    i: usize,
    n: usize,
    #[comptime] component: usize,
    #[comptime] source: ComponentSource,
    #[comptime] problem: GatherProblem,
) -> Vector<E, V> {
    if comptime!(problem.lhs == LhsRole::PerCell) {
        vector_component::<E, EL, L, V>(
            cell_read::<EL, L>(
                lhs_view,
                batch,
                i as u32,
                n as u32,
                reduce_coords,
                comptime!(Side::Lhs),
                problem.clone(),
            ),
            reduce_coords,
            source,
            component,
            problem.block.lw,
            problem.block.reduce.len() - 1,
        )
    } else {
        a_row
    }
}

/// The rhs value of the cell at row `i`, column `n`, from where the rhs varies: the column's
/// shared `b`, the row's `b_row`, or read for the cell.
#[cube]
#[allow(clippy::too_many_arguments)]
fn cell_rhs<E: Numeric, ER: Numeric, V: Size>(
    rhs_view: &Masked<'_, Vector<ER, V>, CoordsDyn>,
    b: &Array<Vector<E, V>>,
    batch: &Coords<u32>,
    reduce_coords: &Coords<u32>,
    b_row: Vector<E, V>,
    i: usize,
    n: usize,
    #[comptime] problem: GatherProblem,
) -> Vector<E, V> {
    match comptime!(problem.rhs) {
        RhsRole::FreeOfRow => b[n],
        RhsRole::PerRow => b_row,
        RhsRole::PerCell => Vector::<E, V>::cast_from(cell_read::<ER, V>(
            rhs_view,
            batch,
            i as u32,
            n as u32,
            reduce_coords,
            comptime!(Side::Rhs),
            problem.clone(),
        )),
    }
}

/// How the steps of one tap group under a read of the lhs, decided once from the problem.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StepGroups {
    /// One lhs vector serves `lw` consecutive steps, each its component at a fixed position: the
    /// vector is read once and every step takes its own component.
    PerVector,
    /// One read a step, taking the component [`ComponentSource`] names: scalar widths, several
    /// contracted values a step, vectors along the rows or columns, a component index that drifts
    /// from the walk, and an lhs spanning the columns without `component_fanout`.
    PerStep,
}

impl StepGroups {
    fn of(problem: &GatherProblem, config: SoftwareMatmul) -> Self {
        let fixed_components = problem.block.lw > 1
            && problem.block.contracted_per_step == 1
            && problem.lhs_vector_dimension == LhsVectorDimension::Contracted
            && problem.block.component_index_exact()
            && (problem.lhs == LhsRole::FreeOfColumn || config.component_fanout);
        if fixed_components {
            Self::PerVector
        } else {
            Self::PerStep
        }
    }

    /// The steps one read of the row vectors serves.
    fn steps_per_read(self, problem: &GatherProblem) -> usize {
        match self {
            Self::PerVector => problem.block.lw,
            Self::PerStep => 1,
        }
    }

    /// Where step `step` of a read takes its component from.
    fn component(self, step: usize, source: ComponentSource) -> ComponentSource {
        match self {
            Self::PerVector => ComponentSource::Fixed(step),
            Self::PerStep => source,
        }
    }
}

/// Which part of one lhs vector a contracted step reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ComponentSource {
    /// The whole vector: its components are the step's several contracted values, or the cells of
    /// a column-vectorized lhs.
    Whole,
    /// The component of the row being updated: each component of a row-vectorized lhs is a row.
    RowComponent,
    /// The component at this fixed position.
    Fixed(usize),
    /// The component the fastest contracted coordinate lands on, taken at run time.
    FromCoords,
}

impl ComponentSource {
    fn new(problem: &GatherProblem) -> Self {
        let (dimension, per_step, lw) = (
            problem.lhs_vector_dimension,
            problem.block.contracted_per_step,
            problem.block.lw,
        );
        match (dimension, per_step, lw) {
            (LhsVectorDimension::Columns, _, _) | (LhsVectorDimension::Contracted, 2.., _) => {
                Self::Whole
            }
            (LhsVectorDimension::Rows, _, _) => Self::RowComponent,
            (LhsVectorDimension::Contracted, _, 1) => Self::Fixed(0),
            (LhsVectorDimension::Contracted, _, _) => Self::FromCoords,
        }
    }
}

/// The component of one lhs vector a step reads, widened into the accumulate
/// element. `component` is the row of a row-vectorized lhs.
#[cube]
fn vector_component<E: Numeric, EL: Numeric, L: Size, V: Size>(
    vector: Vector<EL, L>,
    reduce_coords: &Coords<u32>,
    #[comptime] source: ComponentSource,
    #[comptime] component: usize,
    #[comptime] lw: usize,
    #[comptime] k_dimension_idx: usize,
) -> Vector<E, V> {
    match source {
        ComponentSource::Whole => Vector::<E, V>::cast_from(vector),
        ComponentSource::RowComponent => {
            Vector::<E, V>::cast_from(vector.extract(comptime!(component)))
        }
        ComponentSource::Fixed(position) => {
            Vector::<E, V>::cast_from(vector.extract(comptime!(position)))
        }
        ComponentSource::FromCoords => {
            coords_component::<E, EL, L, V>(vector, reduce_coords, lw, k_dimension_idx)
        }
    }
}
/// The component of `vector` the fastest contracted coordinate lands on, taken at run time.
#[cube]
fn coords_component<E: Numeric, EL: Numeric, L: Size, V: Size>(
    vector: Vector<EL, L>,
    reduce_coords: &Coords<u32>,
    #[comptime] lw: usize,
    #[comptime] k_dimension_idx: usize,
) -> Vector<E, V> {
    let last_k = reduce_coords.at(comptime!(k_dimension_idx));
    Vector::<E, V>::cast_from(
        vector.extract_dynamic((last_k % comptime!(lw as u32)).cast::<usize>()),
    )
}
