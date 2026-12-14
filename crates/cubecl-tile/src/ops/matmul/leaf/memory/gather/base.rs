//! N-D contraction dispatch for multiple contracted dimensions, projected operands and procedural
//! filters.

use cubecl::prelude::*;

use super::{nd, separable};

use super::super::base::contracted_per_step as reconciled_step;
use super::super::shape::ContractShape;
use crate::algebra::semiring::Semiring;
use crate::layout::projection::base::Projection;
use crate::operand::boundary::Boundary;
use crate::operand::decline::{Decline, LhsVectorMisfit};
use crate::ops::matmul::leaf::Side;
use crate::ops::matmul::software_matmul::SoftwareMatmul;
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::matrix::MatrixDimensions;
use crate::tile::base::Tile;
use crate::tile::kind::memory::base::{Guard, Memory};
use crate::tile::kind::plane::registers::{RA, RegisterData, register_line_width};
use crate::tile::kind::procedural::normalization::{Normalization, TapSupport};

/// Where the gathered lhs's vectors run, which decides what one read serves.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LhsVectorDimension {
    /// Along the fastest contracted dimension: one read serves several contracted steps of one row.
    Contracted,
    /// Along the accumulator's innermost row dimension: one read serves one contracted step of
    /// several rows, each component its own row, so nothing is summed across components.
    Rows,
    /// Along the accumulator's columns: the vector read is the cell.
    Columns,
}

impl LhsVectorDimension {
    /// The placement of an lhs vectorized `lw` wide in a contraction of `lhs` and `rhs` into `acc`,
    /// or the [`Decline`] saying why the dimension it lies along cannot be served. A one-wide
    /// vector has no direction and reads as a contracted step.
    ///
    /// # Errors
    ///
    /// [`Decline::LhsVectorNotServed`] where the dimension the vector lies along is neither
    /// contracted nor one the instruction reads lines of.
    pub fn of(lhs: &Space, rhs: &Space, acc: &Space, lw: usize) -> Result<Self, Decline> {
        if lw == 1 {
            return Ok(LhsVectorDimension::Contracted);
        }
        let vectorized = lhs.dimension_at(lhs.rank() - 1);
        let refuse = |why| {
            Err(Decline::LhsVectorNotServed {
                dimension: vectorized,
                why,
            })
        };
        let reduce = Space::contracted(&[lhs, rhs], acc);
        let col = acc.dimension_at(acc.rank() - 1);
        if reduce.last() == Some(&vectorized) {
            return Ok(LhsVectorDimension::Contracted);
        }
        if vectorized == col {
            return Ok(LhsVectorDimension::Columns);
        }
        let row = MatrixDimensions::accumulator(acc, lhs)
            .col_split
            .checked_sub(1)
            .map(|position| acc.dimension_at(position));
        if row != Some(vectorized) {
            return refuse(LhsVectorMisfit::DimensionNotServed);
        }
        if lhs.contains(col) {
            return refuse(LhsVectorMisfit::SpansColumns);
        }
        if !acc.extent(vectorized).is_multiple_of(lw) {
            return refuse(LhsVectorMisfit::RowsNotWholeVectors);
        }
        Ok(LhsVectorDimension::Rows)
    }
}

/// Whether the lhs varies over the accumulator's innermost dimension.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LhsRole {
    /// Free of the column: one read serves every cell of a row.
    FreeOfColumn,
    /// Spans the column: read per cell.
    PerCell,
}

impl LhsRole {
    /// The role of an lhs spanning `lhs` against an accumulator whose innermost dimension is
    /// `col`.
    fn of(lhs: &Space, col: Dimension) -> Self {
        if lhs.contains(col) {
            LhsRole::PerCell
        } else {
            LhsRole::FreeOfColumn
        }
    }
}

/// How the rhs varies over the accumulator's row.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RhsRole {
    /// Free of the row: its `nr` vectors are reused down every row.
    FreeOfRow,
    /// Varies down the rows but holds for a whole row of cells.
    PerRow,
    /// Varies cell by cell.
    PerCell,
}

impl RhsRole {
    /// The role of an rhs spanning `rhs` against an accumulator whose two innermost dimensions
    /// are `row` and `col`.
    fn of(rhs: &Space, row: Dimension, col: Dimension) -> Self {
        if !rhs.contains(row) {
            return RhsRole::FreeOfRow;
        }
        if rhs.contains(col) {
            RhsRole::PerCell
        } else {
            RhsRole::PerRow
        }
    }
}

/// The accumulator scope at which one factor's complete tap walk is computed and cached.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FactorReuse {
    /// Once for the entire accumulator block.
    Block,
    /// Once for each accumulator row.
    Row,
    /// Once for each accumulator column.
    Column,
    /// Once for each accumulator cell.
    Cell,
}

impl FactorReuse {
    /// The scope a factor varying over these two dimensions can be cached at.
    pub fn of(varies_row: bool, varies_col: bool) -> Self {
        let by_row_then_col = [
            [FactorReuse::Block, FactorReuse::Column],
            [FactorReuse::Row, FactorReuse::Cell],
        ];
        by_row_then_col[usize::from(varies_row)][usize::from(varies_col)]
    }
}

/// The gather-specific comptime geometry over the shared [`ContractShape`].
#[derive(Clone, Debug)]
pub struct GatherProblem {
    pub block: ContractShape,
    pub lhs_space: Space,
    pub rhs_space: Space,
    /// The lhs's factor count, one per contracted dimension; `None` takes the general schedule.
    pub factors: Option<usize>,
    /// Factor-local normalization requested by the procedural lhs.
    pub normalization: Option<Normalization>,
    /// The separable walk's weight count: taps of each factor, summed.
    pub taps: usize,
    /// Where each factor's taps start in that walk.
    pub offsets: Vec<usize>,
    /// Maximal reuse of each factor's tap walk within one accumulator block.
    pub factor_reuse: Vec<FactorReuse>,
    /// How each operand varies over the accumulator's own dimensions.
    pub lhs: LhsRole,
    pub rhs: RhsRole,
    /// Where the lhs's vectors run.
    pub lhs_vector_dimension: LhsVectorDimension,
}

impl GatherProblem {
    /// How many accumulator rows one lhs vector serves: its components when vectorized along the
    /// rows.
    pub fn rows_per_vector(&self) -> usize {
        match self.lhs_vector_dimension {
            LhsVectorDimension::Rows => self.block.lw,
            LhsVectorDimension::Contracted | LhsVectorDimension::Columns => 1,
        }
    }

    /// The space `side` spans.
    pub fn space(&self, side: Side) -> &Space {
        match side {
            Side::Lhs => &self.lhs_space,
            Side::Rhs => &self.rhs_space,
        }
    }

    /// The vector width `side` is read at.
    pub fn width(&self, side: Side) -> usize {
        match side {
            Side::Lhs => self.block.lw,
            Side::Rhs => self.block.vw,
        }
    }

    /// The lhs vectors one contracted step reads.
    pub fn row_vector_count(&self) -> usize {
        self.block.mr / self.rows_per_vector()
    }
}

impl GatherProblem {
    #[allow(clippy::too_many_arguments)]
    fn new(
        lhs: &Space,
        rhs: &Space,
        rhs_projection: &Projection,
        block: ContractShape,
        factors: Option<usize>,
        factor_dependencies: Option<Vec<(bool, bool)>>,
        normalization: Option<Normalization>,
        rhs_boundaries: &[Option<Boundary>],
    ) -> Self {
        let rank = block.space.rank();
        let col = block.space.dimension_at(rank - 1);
        let row = block.space.dimension_at(rank - 2);
        let lhs_role = LhsRole::of(lhs, col);
        let rhs_role = RhsRole::of(rhs, row, col);
        let lhs_vector_dimension = LhsVectorDimension::of(lhs, rhs, &block.space, block.lw)
            .unwrap_or_else(|r| panic!("{r}"));
        assert_separable(factors, rhs_projection, &block, rhs.contains(col));
        assert_normalization(normalization.as_ref(), factors, rhs_projection, &block, lhs);
        let in_bounds = matches!(&normalization, Some(n) if n.taps == TapSupport::InBounds);
        let factor_reuse = factorization_reuses(
            factors,
            factor_dependencies,
            &block.reduce,
            in_bounds,
            rhs_projection,
            rhs_boundaries,
            [row, col],
        );
        let offsets = block
            .reduce_extents
            .iter()
            .scan(0, |start, taps| {
                let at = *start;
                *start += taps;
                Some(at)
            })
            .collect();

        let problem = Self {
            taps: block.reduce_extents.iter().sum(),
            block,
            lhs_space: lhs.clone(),
            rhs_space: rhs.clone(),
            offsets,
            factor_reuse,
            factors,
            normalization,
            lhs: lhs_role,
            rhs: rhs_role,
            lhs_vector_dimension,
        };
        problem.assert_operand_shapes();
        problem
    }

    /// Assert each operand is vectorized along a dimension the leaf serves.
    fn assert_operand_shapes(&self) {
        let (lhs, rhs, acc) = (&self.lhs_space, &self.rhs_space, &self.block.space);
        let reduce = &self.block.reduce;
        let (lhs_vec_len, rhs_vec_len) = (self.block.lw, self.block.vw);
        assert!(
            !reduce.is_empty(),
            "contract gather: the operands contract no dimension against the accumulator"
        );
        // An rhs-only contracted dimension would take the `fastest` slot; name that constraint
        // instead.
        for &dimension in reduce {
            assert!(
                lhs.contains(dimension),
                "contract gather: the lhs must span every contracted dimension, but {dimension:?} is \
                 contracted by the rhs alone"
            );
        }
        let fastest = self.block.fastest_dimension();
        // A scalar rhs need not span either dimension, so a weight shared by every column can omit
        // it.
        let rhs_vectorized = rhs.dimension_at(rhs.rank() - 1);
        assert!(
            rhs_vec_len == 1
                || rhs_vectorized == acc.dimension_at(acc.rank() - 1)
                || rhs_vectorized == fastest,
            "contract gather: a vectorized rhs must be vectorized along the accumulator's \
             innermost dimension or the fastest contracted dimension {fastest:?}"
        );
        // A per-cell lhs read covers `rhs_vec_len` columns only when vectorized along the column
        // dimension.
        assert!(
            self.lhs == LhsRole::FreeOfColumn
                || self.lhs_vector_dimension == LhsVectorDimension::Columns
                || rhs_vec_len == 1,
            "contract gather: an lhs spanning the accumulator's innermost dimension needs a value per \
             column, so that dimension must be the one it is vectorized along (the accumulator is \
             {rhs_vec_len} wide, the lhs is {lhs_vec_len} wide)"
        );
        assert!(
            self.lhs_vector_dimension != LhsVectorDimension::Columns || lhs_vec_len == rhs_vec_len,
            "contract gather: a column-vectorized lhs is read as the cell itself, so its vector \
             width ({lhs_vec_len}) must be the accumulator's ({rhs_vec_len})"
        );
    }
}

/// Asserts that a separable lhs of `factors` factors has one per contracted dimension of `block`,
/// over operands the separable schedule serves.
fn assert_separable(
    factors: Option<usize>,
    rhs_projection: &Projection,
    block: &ContractShape,
    rhs_spans_col: bool,
) {
    let Some(factors) = factors else {
        return;
    };
    assert_eq!(
        factors,
        block.reduce.len(),
        "contract gather: a separable lhs needs one factor per contracted dimension"
    );
    assert_separable_shapes(rhs_projection, &block.space, rhs_spans_col);
}

/// Asserts that a factor `normalization` lies on a separable lhs, over whole contracted
/// dimensions, and that its in-bounds taps read a mask that factorizes.
fn assert_normalization(
    normalization: Option<&Normalization>,
    factors: Option<usize>,
    rhs_projection: &Projection,
    block: &ContractShape,
    lhs: &Space,
) {
    let Some(normalization) = normalization else {
        return;
    };
    assert!(
        factors.is_some(),
        "contract gather: factor normalization needs a separable lhs"
    );
    for &dimension in &block.reduce {
        assert!(
            normalization.over.contains(dimension)
                && normalization.over.shape().extent_raw(dimension)
                    == lhs.shape().extent_raw(dimension),
            "contract gather: a normalized factor dimension cannot be partitioned between \
             .normalized() and the gather leaf; calling .normalized() below a split \
             normalizes each chunk independently"
        );
    }
    if normalization.taps == TapSupport::InBounds {
        assert_factorized_mask(rhs_projection, &block.reduce);
    }
}

/// [`factor_reuses`] of a factorization into `factors` factors, which `dependencies` accompany;
/// none where there is no factorization.
fn factorization_reuses(
    factors: Option<usize>,
    dependencies: Option<Vec<(bool, bool)>>,
    reduce: &[Dimension],
    in_bounds: bool,
    rhs_projection: &Projection,
    rhs_boundaries: &[Option<Boundary>],
    row_col: [Dimension; 2],
) -> Vec<FactorReuse> {
    match (factors, dependencies) {
        (Some(factors), Some(dependencies)) => factor_reuses(
            dependencies,
            factors,
            reduce,
            in_bounds,
            rhs_projection,
            rhs_boundaries,
            row_col,
        ),
        (None, None) => Vec::new(),
        _ => panic!("contract gather: factor dependencies must accompany the factorization"),
    }
}

/// The reuse of each of `factors` factors' tap walks, from the accumulator dimensions each varies
/// over, `[row, col]`, and, where its taps read only `in_bounds`, those its masked bound moves
/// with.
fn factor_reuses(
    dependencies: Vec<(bool, bool)>,
    factors: usize,
    reduce: &[Dimension],
    in_bounds: bool,
    rhs_projection: &Projection,
    rhs_boundaries: &[Option<Boundary>],
    [row, col]: [Dimension; 2],
) -> Vec<FactorReuse> {
    assert_eq!(dependencies.len(), factors);
    dependencies
        .into_iter()
        .enumerate()
        .map(|(f, (varies_row, varies_col))| {
            let masked = |dimension| {
                in_bounds
                    && masked_bound_depends_on(rhs_projection, rhs_boundaries, reduce[f], dimension)
            };
            FactorReuse::of(varies_row || masked(row), varies_col || masked(col))
        })
        .collect()
}

/// Whether a rectangular source mask factorizes: no physical input axis is moved by two
/// contracted dimensions.
fn assert_factorized_mask(rhs: &Projection, reduce: &[Dimension]) {
    for (f, &dimension) in reduce.iter().enumerate() {
        if !rhs.dimensions().contains(&dimension) {
            continue;
        }
        for pa in rhs.carriers(dimension) {
            for &other in &reduce[(f + 1)..] {
                assert!(
                    !rhs.physical_axis(pa)
                        .as_stated()
                        .terms
                        .iter()
                        .any(|term| term.dimension == other),
                    "contract gather: TapSupport::InBounds needs each contracted dimension to move distinct \
                     input dimensions; {dimension:?} and {other:?} both move physical axis {pa}"
                );
            }
        }
    }
}

/// Whether the physical bound tested for `tap` also moves with accumulator `dimension`.
fn masked_bound_depends_on(
    rhs: &Projection,
    boundaries: &[Option<Boundary>],
    tap: Dimension,
    dimension: Dimension,
) -> bool {
    rhs.dimensions().contains(&tap)
        && rhs.carriers(tap).iter().any(|&pa| {
            boundaries
                .get(pa)
                .copied()
                .flatten()
                .is_some_and(Boundary::masks)
                && rhs
                    .physical_axis(pa)
                    .as_stated()
                    .terms
                    .iter()
                    .any(|term| term.dimension == dimension)
        })
}

/// N-D variant of [`direct::contract`](super::direct::contract) for multiple contracted dimensions
/// or projected operands; a separable lhs takes its own schedule.
#[cube]
pub fn contract<E: Numeric, EL: Numeric, ER: Numeric>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] space: &Space,
    #[comptime] contracted_per_step: usize,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let rw = rhs.vector_size();
    let aw = comptime!(acc.store().vector_size());
    // Anything but a matched pair or a scalar sink is refused, so this divides exactly.
    comptime!(assert!(
        rw == aw || aw == 1,
        "contract gather: a rhs staged wider than its sink spreads its units across scalar cells, \
         so the accumulator must be served scalar (rhs {rw}, accumulator {aw})"
    ));
    let factors = lhs.factors();
    let problem = gather_problem(lhs, rhs, space, contracted_per_step, aw);

    if comptime!(factors.is_some()) {
        separable_contract::<E, EL, ER>(acc, lhs, rhs, problem, config, semiring);
    } else {
        nd_contract::<E, EL, ER>(acc, lhs, rhs, problem, config, semiring);
    }
}

/// Whether `lhs · rhs` is read a cell at a time: an operand is gathered through its projection or
/// computed from its coordinates.
#[cube]
pub fn needs_gather(lhs: &Tile, rhs: &Tile) -> comptime_type!(bool) {
    let lhs_gathered = lhs.gathered();
    let rhs_gathered = rhs.gathered();
    let lhs_procedural = lhs.is_procedural();
    let rhs_procedural = rhs.is_procedural();
    comptime!(lhs_gathered || rhs_gathered || lhs_procedural || rhs_procedural)
}

/// The geometry of gathering `lhs · rhs` over `space` into cells `aw` wide.
#[cube]
fn gather_problem(
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] space: &Space,
    #[comptime] contracted_per_step: usize,
    #[comptime] aw: usize,
) -> comptime_type!(GatherProblem) {
    let lw = lhs.vector_size();
    let rw = rhs.vector_size();
    let factors = lhs.factors();
    let normalization = lhs.factor_normalization();
    let rhs_projection = rhs.projection();
    let rhs_boundaries = rhs.separable_boundaries();
    let rank = space.rank();
    let factor_dependencies = lhs.factor_dependencies(
        factors,
        space.dimension_at(rank - 2),
        space.dimension_at(rank - 1),
    );

    comptime!(GatherProblem::new(
        &lhs.placement().space,
        &rhs.placement().space,
        &rhs_projection,
        ContractShape::new(
            &lhs.placement().space,
            &rhs.placement().space,
            space.clone(),
            contracted_per_step,
            lw,
            rw,
            aw
        ),
        factors,
        factor_dependencies,
        normalization,
        &rhs_boundaries,
    ))
}

/// [`contract`] into the lines of the register block `held`, a sum over `space` that is neither
/// seeded from memory nor stored.
///
/// # Assumptions
///
/// - `lhs` and `rhs` are unscaled.
/// - `lhs` is a buffer or a recipe evaluated whole at each coordinate.
/// - Their walk fills the block: its rows, its columns, its line width, the values a step sums,
///   and one matrix.
#[cube]
pub fn contract_held<E: Numeric, EL: Numeric, ER: Numeric>(
    held: &mut RegisterData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] space: &Space,
) {
    let lhs_scaled = lhs.quantized();
    let rhs_scaled = rhs.quantized();
    comptime!(assert!(
        !lhs_scaled && !rhs_scaled,
        "mma: a gathered operand reaches a register block unscaled; contract a scaled one into a \
         memory window's stage, decoded"
    ));
    let factors = lhs.factors();
    comptime!(assert!(
        factors.is_none(),
        "mma: a register block gathers a lhs evaluated whole; contract a factorized one, on its \
         separable schedule, into a memory window"
    ));
    let (width, step) = (held.vector_size(), held.contracted_per_step());
    // A block summing runs drains each into one value.
    let aw = comptime!(if step > 1 { 1 } else { width });
    let lw = lhs.vector_size();
    let rw = rhs.vector_size();
    let contracted_per_step = comptime!(reconciled_step(
        &lhs.placement().space,
        &rhs.placement().space,
        space,
        lw,
        rw,
        aw
    ));
    let problem = gather_problem(lhs, rhs, space, contracted_per_step, aw);
    let (mr, nr) = (held.mr(), held.nr());
    comptime!(assert_block_filled(&problem.block, [mr, nr], width, step));
    walk_held::<E, EL, ER>(held, lhs, rhs, problem);
}

/// The walk of `problem` into the lines of `held`.
#[cube]
fn walk_held<E: Numeric, EL: Numeric, ER: Numeric>(
    held: &mut RegisterData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] problem: GatherProblem,
) {
    let config = held.config();
    let semiring = comptime!(held.accumulation().semiring("RegisterData::mma"));
    register_line_width(held.vector_size());
    let size!(L) = problem.block.lw;
    let lhs_view = lhs.nd_packed::<EL, L>(comptime!(Guard::Checked));
    let rhs_view = rhs.nd_packed::<ER, RA>(comptime!(Guard::Checked));
    // The block outlives the call, so it is never indexed at runtime where it fits in registers.
    let unroll = comptime!(problem.block.scalars() <= config.budget_register_count);
    let batch_extents = problem.block.batch_extents();
    let batch = Coords::constant(batch_extents.clone()).unravel(0u32.runtime());

    nd::walk::<E, EL, L, ER, RA>(
        lhs,
        &lhs_view,
        &rhs_view,
        held.lines_mut::<E>(),
        &batch,
        problem.clone(),
        config,
        unroll,
        semiring,
    );
}

/// Panics where a walk over `shape` does not fill a register block of `edges` rows and columns, in
/// lines `width` wide summing `contracted_per_step` values a step.
fn assert_block_filled(
    shape: &ContractShape,
    edges: [usize; 2],
    width: usize,
    contracted_per_step: usize,
) {
    let walked = (
        [shape.mr, shape.nr],
        shape.line_width(),
        shape.contracted_per_step,
    );
    assert!(
        walked == (edges, width, contracted_per_step) && shape.matrices() == 1,
        "mma: a gathered contraction of {} matrices, {walked:?} as edges, line width and values a \
         step, does not fill the held block of {:?}; open the sum against operands of this shape",
        shape.matrices(),
        (edges, width, contracted_per_step)
    );
}

/// [`contract`] through the separable schedule.
#[cube]
fn separable_contract<E: Numeric, EL: Numeric, ER: Numeric>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] problem: GatherProblem,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let (contracted_per_step, lw) =
        comptime!((problem.block.contracted_per_step, problem.block.lw));
    // A separable lhs serves one value a step; the block is the accumulator's width.
    comptime!(assert!(
        contracted_per_step == 1 && lw == 1,
        "contract gather: a separable lhs needs scalar weights, one value a step"
    ));
    let size!(V) = problem.block.vw;
    let size!(A) = problem.block.aw;
    separable::contract::<E, EL, ER, V, A>(acc, lhs, rhs, problem, config, semiring);
}

/// [`contract`] through the N-D nest.
#[cube]
fn nd_contract<E: Numeric, EL: Numeric, ER: Numeric>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] problem: GatherProblem,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    if problem.block.contracted_per_step > 1 {
        summing_nd_contract::<E, EL, ER>(acc, lhs, rhs, problem, config, semiring);
    } else {
        lined_nd_contract::<E, EL, ER>(acc, lhs, rhs, problem, config, semiring);
    }
}

/// [`nd_contract`] where a step sums a run of contracted values into one accumulator value.
#[cube]
fn summing_nd_contract<E: Numeric, EL: Numeric, ER: Numeric>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] problem: GatherProblem,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let size!(W) = problem.block.contracted_per_step;
    let size!(A) = 1usize;
    nd::nest::<E, EL, W, ER, W, A>(acc, lhs, rhs, problem, config, semiring);
}

/// [`nd_contract`] where a step takes one contracted value.
#[cube]
fn lined_nd_contract<E: Numeric, EL: Numeric, ER: Numeric>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] problem: GatherProblem,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let size!(W) = problem.block.lw;
    let size!(V) = problem.block.vw;
    let size!(A) = problem.block.aw;
    nd::nest::<E, EL, W, ER, V, A>(acc, lhs, rhs, problem, config, semiring);
}

/// Assert the extra operand shapes the separable schedule assumes; fails at comptime.
fn assert_separable_shapes(rhs: &Projection, acc: &Space, rhs_spans_col: bool) {
    let col = acc.dimension_at(acc.rank() - 1);
    assert!(
        rhs_spans_col,
        "contract gather: the separable schedule walks the accumulator's columns by stepping the \
         rhs's innermost physical axis, so the rhs must span {col:?}"
    );
    let innermost = rhs.physical_axis(rhs.physical_rank() - 1);
    assert!(
        innermost.as_stated().is_identity(col),
        "contract gather: the separable schedule steps the rhs's innermost physical axis once per \
         accumulator column, so that dimension must be {col:?} at coefficient 1"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::projection::axis_map::PhysicalAxisMap;
    use crate::ops::matmul::software_matmul::SoftwareMatmul;
    use crate::stage::base::StageStorage;
    use crate::test_scope::test_scope;
    use crate::tile::base::TileExpand;
    use crate::tile::kind::plane::registers::{Accumulation, BlockFill, RegisterDataExpand};
    use crate::tile::kind::procedural::constant::{Constant, ConstantExpand};
    use crate::tile::kind::procedural::kind::Procedural;
    use crate::tile::kind::procedural::normalization::DivGuard;
    use crate::tile::kind::procedural::separable::Factors;
    use cubecl::ir::Scope;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K0: Dimension = Dimension(2);
    const K1: Dimension = Dimension(3);

    fn spaces() -> (Space, Space, Space) {
        (
            Space::new(&[(M, 4), (K0, 2), (K1, 3)]),
            Space::new(&[(K0, 2), (K1, 3), (N, 8)]),
            Space::new(&[(M, 4), (N, 8)]),
        )
    }

    fn problem(factors: Option<usize>, vw: usize) -> GatherProblem {
        let (lhs, rhs, acc) = spaces();
        let projection = Projection::direct(&[K0, K1, N]);
        let block = ContractShape::new(&lhs, &rhs, acc, 1, 1, vw, vw);
        GatherProblem::new(
            &lhs,
            &rhs,
            &projection,
            block,
            factors,
            factors.map(|n| vec![(true, true); n]),
            None,
            &[],
        )
    }

    #[test]
    fn problem_derives_one_consistent_gather_geometry() {
        let problem = problem(Some(2), 4);
        let block = &problem.block;

        assert_eq!(block.reduce, vec![K0, K1]);
        assert_eq!(block.reduce_extents, vec![2, 3]);
        assert_eq!(problem.offsets, vec![0, 2]);
        assert_eq!((block.kc, problem.taps), (6, 5));
        assert_eq!((block.mr, block.nr), (4, 2));
        assert_eq!(block.batch_extents(), Vec::<usize>::new());
        assert_eq!(block.matrices(), 1);
        assert_eq!(block.scalars(), 32);
    }

    #[test]
    #[should_panic(expected = "one factor per contracted dimension")]
    fn problem_rejects_a_factor_count_that_does_not_match_the_reduction() {
        problem(Some(3), 1);
    }

    /// A rank-one factorization of a two-dimension reduction is rejected.
    #[test]
    #[should_panic(expected = "one factor per contracted dimension")]
    fn problem_rejects_a_rank_one_factorization_of_a_two_dimension_reduction() {
        problem(Some(1), 1);
    }

    #[test]
    #[should_panic(expected = "normalized factor dimension cannot be partitioned")]
    fn problem_rejects_chunk_local_factor_normalization() {
        let (lhs, rhs, acc) = spaces();
        let original = Space::new(&[(M, 4), (K0, 4), (K1, 3)]);
        let projection = Projection::direct(&[K0, K1, N]);
        let block = ContractShape::new(&lhs, &rhs, acc, 1, 1, 1, 1);
        GatherProblem::new(
            &lhs,
            &rhs,
            &projection,
            block,
            Some(2),
            Some(vec![(true, true); 2]),
            Some(Normalization::new(
                TapSupport::Whole,
                DivGuard::default(),
                original,
            )),
            &[],
        );
    }

    #[test]
    #[should_panic(expected = "needs each contracted dimension to move distinct input dimensions")]
    fn problem_rejects_masked_normalization_when_contracted_dimensions_share_input_dimension() {
        let (lhs, rhs, acc) = spaces();
        let map = vec![
            PhysicalAxisMap::affine(&[(K0, 1), (K1, 1)]),
            PhysicalAxisMap::of(N),
        ];
        let projection = Projection::new(&[K0, K1, N], &map);
        let block = ContractShape::new(&lhs, &rhs, acc, 1, 1, 1, 1);
        GatherProblem::new(
            &lhs,
            &rhs,
            &projection,
            block,
            Some(2),
            Some(vec![(true, true); 2]),
            Some(Normalization::new(
                TapSupport::InBounds,
                DivGuard::default(),
                lhs.clone(),
            )),
            &[],
        );
    }

    #[test]
    fn a_masked_bound_blocks_only_the_unsafe_column_hoist() {
        let (lhs, rhs, acc) = spaces();
        let map = vec![
            PhysicalAxisMap::affine(&[(K0, 1), (N, 1)]),
            PhysicalAxisMap::of(K1),
            PhysicalAxisMap::of(N),
        ];
        let projection = Projection::new(&[K0, K1, N], &map);
        let block = ContractShape::new(&lhs, &rhs, acc, 1, 1, 1, 1);
        let problem = GatherProblem::new(
            &lhs,
            &rhs,
            &projection,
            block,
            Some(2),
            Some(vec![(false, false); 2]),
            Some(Normalization::new(
                TapSupport::InBounds,
                DivGuard::default(),
                lhs.clone(),
            )),
            &[Some(Boundary::Zero), None, None],
        );

        assert_eq!(problem.factor_reuse[0], FactorReuse::Column);
        assert_eq!(problem.factor_reuse[1], FactorReuse::Block);
    }

    #[test]
    fn recipe_dependencies_choose_the_maximal_factor_cache() {
        let (lhs, rhs, acc) = spaces();
        let projection = Projection::direct(&[K0, K1, N]);
        let block = ContractShape::new(&lhs, &rhs, acc, 1, 1, 1, 1);
        let problem = GatherProblem::new(
            &lhs,
            &rhs,
            &projection,
            block,
            Some(2),
            Some(vec![(true, false), (false, true)]),
            None,
            &[],
        );

        assert_eq!(
            problem.factor_reuse,
            vec![FactorReuse::Row, FactorReuse::Column]
        );
    }

    #[test]
    fn constant_and_fully_dependent_factors_choose_the_extreme_caches() {
        let (lhs, rhs, acc) = spaces();
        let projection = Projection::direct(&[K0, K1, N]);
        let block = ContractShape::new(&lhs, &rhs, acc, 1, 1, 1, 1);
        let problem = GatherProblem::new(
            &lhs,
            &rhs,
            &projection,
            block,
            Some(2),
            Some(vec![(false, false), (true, true)]),
            None,
            &[],
        );

        assert_eq!(
            problem.factor_reuse,
            vec![FactorReuse::Block, FactorReuse::Cell]
        );
    }

    /// An unfactorized lhs leaves the reduction's rank unconstrained.
    #[test]
    fn problem_accepts_an_unfactorized_lhs() {
        assert_eq!(problem(None, 4).factors, None);
    }

    /// A batched problem whose lhs spans one dimension with every operand, in the given order.
    fn batched(lhs: &[(Dimension, usize)], factors: Option<usize>, width: usize) -> GatherProblem {
        let lhs = Space::new(lhs);
        let rhs = Space::new(&[(M, 4), (K0, 2), (K1, 3), (N, 8)]);
        let acc = Space::new(&[(M, 4), (N, 8)]);
        let projection = Projection::direct(&[M, K0, K1, N]);
        let block = ContractShape::new(&lhs, &rhs, acc, 1, width, width, width);
        GatherProblem::new(
            &lhs,
            &rhs,
            &projection,
            block,
            factors,
            factors.map(|n| vec![(true, true); n]),
            None,
            &[],
        )
    }

    /// A column-vectorized lhs is read as the cell.
    #[test]
    fn a_column_vectorized_lhs_is_read_as_the_cell() {
        let problem = batched(&[(K0, 2), (K1, 3), (N, 8)], None, 4);

        assert_eq!(problem.lhs, LhsRole::PerCell);
        assert_eq!(problem.lhs_vector_dimension, LhsVectorDimension::Columns);
        assert_eq!(problem.rhs, RhsRole::PerCell);
    }

    /// An lhs spanning the column off its vector is read per cell.
    #[test]
    fn an_lhs_spanning_the_column_off_its_vector_is_read_per_cell() {
        let problem = batched(&[(K0, 2), (N, 8), (K1, 3)], None, 1);

        assert_eq!(problem.lhs, LhsRole::PerCell);
        assert_eq!(problem.lhs_vector_dimension, LhsVectorDimension::Contracted);
    }

    /// A separable lhs spanning the column is read per cell, vectorized along the contraction.
    #[test]
    fn a_separable_lhs_spanning_the_column_is_read_per_cell() {
        let problem = batched(&[(K0, 2), (N, 8), (K1, 3)], Some(2), 1);

        assert_eq!(problem.lhs, LhsRole::PerCell);
        assert_eq!(problem.lhs_vector_dimension, LhsVectorDimension::Contracted);
    }

    fn vector_dimension_of(
        lhs: &[(Dimension, usize)],
        rhs: &[(Dimension, usize)],
        lw: usize,
    ) -> Result<LhsVectorDimension, Decline> {
        let acc = Space::new(&[(M, 4), (N, 8)]);
        LhsVectorDimension::of(&Space::new(lhs), &Space::new(rhs), &acc, lw)
    }

    #[test]
    fn gather_lhs_vector_dimension_is_named_by_the_dimension_it_vectorizes() {
        let rhs = [(K0, 2), (N, 8)];
        assert_eq!(
            vector_dimension_of(&[(M, 4), (K0, 2)], &rhs, 2),
            Ok(LhsVectorDimension::Contracted)
        );
        assert_eq!(
            vector_dimension_of(&[(K0, 2), (M, 4)], &rhs, 2),
            Ok(LhsVectorDimension::Rows)
        );
    }

    #[test]
    fn gather_lhs_vector_dimension_refuses_what_the_leaf_cannot_serve() {
        let rhs = [(K0, 2), (N, 8)];
        // Rows are vectorized but the lhs also spans the columns.
        assert!(matches!(
            vector_dimension_of(&[(K0, 2), (N, 8), (M, 4)], &rhs, 2),
            Err(Decline::LhsVectorNotServed {
                dimension: M,
                why: LhsVectorMisfit::SpansColumns
            })
        ));
        // The vector does not divide the rows.
        assert!(matches!(
            vector_dimension_of(&[(K0, 2), (M, 4)], &rhs, 3),
            Err(Decline::LhsVectorNotServed {
                dimension: M,
                why: LhsVectorMisfit::RowsNotWholeVectors
            })
        ));
        // A batch dimension of the accumulator carries the vector.
        let acc = Space::new(&[(K1, 3), (M, 4), (N, 8)]);
        let lhs = Space::new(&[(K0, 2), (M, 4), (K1, 3)]);
        let rhs = Space::new(&[(K0, 2), (K1, 3), (N, 8)]);
        assert!(matches!(
            LhsVectorDimension::of(&lhs, &rhs, &acc, 3),
            Err(Decline::LhsVectorNotServed {
                dimension: K1,
                why: LhsVectorMisfit::DimensionNotServed
            })
        ));
    }

    /// A zero operand over `space`, computed from its coordinates.
    fn computed(scope: &Scope, space: Space) -> TileExpand {
        Procedural::__expand_zero::<f32>(scope, space).__expand_tile_method::<f32>(scope)
    }

    /// A `rows × cols` block over `[M, N]` that gathers its operands.
    fn held(scope: &Scope, rows: usize, cols: usize) -> RegisterDataExpand {
        // A line of one value, and a step contracting one.
        let scalar = 1;
        let out = Space::new(&[(M, rows), (N, cols)]);
        RegisterData::__expand_alloc::<f32>(
            scope,
            rows,
            cols,
            MatrixDimensions::trailing(&out),
            scalar,
            scalar,
            BlockFill::Gather,
            SoftwareMatmul::with_register_budget(64),
            Accumulation::Contraction(Semiring::SumProd),
        )
    }

    /// A one computed at each coordinate of `space`, stated as one factor.
    #[cube]
    fn factorized<T: Numeric>(#[comptime] space: Space) -> Tile {
        let mut factors = Sequence::<Constant<T>>::new();
        factors.push(Constant::<T> {
            value: T::from_int(1),
        });
        let recipe = Factors::<Constant<T>>::new(factors);
        Procedural::separable::<T, Factors<Constant<T>>>(space, recipe).tile::<T>()
    }

    #[test]
    #[should_panic(expected = "does not fill the held block")]
    fn opening_one_shape_then_contracting_another_panics() {
        let scope = test_scope();
        let mut held = held(&scope, 4, 6);
        let lhs = computed(&scope, Space::new(&[(M, 4), (K0, 2)]));
        let rhs = computed(&scope, Space::new(&[(K0, 2), (N, 8)]));
        let out = Space::new(&[(M, 4), (N, 8)]);

        contract_held::expand::<f32, f32, f32>(&scope, &mut held, &lhs, &rhs, &out);
    }

    #[test]
    #[should_panic(expected = "reaches a register block unscaled")]
    fn a_gathered_scaled_operand_is_refused() {
        let scope = test_scope();
        let mut held = held(&scope, 4, 8);
        let buffer = |space| Tile::__expand_shared::<f32>(&scope, space, StageStorage::STRIDED);
        let values = buffer(Space::new(&[(M, 4), (K0, 2)]));
        let scale = buffer(Space::new(&[(M, 4), (K0, 2)]));
        let lhs = values.__expand_mul_method(&scope, &scale);
        let rhs = computed(&scope, Space::new(&[(K0, 2), (N, 8)]));
        let out = Space::new(&[(M, 4), (N, 8)]);

        contract_held::expand::<f32, f32, f32>(&scope, &mut held, &lhs, &rhs, &out);
    }

    #[test]
    #[should_panic(expected = "gathers a lhs evaluated whole")]
    fn a_factorized_lhs_is_refused() {
        let scope = test_scope();
        let mut held = held(&scope, 4, 8);
        let lhs = factorized::expand::<f32>(&scope, Space::new(&[(M, 4), (K0, 2)]));
        let rhs = computed(&scope, Space::new(&[(K0, 2), (N, 8)]));
        let out = Space::new(&[(M, 4), (N, 8)]);

        contract_held::expand::<f32, f32, f32>(&scope, &mut held, &lhs, &rhs, &out);
    }
}
