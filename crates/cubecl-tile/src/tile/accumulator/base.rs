//! The plane-resident accumulator an output opens ([`Tile::accumulator`]).

use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::memory::span::plane_span;
use crate::tile::kind::plane::base::PlaneTileExpand;
use crate::tile::kind::plane::cmma::casts_in_place;
use cubecl::cmma::{MatrixIdent, MatrixLayout};
use cubecl::prelude::*;

#[cfg(test)]
use crate::algebra::monoid::Monoid;
use crate::algebra::semiring::Semiring;
use crate::dialect::DrainOp;
use crate::ops::matmul::instruction::{FragmentSource, Instruction, MmaShape};
use crate::ops::matmul::instruction::{OpenedBy, ShapedInstruction};
use crate::ops::matmul::leaf::memory::shape::ContractShape;
use crate::ops::matmul::leaf::{Side, memory};
use crate::ops::matmul::software_matmul::SoftwareMatmul;
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::matrix::MatrixDimensions;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::count::Count;
use crate::space::partition::coverage::Coverage;
use crate::space::partition::level::Level;
use crate::space::partition::levels::Levels;
use crate::space::region::Region;
use crate::space::share::SplitShare;
use crate::space::walk::base::Walk;
use crate::tile::accumulator::cell_mapper::CellMapper;
use crate::tile::accumulator::drain::{DrainPass, DrainPlan};
use crate::tile::base::Tile;
use crate::tile::destination::{
    OpenedDestination, OpenedDestinationExpand, ServedDestination, ServedDestinationExpand,
};
use crate::tile::factor::Factor;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::plane::base::{
    AccumulatorSpec, PlanePartition, PlaneTile, RegisterCellShape,
};
use crate::tile::kind::plane::matrix_grid::partition_shape;
use crate::tile::kind::plane::mma::base::MmaFragmentSpec;
use crate::tile::kind::plane::registers::{Accumulation, BlockFill, RegisterData};
use crate::tile::placement::Placement;

/// The shape a plane-resident accumulator is opened at: `tiles` per plane, each the `m × n` of
/// `shape`, contracting its `k`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GridShape {
    pub tiles: (usize, usize),
    pub shape: MmaShape,
}

impl GridShape {
    /// The grid an accumulator at `place` contracting `lhs` holds.
    pub fn new(place: &Placement, lhs: &Space) -> Self {
        let levels = place.below();
        let tiles = partition_shape(&place.space, levels);
        let leaf = place.space.leaf(levels);
        let lhs_leaf = lhs.leaf(levels);
        let dimensions = MatrixDimensions::accumulator(&leaf, &lhs_leaf);
        // Use the accumulator's own edges: a split column group is one edge.
        GridShape {
            tiles,
            shape: MmaShape::new(
                dimensions.rows(&leaf),
                dimensions.cols(&leaf),
                lhs_leaf.shape().contracted_extent(place.space.shape()),
            ),
        }
    }
}

/// How much of a plane's accumulator its scratch holds at once. Serialized names are persisted in
/// autotune keys and must not change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Scratch {
    /// No window: fragments store through their intrinsic, which cannot add; a drain that needs
    /// one opens [`OneTile`](Scratch::OneTile).
    None,
    /// One tile, bounced through shared memory with three barriers each, of the plane that holds the
    /// grid.
    OneTile,
    /// The plane's whole grid, three barriers for the whole drain.
    #[serde(rename = "WholePartition")]
    WholeGrid,
}

/// The persisted setting's spelling.
impl core::fmt::Display for Scratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Scratch::None => write!(f, "none"),
            Scratch::OneTile => write!(f, "one_tile"),
            Scratch::WholeGrid => write!(f, "whole_partition"),
        }
    }
}

impl Scratch {
    /// Slots the window holds for a grid of `tiles`.
    pub fn slots(self, tiles: usize) -> usize {
        match self {
            Scratch::None => 0,
            Scratch::OneTile => 1,
            Scratch::WholeGrid => tiles,
        }
    }

    /// This setting raised to bouncing where `bouncing` demands it.
    pub fn at_least_bouncing(self, bouncing: bool) -> Scratch {
        if bouncing && self == Scratch::None {
            Scratch::OneTile
        } else {
            self
        }
    }
}

impl Scratch {
    /// The slot tile `i` of a grid of `tiles` spills into.
    pub(crate) fn slot_of(self, i: usize, _tiles: usize) -> usize {
        match self {
            Scratch::WholeGrid => i,
            Scratch::None | Scratch::OneTile => 0,
        }
    }
}

/// The planes `levels` distribute `space` across, a plane group's every plane among them: one
/// window each, as `PLANE_POS` indexes them. Panics on a runtime-only count.
///
/// A plane level spanning the launch deals its tiles to the launch's planes, not to the cube's,
/// so the cube holds the planes its order groups in one, whatever the tiles.
pub fn plane_windows(space: &Space, levels: &[Level]) -> usize {
    let mut handed = space.clone();
    let mut planes = 1;
    for level in levels {
        planes *= level_planes(level, &handed);
        handed = level.child(&handed);
    }
    planes
}

/// The cell lane `lane` of line `line` lies at, in a shared buffer of lines `width` cells wide.
#[cube(harness)]
pub fn line_cell(line: usize, #[comptime] width: usize, #[comptime] lane: usize) -> usize {
    line * width + lane
}

/// The planes `level` multiplies the cube's by, cutting `handed`: a plane order's planes, a unit
/// cube's, or the instances it distributes times the planes each holds; one for any other level.
fn level_planes(level: &Level, handed: &Space) -> usize {
    level
        .plane_order()
        .map(|order| order.planes_per_cube())
        .or_else(|| level.unit_cube().map(|cube| cube.plane_count))
        .unwrap_or_else(|| distributing_planes(level, handed))
}

/// The instances `level` distributes `handed` across times the planes each holds; one where it
/// distributes none that hold planes.
fn distributing_planes(level: &Level, handed: &Space) -> usize {
    level
        .coverage()
        .scope()
        .and_then(ComputeScope::planes)
        .map_or(1, |per_instance| {
            distributed_instances(level, handed) * per_instance
        })
}

/// The instances `level` distributes `handed` across, along every dimension it distributes.
fn distributed_instances(level: &Level, handed: &Space) -> usize {
    level
        .dimensions()
        .filter(|&dimension| level.distributes(dimension))
        .map(|dimension| {
            level.instances_along(handed, dimension).unwrap_or_else(|| {
                panic!(
                    "Tile::with_scratch: {dimension:?} is distributed across the cube's planes \
                     at a count only the launch knows, so the plane's windows cannot be \
                     sized"
                )
            })
        })
        .product()
}

/// What an output does with the sum contracted into it: open, scratch and drain an accumulator.
#[cube]
pub fn sum_instruction(this: &Tile) -> comptime_type!(Instruction) {
    match &this.kind() {
        TileKind::PlanePartition(p) => p.fragment_instruction(),
        TileKind::PlaneTile(t) => t.instruction(),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::sum_instruction: a sum is a tile an accumulator opened")
        }
    }
}

#[cube]
pub fn rescaled_accumulator<EA: Numeric>(
    this: &Tile,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] semiring: Semiring,
    #[comptime] scratch: Scratch,
) -> Tile {
    let sum = opened_accumulator::<EA>(
        this,
        lhs,
        rhs,
        semiring,
        comptime!(OpenedBy::RescaledAccumulator),
    );
    let instruction = sum.sum_instruction();
    let bounced = comptime!(instruction.takes_scratch());
    sum.with_scratch(comptime!(if bounced { scratch } else { Scratch::None }))
}

#[cfg(test)]
#[cube]
pub fn block_reducer<EA: Numeric>(
    this: &Tile,
    input: &Tile,
    #[comptime] config: SoftwareMatmul,
    #[comptime] monoid: Monoid,
) -> Tile {
    let vector_size = this.vector_size();
    let place = comptime!(this.placement().clone());
    let spec = comptime!(AccumulatorSpec {
        form: Instruction::Registers { config },
        register_cells: Some(RegisterCellShape {
            vector_size,
            contracted_per_step: 1,
            fill: BlockFill::Matrices,
        }),
        accumulation: Accumulation::Reduction(monoid),
    });
    accumulator_in::<EA>(&place, input, spec)
}

#[cube]
pub fn with_scratch(this: Tile, #[comptime] scratch: Scratch) -> Tile {
    let define!(Served) = this.element();
    match scratch {
        Scratch::None => this,
        _ => match &this.kind() {
            TileKind::PlanePartition(p) => partition_with_scratch::<Served>(&this, p, scratch),
            TileKind::Memory(_)
            | TileKind::PlaneTile(_)
            | TileKind::TmaGmem(_)
            | TileKind::Procedural(_)
            | TileKind::Lines(_) => {
                panic!("Tile::with_scratch: a scratch backs a plane-resident accumulator")
            }
        },
    }
}

/// [`with_scratch`] of a plane's grid of fragments `p`: each fragment its slot of a shared
/// scratch, laid out per hardware plane.
#[cube]
fn partition_with_scratch<Served: Numeric>(
    this: &Tile,
    p: &PlanePartition,
    #[comptime] scratch: Scratch,
) -> Tile {
    let (m, n) = p.cmma_shape();
    let cells = comptime!(m * n);
    let tiles = comptime!(p.tiles().0 * p.tiles().1);
    let slots = scratch.slots(tiles);
    // Indexed by hardware plane position, not level position: the launch decides
    // the cube's shape.
    let planes = comptime!(plane_windows(
        &this.placement().space,
        &this.placement().levels
    ));
    let plane = plane_span(PLANE_POS, cells * slots, cells);
    let shared = Shared::<[Served]>::new_slice(cells * slots * planes);
    Tile::from_parts(
        TileKind::new_PlanePartition(p.with_scratch::<Served>(shared, plane.start, cells, scratch)),
        this.carried_scales().clone(),
        comptime!(this.placement().clone()),
        comptime!(this.element()),
    )
}

#[cube]
pub fn drained_into(this: &Tile, dest: &Tile) {
    intrinsic!(|scope| DrainOp::trace(scope, |scope| { drain_into::expand(scope, this, dest) }))
}

#[cube]
pub fn drained_mapped_into<M: CellMapper>(this: &Tile, dest: &Tile, mapper: M) {
    intrinsic!(|scope| DrainOp::trace(scope, |scope| {
        drain_mapped::expand::<M>(scope, this, dest, mapper)
    }))
}

#[cube]
pub fn consumed_by<D: ServedDestination>(this: &Tile, dest: &D, at: &Region) {
    let mut opened = dest.open(at, this);
    opened.consume(at, this);
    opened.close();
}

/// What a sum's drain does first.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum SumDrain {
    /// Multiplies the sum by the scales it carries.
    Scaled,
    /// Opens the scratch the sum bounces through to its destination.
    OpensScratch,
    /// Nothing.
    AsOpened,
}

impl SumDrain {
    /// The drain of a sum under scales where `scaled`, which `opens_scratch` where it bounces to
    /// its destination and has none.
    fn of(scaled: bool, opens_scratch: bool) -> Self {
        if scaled {
            Self::Scaled
        } else {
            Self::unscaled_opening_scratch(opens_scratch)
        }
    }

    /// The drain of a sum under no scales, which `opens_scratch` where it bounces to its
    /// destination and has none.
    fn unscaled_opening_scratch(opens_scratch: bool) -> Self {
        if opens_scratch {
            Self::OpensScratch
        } else {
            Self::AsOpened
        }
    }
}

/// Each tile of `sum` a plane or a unit holds, below `levels[depth..]`, multiplied by the scales it
/// carries where it is held.
#[cube]
fn scale_held_below(sum: &Tile, #[comptime] levels: Vec<Level>, #[comptime] depth: usize) {
    // Past the last level dealt to units or planes, the rest is walked by whoever holds the tile.
    let held = comptime!(
        levels[depth..]
            .iter()
            .all(|level| level.coverage() == Coverage::Walk)
    );
    if held {
        sum.clone().scale_held();
    } else {
        scale_held_through_level(sum, levels, depth);
    }
}

/// [`scale_held_below`] each region of `sum` that `levels[depth]` cuts, unrolled where the level
/// is walked.
#[cube]
fn scale_held_through_level(sum: &Tile, #[comptime] levels: Vec<Level>, #[comptime] depth: usize) {
    let level = comptime!(levels[depth].clone());
    let walk = sum.over(&level);
    let walk = if comptime!(level.coverage() == Coverage::Walk) {
        walk.unrolled()
    } else {
        walk
    };
    for region in walk {
        scale_held_below(&sum.at(&region), levels.clone(), depth + 1);
    }
}

#[cube]
pub fn cast<E: Numeric>(this: &Tile) -> Tile {
    let define!(Served) = this.element();
    let kind = match &this.kind() {
        TileKind::PlanePartition(partition) => {
            TileKind::new_PlanePartition(partition.cast::<Served, E>())
        }
        TileKind::PlaneTile(tile) => TileKind::new_PlaneTile(tile.cast::<Served, E>()),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::cast: only a plane-resident accumulator is cast in its registers")
        }
    };
    Tile::from_parts(
        kind,
        this.carried_scales().clone(),
        comptime!(this.placement().clone()),
        elem_type_of::<E>(),
    )
}

/// Who holds each of the output's tiles at `place`: the narrowest scope a level below it deals them
/// to, or the one holding `place` where none does. A plane group holding them issues the plane
/// group MMA, which takes all four of its planes.
fn holder(place: &Placement) -> ComputeScope {
    place
        .below()
        .iter()
        .filter_map(|level| level.coverage().scope())
        .min()
        .unwrap_or_else(|| place.holder())
}

#[cube]
pub fn accumulator<EA: Numeric>(
    this: &Tile,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] semiring: Semiring,
) -> Tile {
    opened_accumulator::<EA>(this, lhs, rhs, semiring, comptime!(OpenedBy::Accumulator))
}

#[cube]
pub fn stage_accumulator<EA: Numeric>(
    walk: &Walk,
    #[comptime] dimensions: Vec<Dimension>,
    lhs: &Tile,
) -> Tile {
    placed_accumulator::<EA>(
        comptime!(walk.level().child(&walk.space()).subspace(&dimensions)),
        comptime!(walk.depth()),
        comptime!(walk.parent().path().root_levels()),
        lhs,
    )
}

#[cube]
pub fn held_factor_accumulator<EA: Numeric, E: Numeric>(
    walk: &Walk,
    #[comptime] dimensions: Vec<Dimension>,
    lhs: &Tile,
) -> Tile {
    let element = elem_type_of::<E>();
    kept_accumulator::<EA>(
        comptime!(Placement::new(
            walk.level().child(&walk.space()).subspace(&dimensions),
            walk.depth(),
            walk.parent().path().root_levels(),
        )),
        lhs,
        comptime!(FragmentSource::Values(element)),
        comptime!(OpenedBy::HeldFactorAccumulator),
    )
}

#[cube]
pub fn placed_accumulator<EA: Numeric>(
    #[comptime] space: Space,
    #[comptime] depth: usize,
    #[comptime] levels: Vec<Level>,
    lhs: &Tile,
) -> Tile {
    let source = lhs.fragment_source();
    kept_accumulator::<EA>(
        comptime!(Placement::new(space, depth, levels)),
        lhs,
        source,
        comptime!(OpenedBy::StageAccumulator),
    )
}

/// The sum [`Tile::placed_accumulator`] opens at `place`, of factors whose fragments load from
/// `source`.
#[cube]
fn kept_accumulator<EA: Numeric>(
    #[comptime] place: Placement,
    lhs: &Tile,
    #[comptime] source: FragmentSource,
    #[comptime] opened_by: OpenedBy,
) -> Tile {
    let call = plane_call_on::<EA>(&place, &lhs.placement().space, source, source, opened_by);
    let place = comptime!(walk_contraction(
        &place,
        &lhs.placement().space,
        call.depth()
    ));
    let place = comptime!(cut_into_cells(&place, &lhs.placement().space, call.cell()));
    let grid = comptime!(GridShape::new(&place, &lhs.placement().space));
    let accumulation = comptime!(Accumulation::Contraction(Semiring::SumProd));
    let mut acc = PlanePartition::mirror::<EA>(
        &place,
        comptime!(MatrixDimensions::accumulator(
            &place.space,
            &lhs.placement().space
        )),
        grid,
        comptime!(AccumulatorSpec {
            form: call.instruction,
            register_cells: None,
            accumulation,
        }),
    );
    acc.init_identity::<EA>(accumulation.monoid());
    acc
}

/// Panics where a plane group level splits a dimension the output at `place` lacks: each group
/// would hold a partial of the same cells, and nothing merges plane groups' partials yet.
fn assert_groups_own_their_box(place: &Placement) {
    for level in &place.levels {
        let Coverage::Distribute(ComputeScope::PlaneGroup { .. }) = level.coverage() else {
            continue;
        };
        for dimension in level.dimensions() {
            let split = !matches!(level.count(dimension), Some(Count::Stated(1)));
            assert!(
                !(level.distributes(dimension) && split && !place.space.contains(dimension)),
                "Tile::accumulator: plane groups split {dimension:?}, which the output lacks, so each \
                 would hold a partial of the same cells, and nothing merges plane groups' \
                 partials yet; deal each group a box of its own"
            );
        }
    }
}

/// A register block `out`'s plane sums `lhs · rhs` into, run under `config`.
#[cube]
pub fn register_accumulator<EA: Numeric>(
    out: &Tile,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) -> Tile {
    let lw = lhs.vector_size();
    // The block's lines are the rhs's loads, or, where the rhs runs along the contraction, one
    // column's run of a load summed into a cell.
    let rhs_load = rhs.vector_tile();
    let rw = comptime!(rhs_load.as_stated().run_length());
    let aw = out.vector_size();
    let contracted_per_step = comptime!(memory::contracted_per_step(
        &lhs.placement().space,
        &rhs.placement().space,
        &out.placement().space,
        lw,
        rw,
        aw
    ));
    // A block outliving the leaf cannot spread lines, so its lines and the sink's agree or its
    // partials sum.
    comptime!(assert!(
        contracted_per_step > 1 || rw == aw,
        "Tile::accumulator: the block's lines are the rhs's ({rw} wide) and drain into \
         {aw}-wide cells; a stage served wider than its sink is the memory-backed leaf's \
         (Tile::accumulating)"
    ));
    let gathers = memory::gather::needs_gather(lhs, rhs);
    let fill = comptime!(BlockFill::from_gathers(gathers));
    // The gathered walk always keeps a run's products a lane each.
    let width = comptime!(block_line_width(
        config.partials || gathers,
        contracted_per_step,
        rw
    ));
    let place = comptime!(out.placement().clone());
    let spec = comptime!(AccumulatorSpec {
        form: Instruction::Registers { config },
        register_cells: Some(RegisterCellShape {
            vector_size: width,
            contracted_per_step,
            fill,
        }),
        accumulation: Accumulation::Contraction(semiring),
    });
    accumulator_in::<EA>(&place, lhs, spec)
}

/// The width of a block's lines over an rhs `rw` wide: the walk's, or one value where a run of
/// `contracted_per_step` values is summed into its cell, its partials not kept.
fn block_line_width(keeps_partials: bool, contracted_per_step: usize, rw: usize) -> usize {
    if contracted_per_step > 1 && !keeps_partials {
        1
    } else {
        ContractShape::line_width_of(contracted_per_step, rw)
    }
}

/// `place`, the output's, as an accumulator of `rows · cols` lays it: its rows along the free
/// dimensions of the factor handed over first. The output's own order where its innermost
/// dimensions are `cols`'s; else its two trailing groups exchanged, every dimension above them
/// where it was, so the first factor fills the instruction's `A` whichever of the product's
/// operands it is.
fn rows_along(place: &Placement, rows: &Space, cols: &Space) -> Placement {
    let space = &place.space;
    if Side::of(rows, space) == Side::Lhs {
        return place.clone();
    }
    let dimensions = MatrixDimensions::accumulator(space, cols);
    let order: Vec<Dimension> = (0..dimensions.row_split)
        .chain(dimensions.col_split..space.rank())
        .chain(dimensions.row_split..dimensions.col_split)
        .map(|p| space.dimension_at(p))
        .collect();
    Placement::new(space.subspace(&order), place.depth, place.levels.clone())
}

/// `place`, the output's, with a level below its leaf walking the contraction in steps `depth`
/// deep, where one call of its instruction takes less of it than the leaf holds: the tile's own
/// walk, which the kernel never states. The leaf contracts one dimension there.
fn walk_contraction(place: &Placement, lhs: &Space, depth: usize) -> Placement {
    let lhs_leaf = lhs.leaf(place.below());
    if lhs_leaf.shape().contracted_extent(place.space.shape()) == depth {
        return place.clone();
    }
    // A dimension the leaf holds one of, as a batch the operand carries and the output does not, is
    // contracted in one step: only the dimension the walk steps through is named.
    let contracted: Vec<Dimension> = lhs_leaf
        .shape()
        .difference(place.space.shape())
        .filter(|&dimension| lhs_leaf.extent(dimension) > 1)
        .collect();
    let [dimension] = contracted.as_slice() else {
        panic!(
            "Tile::accumulator: the leaf {lhs_leaf:?} is walked in steps {depth} deep only where \
             it contracts one dimension; state the steps as a level below it"
        )
    };
    let mut levels = place.levels.clone();
    levels.push(
        Levels::leaf(&[(*dimension, depth)])
            .walk_every(&[*dimension])
            .level(),
    );
    Placement::new(place.space.clone(), place.depth, levels)
}

/// `place`, the output's, with a level below its leaf cutting it into `cell`s, where one call of
/// its instruction fills less than the leaf: the tile's own cut, which the kernel never states.
/// The leaf's rows and columns are each one dimension there.
fn cut_into_cells(place: &Placement, lhs: &Space, cell: [usize; 2]) -> Placement {
    let leaf = place.space.leaf(place.below());
    let dimensions = MatrixDimensions::accumulator(&leaf, &lhs.leaf(place.below()));
    if [dimensions.rows(&leaf), dimensions.cols(&leaf)] == cell {
        return place.clone();
    }
    assert!(
        dimensions.col_split == dimensions.row_split + 1 && dimensions.col_split + 1 == leaf.rank(),
        "Tile::accumulator: the leaf {leaf:?} is cut into {cell:?} cells only where its rows and \
         its columns are each one dimension; state the cells as a level below it"
    );
    let rows = leaf.dimension_at(dimensions.row_split);
    let cols = leaf.dimension_at(dimensions.col_split);
    let mut levels = place.levels.clone();
    levels.push(
        Levels::leaf(&[(rows, cell[0]), (cols, cell[1])])
            .walk_every(&[rows, cols])
            .level(),
    );
    Placement::new(place.space.clone(), place.depth, levels)
}

/// The plane-resident grid an accumulator gathers in, held as `spec` says, at its identity.
#[cube]
fn accumulator_in<EA: Numeric>(
    #[comptime] out: &Placement,
    lhs: &Tile,
    #[comptime] spec: AccumulatorSpec,
) -> Tile {
    let accumulation = spec.accumulation;
    comptime!(assert!(
        matches!(spec.form, Instruction::Registers { .. })
            || accumulation == Accumulation::Contraction(Semiring::SumProd),
        "Tile::accumulator: a hardware instruction accumulates under the sum of products alone, \
         not {accumulation:?}; contract in a register block to sum under another"
    ));
    let mut acc = PlanePartition::mirror::<EA>(
        out,
        comptime!(MatrixDimensions::accumulator(
            &out.space,
            &lhs.placement().space
        )),
        comptime!(GridShape::new(out, &lhs.placement().space)),
        spec,
    );
    acc.init_identity::<EA>(accumulation.monoid());
    acc
}

#[cube]
pub fn held_for<E: Numeric>(this: &Tile, sum: &Tile) -> Tile {
    let (_, m, n) = sum.fragment_grid();
    let instruction = sum.sum_instruction();
    let place = comptime!(Placement::new(
        this.placement().space.clone(),
        sum.placement().depth,
        sum.placement().levels.clone()
    ));
    let (tiles, leaf) = comptime!((
        partition_shape(&place.space, place.below()),
        place.space.leaf(place.below())
    ));
    let edges = comptime!(MatrixDimensions::edges(&leaf));
    let (rows, k) = comptime!((edges.rows(&leaf), edges.cols(&leaf)));
    let (io, operands) = comptime!(match instruction {
        Instruction::Mma { io, operands }
            if rows == m
                && leaf
                    .shape()
                    .contracted_extent(sum.placement().space.shape())
                    == k =>
        {
            (io, operands)
        }
        _ => panic!(
            "Tile::held_for: a factor held in registers is the rows of a manual-mma sum by its \
             contraction, fragments of {m} by the instruction's depth; this one's leaf is {leaf:?}"
        ),
    });
    let spec = comptime!(MmaFragmentSpec {
        shape: MmaShape::new(m, n, k),
        layout: MatrixLayout::RowMajor,
        io,
        operands,
    });
    Tile::from_parts(
        TileKind::new_PlanePartition(PlanePartition::mma_operands::<E>(
            comptime!(MatrixIdent::A),
            spec,
            tiles,
            comptime!((m, k)),
        )),
        Factor::none(),
        place,
        elem_type_of::<E>(),
    )
}

/// [`drained_into`](Tile::drained_into)'s drain, as tracing writes it inside the op.
#[cube]
fn drain_into(this: &Tile, dest: &Tile) {
    let define!(Served) = this.element();
    let define!(Out) = dest.element();
    // A sum written out is a sum with its scales applied: multiplied by them once, as it
    // drains. A grid of cmma fragments is scaled, and reaches a destination it cannot store
    // to directly, through a scratch: where none was opened, the drain opens the smallest.
    let levels = this.factor_levels();
    let total = this.is_memory();
    comptime!(assert!(
        !(total && levels > 0),
        "Tile::drained_into: a memory tile is a merged total, which carries no scales"
    ));
    let unopened = scratch_unopened(this);
    let bounces = bounces_into::<Served, Out>(this, dest);
    let drain = comptime!(SumDrain::of(levels > 0, unopened && bounces));
    match drain {
        SumDrain::Scaled => drain_into(&this.with_scales_applied(), dest),
        SumDrain::OpensScratch => drain_into(&this.clone().with_scratch(Scratch::OneTile), dest),
        SumDrain::AsOpened => drain_as_opened::<Served, Out>(this, dest),
    }
}

/// [`drained_mapped_into`](Tile::drained_mapped_into)'s drain, as tracing writes it inside the
/// op.
#[cube]
fn drain_mapped<M: CellMapper>(this: &Tile, dest: &Tile, mapper: M) {
    let place = comptime!(this.placement().clone());
    // Each holder drains its one block, whose coordinates the mapper takes as `dest`'s.
    comptime!(assert!(
        place.space.leaf(place.below()) == place.space,
        "Tile::drained_mapped_into: the leaf below the sum should span {:?} exactly; drain a sum \
         cut into blocks region by region, each block into its own window",
        place.space
    ));
    let define!(Served) = this.element();
    let define!(Out) = dest.element();
    let sum = this.with_scales_applied();
    let held = comptime!(dest.placement().space.in_order_of(&place.space));
    let levels = comptime!(place.below().to_vec());
    let mut window = dest.clone();
    match &sum.kind() {
        TileKind::PlanePartition(p) => {
            store_mapped::<Served, Out, M>(&p.fragment(), &mut window, mapper, &held, levels)
        }
        TileKind::PlaneTile(t) => {
            store_mapped::<Served, Out, M>(t, &mut window, mapper, &held, levels)
        }
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::drained_mapped_into: only a register sum drains through a mapper")
        }
    }
}

/// The register block `sum`, contracted over the `levels` below it, stored into the memory window
/// `dest` through `mapper`.
#[cube]
fn store_mapped<A: Numeric, O: Numeric, M: CellMapper>(
    sum: &PlaneTile,
    dest: &mut Tile,
    mapper: M,
    #[comptime] space: &Space,
    #[comptime] levels: Vec<Level>,
) {
    match (sum, dest.kind_mut()) {
        (PlaneTile::Registers(block), TileKind::Memory(d)) => {
            store_mapped_block::<A, O, M>(block, d, mapper, space, levels)
        }
        (PlaneTile::Registers(_), _) => {
            panic!("Tile::drained_mapped_into: a sum drains through a mapper into a memory window")
        }
        _ => panic!("Tile::drained_mapped_into: only a register sum drains through a mapper"),
    }
}

/// [`store_mapped`] of a register `block` into the window `dest`.
#[cube]
fn store_mapped_block<A: Numeric, O: Numeric, M: CellMapper>(
    block: &RegisterData,
    dest: &mut Memory,
    mapper: M,
    #[comptime] space: &Space,
    #[comptime] levels: Vec<Level>,
) {
    let (split, own) = (dest.split_share(), dest.unit_share());
    // A plane or cube dealt part of the contraction would store the mapper's value of its partial.
    comptime!({
        let split = levels.iter().fold(split, |split, level| {
            SplitShare::new(level, space, space).under(split)
        });
        assert!(
            split == SplitShare::Whole,
            "Tile::drained_mapped_into: each holder should have its cells' whole sums, not \
             {split:?}; combine the planes' or cubes' partials before mapping them"
        );
    });
    // Units dealt a contracted dimension hold partials, which the window has to say for the block
    // to combine them.
    let share = comptime!(
        levels
            .iter()
            .fold(own, |share, level| share.dealt(level, space))
    );
    dest.set_unit_share(share);
    block.store_mapped_window::<A, O, M>(dest, space, mapper)
}

/// Whether this accumulator's fragments cast to `Out` are fragments the device holds
/// ([`casts_in_place`]): what decides whether a cmma grid draining into an `Out` destination
/// stores whole or bounces.
#[cube]
fn casts_in_place_to<A: Numeric, Out: Numeric>(this: &Tile) -> comptime_type!(bool) {
    // Only a cmma fragment has a cast the device may lack. Reading the grid of anything else
    // would ask the extent of a dimension that may be dynamic.
    match &this.kind() {
        // The fragment's own edges: the placement's space spans every plane's grid.
        TileKind::PlanePartition(p) => partition_casts_in_place::<A, Out>(p),
        TileKind::PlaneTile(t) => match t {
            PlaneTile::Cmma(_) => fragment_casts_in_place::<A, Out>(this),
            PlaneTile::Mma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => {
                comptime!(true)
            }
        },
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(true),
    }
}

/// [`casts_in_place_to`] of a plane's grid of fragments, cast in place unless they are cmma
/// fragments the device lacks the cast of.
#[cube]
fn partition_casts_in_place<A: Numeric, Out: Numeric>(p: &PlanePartition) -> comptime_type!(bool) {
    let cmma = p.takes_scratch();
    if comptime!(cmma) {
        casts_in_place::<A, Out>(comptime!(p.edges().0), comptime!(p.edges().1))
    } else {
        comptime!(true)
    }
}

/// [`casts_in_place_to`] of one cmma fragment, at its grid's edges.
#[cube]
fn fragment_casts_in_place<A: Numeric, Out: Numeric>(this: &Tile) -> comptime_type!(bool) {
    let (_, m, n) = this.fragment_grid();
    casts_in_place::<A, Out>(m, n)
}

/// Waits for the units that share the scratch this accumulator bounces through: its holder's.
/// A plane's windows are its own ([`plane_windows`]), so its plane alone meets them; a plane
/// group's fragments span its planes, so the cube does.
#[cube]
fn sync_scratch(this: &Tile) {
    match comptime!(this.placement().holder()) {
        ComputeScope::Unit | ComputeScope::Plane => sync_plane(),
        ComputeScope::PlaneGroup { .. } | ComputeScope::Cube => sync_cube(),
    }
}

/// Whether this is a grid of cmma fragments opened with no scratch.
#[cube]
fn scratch_unopened(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::PlanePartition(p) => partition_scratch_unopened(p),
        TileKind::Memory(_)
        | TileKind::PlaneTile(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// [`scratch_unopened`] of a plane's grid of fragments.
#[cube]
fn partition_scratch_unopened(p: &PlanePartition) -> comptime_type!(bool) {
    let cmma = p.takes_scratch();
    comptime!(cmma && p.held() == Scratch::None)
}

#[cube]
pub fn with_scales_applied(this: &Tile) -> Tile {
    let levels = this.factor_levels();
    let unopened = scratch_unopened(this);
    let scaled = comptime!(levels > 0);
    let scratch = comptime!(Scratch::None.at_least_bouncing(unopened && scaled));
    let sum = this.clone().with_scratch(scratch);
    if scaled {
        scale_held_below(&sum, comptime!(this.placement().below().to_vec()), 0usize);
    }
    sum.unscaled()
}

#[cube]
pub fn drained_chunk_into<A: Numeric, Out: Numeric>(
    this: &Tile,
    dest: &Tile,
    turn: usize,
    #[comptime] chunks: usize,
) {
    let levels = this.factor_levels();
    let unopened = scratch_unopened(this);
    let bounces = bounces_into::<A, Out>(this, dest);
    match comptime!(SumDrain::of(levels > 0, unopened && bounces)) {
        SumDrain::Scaled => this
            .with_scales_applied()
            .drained_chunk_into::<A, Out>(dest, turn, chunks),
        SumDrain::OpensScratch => this
            .clone()
            .with_scratch(Scratch::OneTile)
            .drained_chunk_into::<A, Out>(dest, turn, chunks),
        SumDrain::AsOpened => drain_chunk_as_opened::<A, Out>(this, dest, turn, chunks),
    }
}

/// Whether this sum's fragments must bounce to reach `dest`, cast from `A` to `Out`: what
/// decides whether a drain opens a scratch and how it passes over the grid. A fragment whose
/// units write lines of `dest` out of their registers does not.
#[cube]
fn bounces_into<A: Numeric, Out: Numeric>(this: &Tile, dest: &Tile) -> comptime_type!(bool) {
    let in_place = casts_in_place_to::<A, Out>(this);
    let from_registers = drains_from_registers_into::<A>(this, dest);
    dest.fragments_bounce(in_place, from_registers)
}

/// Whether this plane-resident sum, held at `A`, reaches `dest` out of its units' registers,
/// a line of `dest`'s store at a time, where it would otherwise bounce
/// ([`PlaneTile::cell_lines_of_width`]); a memory tile does not.
#[cube]
fn drains_from_registers_into<A: Numeric>(this: &Tile, dest: &Tile) -> comptime_type!(bool) {
    let width = dest.store_vector_size();
    match &this.kind() {
        TileKind::PlanePartition(p) => writes_cell_lines::<A>(&p.at(0usize, 0usize), width),
        TileKind::PlaneTile(t) => writes_cell_lines::<A>(t, width),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// Whether the units holding `t` at `A` write lines of `width` cells out of their registers.
#[cube]
fn writes_cell_lines<A: Numeric>(t: &PlaneTile, #[comptime] width: usize) -> comptime_type!(bool) {
    let lines = t.cell_lines_of_width::<A>(width);
    comptime!(lines.is_some())
}

/// Whether this plane-resident sum is backed by a scratch ([`Instruction::takes_scratch`]); a
/// memory tile is not.
#[cube]
fn takes_scratch(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::PlanePartition(p) => p.takes_scratch(),
        TileKind::PlaneTile(t) => t.takes_scratch(),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// [`drained_chunk_into`](Tile::drained_chunk_into) through the scratch this grid was opened
/// with, where `dest` is one its fragments must bounce to reach.
#[cube]
fn drain_chunk_as_opened<A: Numeric, Out: Numeric>(
    this: &Tile,
    dest: &Tile,
    turn: usize,
    #[comptime] chunks: usize,
) {
    let bounces = bounces_into::<A, Out>(this, dest);
    let scratch_backed = takes_scratch(this);
    let one_tile = comptime!(DrainPass::for_one_tile_where_bounces(
        scratch_backed && bounces
    ));
    match &this.kind() {
        TileKind::PlanePartition(p) => drain_planned::<A, Out>(
            this,
            dest,
            comptime!(DrainPlan::new(p.held(), bounces)),
            turn,
            chunks,
        ),
        // One tile: it is the one chunk of its grid. A fragment bouncing into its destination
        // meets its holder at its barriers whatever the turn, so it bounces through the
        // predicated pass; anything else stores with no barrier at all.
        TileKind::PlaneTile(_) => drain_leaf::<A, Out>(this, dest, one_tile, turn == 0),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!(
                "Tile::drained_chunk_into: a plane-resident accumulator should drain; nothing else does"
            )
        }
    }
}

/// [`drained_into`](Tile::drained_into) through the scratch this grid was opened with,
/// where `dest` is one its fragments must bounce to reach.
#[cube]
fn drain_as_opened<A: Numeric, Out: Numeric>(this: &Tile, dest: &Tile) {
    let bounces = bounces_into::<A, Out>(this, dest);
    match &this.kind() {
        TileKind::PlanePartition(p) => drain_planned::<A, Out>(
            this,
            dest,
            comptime!(DrainPlan::new(p.held(), bounces)),
            WHOLE_DRAIN_TURN,
            WHOLE_DRAIN_CHUNKS,
        ),
        // No grid: the accumulator is one tile and the drain is one store.
        TileKind::PlaneTile(_) => {
            drain_leaf::<A, Out>(this, dest, comptime!(DrainPass::Copy), true)
        }
        // A finished total merged in memory: the holder's units copy its lines, whoever
        // filled the buffer the destination windows.
        TileKind::Memory(_) => dest.clone().copy_cast_from(this),
        TileKind::TmaGmem(_) | TileKind::Procedural(_) | TileKind::Lines(_) => panic!(
            "Tile::drained_into: an accumulator or a total merged in memory should drain; \
             nothing else does"
        ),
    }
}

/// The sum the planes holding this output open over `lhs · rhs` under `semiring`, at `EA`,
/// opened at zero in the instruction the tile layer picks for a sum opened by `opened_by`.
#[cube]
fn opened_accumulator<EA: Numeric>(
    this: &Tile,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] semiring: Semiring,
    #[comptime] opened_by: OpenedBy,
) -> Tile {
    let place = comptime!(rows_along(
        &this.placement(),
        &lhs.placement().space,
        &rhs.placement().space
    ));
    let call = plane_call::<EA>(&place, lhs, rhs, opened_by);
    let place = comptime!(walk_contraction(
        &place,
        &lhs.placement().space,
        call.depth()
    ));
    let place = comptime!(cut_into_cells(&place, &lhs.placement().space, call.cell()));
    let instruction = comptime!(call.instruction);
    if comptime!(instruction == Instruction::Wgmma) {
        comptime!(assert_groups_own_their_box(&this.placement()));
    }
    let spec = comptime!(AccumulatorSpec {
        form: instruction,
        register_cells: None,
        accumulation: Accumulation::Contraction(semiring),
    });
    // The sum decides what it takes of its operands' scales.
    accumulator_in::<EA>(&place, lhs, spec).with_operand_scales(lhs, rhs)
}

/// The instruction a plane-held sum at `out` of `lhs · rhs`, summed in `EA`, contracts
/// through on the device the kernel compiles for, at the shape of one of its calls, read off the
/// device and its target as the kernel expands ([`Instruction::for_accumulator`],
/// [`Instruction::for_stage_accumulator`], [`Instruction::for_rescaled_accumulator`]).
#[cube]
fn plane_call<EA: Numeric>(
    #[comptime] out: &Placement,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] opened_by: OpenedBy,
) -> comptime_type!(ShapedInstruction) {
    let lhs_source = lhs.fragment_source();
    let rhs_source = rhs.fragment_source();
    plane_call_on::<EA>(
        out,
        &lhs.placement().space,
        lhs_source,
        rhs_source,
        opened_by,
    )
}

/// [`plane_call`] of factors stated: the first's space, and the source each one's fragments load
/// from.
#[cube]
fn plane_call_on<EA: Numeric>(
    #[comptime] out: &Placement,
    #[comptime] lhs: &Space,
    #[comptime] lhs_source: FragmentSource,
    #[comptime] rhs_source: FragmentSource,
    #[comptime] opened_by: OpenedBy,
) -> comptime_type!(ShapedInstruction) {
    let device = comptime::device_properties().comptime();
    let target = comptime::target_properties().comptime();
    let sum = elem_type_of::<EA>();
    comptime!({
        let grid = GridShape::new(out, lhs);
        let shape = [grid.shape.m, grid.shape.n, grid.shape.k];
        Instruction::for_plane(
            &device,
            &target,
            holder(out),
            lhs_source,
            rhs_source,
            sum,
            shape,
            opened_by,
        )
        .unwrap_or_else(|| {
            panic!(
                "Tile::accumulator: the device offers no matrix instruction for a {shape:?} \
                 product of {lhs_source:?} · {rhs_source:?} summed in {sum:?}, or its planes \
                 have no single width; a plane routine refuses such a device on the host"
            )
        })
    })
}

/// A whole drain is the one turn of its one chunk.
const WHOLE_DRAIN_TURN: usize = 0;
const WHOLE_DRAIN_CHUNKS: usize = 1;

/// A descent starts at the first level below the sum, at the first place of its grid.
const ROOT_LEVEL: usize = 0;
const ROOT_PLACE: usize = 0;

/// A drain's descent over the levels below its sum: the `levels` it walks, the `pass` it applies
/// at every leaf, and the chunks its fragments are dealt into, a whole drain one.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct DrainDescent {
    /// The levels below the sum, outermost first, each read at its depth.
    pub levels: Vec<Level>,
    pub pass: DrainPass,
    pub chunk_count: usize,
}

/// The drain of `acc` into `dest` as `plan` passes over its grid, landing the fragments of chunk
/// `turn` of `chunks`.
#[cube]
fn drain_planned<A: Numeric, O: Numeric>(
    acc: &Tile,
    dest: &Tile,
    #[comptime] plan: DrainPlan,
    turn: usize,
    #[comptime] chunks: usize,
) {
    match plan {
        DrainPlan::Straight => {
            drain_from_root::<A, O>(acc, dest, comptime!(DrainPass::Copy), turn, chunks)
        }
        // One slot shared: each spill and add pair off at its leaf.
        DrainPlan::BounceEach => {
            drain_from_root::<A, O>(acc, dest, comptime!(DrainPass::Bounce), turn, chunks)
        }
        // Own slots: every spill precedes any add, so the descent runs twice.
        DrainPlan::BounceTogether => drain_spills_then_adds::<A, O>(acc, dest, turn, chunks),
    }
}

/// Every spill of the grid, then every add, each pass met at the scratch's barriers.
#[cube]
fn drain_spills_then_adds<A: Numeric, O: Numeric>(
    acc: &Tile,
    dest: &Tile,
    turn: usize,
    #[comptime] chunks: usize,
) {
    sync_scratch(acc);
    drain_from_root::<A, O>(acc, dest, comptime!(DrainPass::Spill), turn, chunks);
    sync_scratch(acc);
    drain_from_root::<A, O>(acc, dest, comptime!(DrainPass::Add), turn, chunks);
    sync_scratch(acc);
}

/// [`drain_below`] from the first level below `acc`.
#[cube]
fn drain_from_root<A: Numeric, O: Numeric>(
    acc: &Tile,
    dest: &Tile,
    #[comptime] pass: DrainPass,
    turn: usize,
    #[comptime] chunks: usize,
) {
    let descent = comptime!(DrainDescent {
        levels: acc.placement().below().to_vec(),
        pass,
        chunk_count: chunks,
    });
    drain_below::<A, O>(acc, dest, &descent, ROOT_LEVEL, ROOT_PLACE, turn);
}

/// `descent` over its levels from `i` on, applying its pass at every leaf: the fragment grid's
/// coordinates are summed along the way into `place`, and a fragment lands where `place` modulo
/// the chunks is `turn`, every fragment of a whole drain, its one chunk.
#[cube]
fn drain_below<A: Numeric, O: Numeric>(
    acc: &Tile,
    dest: &Tile,
    #[comptime] descent: &DrainDescent,
    #[comptime] i: usize,
    place: usize,
    turn: usize,
) {
    if i == descent.levels.len() {
        drain_landing_leaf::<A, O>(acc, dest, descent.pass, place, turn, descent.chunk_count);
    } else {
        drain_through_level::<A, O>(acc, dest, descent, i, place, turn);
    }
}

/// [`drain_below`] each region level `i` of `descent` cuts. A walked level's coordinates must be
/// constants: its regions select fragments.
#[cube]
fn drain_through_level<A: Numeric, O: Numeric>(
    acc: &Tile,
    dest: &Tile,
    #[comptime] descent: &DrainDescent,
    #[comptime] i: usize,
    place: usize,
    turn: usize,
) {
    if comptime!(descent.levels[i].coverage() == Coverage::Walk) {
        drain_walked::<A, O>(acc, dest, descent, i, place, turn);
    } else {
        drain_dealt::<A, O>(acc, dest, descent, i, place, turn);
    }
}

/// [`drain_below`] each region of the walked level `i` of `descent`, unrolled. Only the fragment
/// grid, a walked level, places a fragment: every plane holding the same tile reaches its
/// fragments at the same places, the planes' own level adding nothing.
#[cube]
fn drain_walked<A: Numeric, O: Numeric>(
    acc: &Tile,
    dest: &Tile,
    #[comptime] descent: &DrainDescent,
    #[comptime] i: usize,
    place: usize,
    turn: usize,
) {
    let level = comptime!(descent.levels[i].clone());
    let dimensions = comptime!(dest.placement().space.dimensions().collect::<Vec<_>>());
    for region in dest.over(&level).unrolled() {
        let here = fragment_place(place, &region, dimensions.clone(), descent.chunk_count);
        drain_below::<A, O>(
            &acc.at(&region),
            &dest.at(&region),
            descent,
            i + 1,
            here,
            turn,
        );
    }
}

/// [`drain_below`] each region of the level `i` of `descent` deals out.
#[cube]
fn drain_dealt<A: Numeric, O: Numeric>(
    acc: &Tile,
    dest: &Tile,
    #[comptime] descent: &DrainDescent,
    #[comptime] i: usize,
    place: usize,
    turn: usize,
) {
    let level = comptime!(descent.levels[i].clone());
    for region in dest.over(&level) {
        drain_below::<A, O>(
            &acc.at(&region),
            &dest.at(&region),
            descent,
            i + 1,
            place,
            turn,
        );
    }
}

/// `place` moved by `region`'s coordinates along `dimensions` where a drain is dealt into
/// several chunks; a whole drain, its one chunk, places nothing.
#[cube]
fn fragment_place(
    place: usize,
    region: &Region,
    #[comptime] dimensions: Vec<Dimension>,
    #[comptime] chunks: usize,
) -> usize {
    if chunks > 1 {
        place_moved_by(place, region, dimensions)
    } else {
        place
    }
}

/// `place` moved by `region`'s coordinates along `dimensions`.
#[cube]
#[allow(clippy::needless_range_loop)] // `#[unroll]` requires a range loop.
fn place_moved_by(place: usize, region: &Region, #[comptime] dimensions: Vec<Dimension>) -> usize {
    let mut here = place;
    #[unroll]
    for a in 0..dimensions.len() {
        here += region.coord(comptime!(dimensions[a]));
    }
    here
}

/// [`drain_leaf`] for the fragment at `place`, landing where it falls in chunk `turn` of
/// `chunks`, always in a whole drain's one chunk.
#[cube]
fn drain_landing_leaf<A: Numeric, O: Numeric>(
    acc: &Tile,
    dest: &Tile,
    #[comptime] pass: DrainPass,
    place: usize,
    turn: usize,
    #[comptime] chunks: usize,
) {
    if comptime!(chunks == WHOLE_DRAIN_CHUNKS) {
        drain_leaf::<A, O>(acc, dest, pass, true);
    } else {
        drain_leaf::<A, O>(acc, dest, pass, place % chunks == turn);
    }
}

/// One tile of a drain against the one window it lands in, written only where `lands`: every
/// barrier is reached whatever it says, so planes landing different fragments still meet at the
/// same ones.
#[cube]
fn drain_leaf<A: Numeric, O: Numeric>(
    acc: &Tile,
    dest: &Tile,
    #[comptime] pass: DrainPass,
    lands: bool,
) {
    match pass {
        DrainPass::Copy => copy_where_lands(acc, dest, lands),
        DrainPass::Spill => spill_where_lands::<A>(acc, lands),
        DrainPass::Add => add_where_lands::<A, O>(acc, dest, lands),
        DrainPass::Bounce => bounce_where_lands::<A, O>(acc, dest, lands),
    }
}

/// `acc` copied into `dest` where it `lands`.
#[cube]
fn copy_where_lands(acc: &Tile, dest: &Tile, lands: bool) {
    if lands {
        dest.clone().copy_cast_from(acc);
    }
}

/// `acc` spilled into its scratch where it `lands`.
#[cube]
fn spill_where_lands<A: Numeric>(acc: &Tile, lands: bool) {
    if lands {
        acc.spill_to_scratch::<A>();
    }
}

/// `acc`'s spilled cells added into `dest` where it `lands`.
#[cube]
fn add_where_lands<A: Numeric, O: Numeric>(acc: &Tile, dest: &Tile, lands: bool) {
    if lands {
        dest.clone().add_from_scratch::<O, A>(acc);
    }
}

/// `acc` spilled and added into `dest` where it `lands`, between the scratch's three barriers.
#[cube]
fn bounce_where_lands<A: Numeric, O: Numeric>(acc: &Tile, dest: &Tile, lands: bool) {
    sync_scratch(acc);
    spill_where_lands::<A>(acc, lands);
    sync_scratch(acc);
    add_where_lands::<A, O>(acc, dest, lands);
    sync_scratch(acc);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::partition::base::Partitioning;
    extern crate cubecl as cubecl_runtime;
    use crate::operand::storage::Write;
    use crate::space::{CubeOrder, PlaneOrder};
    use crate::stage::base::StageStorage;
    use crate::test_scope::test_scope;
    use crate::tile::accumulator::unmapped_cell_mapper::{
        UnmappedCellMapper, UnmappedCellMapperExpand,
    };
    use crate::tile::base::TileExpand;
    use crate::tile::kind::procedural::kind::Procedural;
    use cubecl::ir::Scope;
    use cubecl_runtime::TestRuntime;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    /// A plane's `16 × 16` tile, walked through `K`.
    fn plane() -> Levels {
        Levels::leaf(&[(M, 16), (N, 16), (K, 16)]).walk_every(&[K])
    }

    /// A plane's windows sized over its own box: one for every plane of its cube.
    fn windows(levels: Vec<Level>) -> usize {
        let partitioning =
            Partitioning::new(Space::new(&[(M, 64), (N, 64), (K, 64)]), levels.clone());
        plane_windows(&partitioning.box_of(ComputeScope::Plane), &levels)
    }

    /// The planes of the launch, four to a cube, size the four windows a cube level holding four
    /// planes does: a plane's own box holds one tile of the level, not the cube's four.
    #[test]
    fn the_launch_planes_size_a_window_for_every_plane_of_the_cube() {
        let of_each_cube = plane().planes(&[(M, 2), (N, 2)]).cubes(&[M, N]).build();
        let of_the_launch = plane()
            .launch_planes(
                &[M, N],
                PlaneOrder::new(&[(M, 2), (N, 2)], CubeOrder::RowMajor),
            )
            .build();
        assert_eq!(windows(of_each_cube), 4);
        assert_eq!(windows(of_the_launch), 4);
    }

    /// Blocks of one plane grouped two to a cube: the cube's two planes, not the block's one.
    #[test]
    fn blocks_grouped_in_a_cube_size_a_window_for_each_of_its_planes() {
        let levels = plane()
            .launch_planes(
                &[M, N],
                PlaneOrder::new(&[], CubeOrder::RowMajor).cubes_of(2),
            )
            .build();
        assert_eq!(windows(levels), 2);
    }

    #[test]
    fn the_first_lane_of_the_first_line_lies_at_zero() {
        assert_eq!(line_cell::harness::<TestRuntime>(0, 4, 0), 0);
    }

    #[test]
    fn a_lane_lies_after_the_lines_before_it() {
        assert_eq!(line_cell::harness::<TestRuntime>(3, 4, 1), 13);
    }

    #[test]
    fn held_block_takes_the_gather_contract_shape() {
        let scope = test_scope();
        let computed = |dimensions: &[(Dimension, usize)]| {
            Procedural::__expand_zero::<f32>(&scope, Space::new(dimensions))
                .__expand_tile_method::<f32>(&scope)
        };
        let out = computed(&[(M, 4), (N, 6)]);
        let lhs = computed(&[(M, 4), (K, 8)]);
        let rhs = computed(&[(K, 8), (N, 6)]);

        let sum = register_accumulator::expand::<f32>(
            &scope,
            &out,
            &lhs,
            &rhs,
            SoftwareMatmul::with_register_budget(64),
            Semiring::SumProd,
        );

        let TileKindExpand::PlanePartition(partition) = sum.kind().clone() else {
            panic!("register_accumulator should open a partition");
        };
        let PlaneTileExpand::Registers(block) = partition.__expand_at_method(&scope, 0, 0) else {
            panic!("register_accumulator should hold a register block");
        };
        let shape = (
            block.mr(),
            block.nr(),
            block.vector_size(),
            block.contracted_per_step(),
        );
        assert_eq!(shape, (4, 6, 1, 1));
        assert_eq!(block.__expand_fill_method(&scope), BlockFill::Gather);
    }

    /// The extents of the small sums a mapped drain is refused on.
    const ROWS: usize = 2;
    const COLS: usize = 4;
    /// A line of one value, and a step contracting one.
    const SCALAR: usize = 1;

    /// A `ROWS × COLS` register sum over `[M, N]` with `levels` below it.
    #[cube]
    fn register_sum(#[comptime] levels: Vec<Level>) -> Tile {
        let space = comptime!(Space::new(&[(M, ROWS), (N, COLS)]));
        let block = RegisterData::alloc::<f32>(
            ROWS,
            COLS,
            comptime!(MatrixDimensions::trailing(&space)),
            SCALAR,
            SCALAR,
            comptime!(BlockFill::Matrices),
            comptime!(SoftwareMatmul::with_register_budget(16)),
            comptime!(Accumulation::Contraction(Semiring::SumProd)),
        );
        Tile::new::<f32>(
            TileKind::new_PlaneTile(PlaneTile::new_Registers(block)),
            comptime!(Placement::new(space, 0, levels)),
        )
    }

    /// A `2 × 4` memory window over `[M, N]`.
    fn window(scope: &Scope) -> TileExpand {
        let space = Space::new(&[(M, 2), (N, 4)]);
        Tile::__expand_shared::<f32>(scope, space, StageStorage::STRIDED)
    }

    #[test]
    #[should_panic(expected = "the leaf below the sum should span")]
    fn a_mapped_drain_refuses_a_sum_cut_into_blocks() {
        let scope = test_scope();
        let levels = Levels::leaf(&[(M, 1), (N, 4)]).walk_every(&[M]).build();
        let sum = register_sum::expand(&scope, levels);

        drain_mapped::expand::<UnmappedCellMapper>(
            &scope,
            &sum,
            &window(&scope),
            UnmappedCellMapperExpand {},
        );
    }

    #[test]
    #[should_panic(expected = "should have its cells' whole sums")]
    fn a_mapped_drain_refuses_partials_split_across_planes() {
        let scope = test_scope();
        let levels = Levels::leaf(&[(K, 4)]).planes(&[(K, 2)]).build();
        let sum = register_sum::expand(&scope, levels);

        drain_mapped::expand::<UnmappedCellMapper>(
            &scope,
            &sum,
            &window(&scope),
            UnmappedCellMapperExpand {},
        );
    }

    #[test]
    #[should_panic(expected = "only a register sum")]
    fn a_mapped_drain_refuses_a_sum_that_is_no_register_block() {
        let scope = test_scope();

        drain_mapped::expand::<UnmappedCellMapper>(
            &scope,
            &window(&scope),
            &window(&scope),
            UnmappedCellMapperExpand {},
        );
    }

    #[test]
    #[should_panic(expected = "through a mapper into a memory window")]
    fn a_mapped_drain_refuses_a_destination_outside_memory() {
        let scope = test_scope();
        let sum = register_sum::expand(&scope, Vec::new());
        let computed = Procedural::__expand_zero::<f32>(&scope, Space::new(&[(M, 2), (N, 4)]))
            .__expand_tile_method::<f32>(&scope);

        drain_mapped::expand::<UnmappedCellMapper>(
            &scope,
            &sum,
            &computed,
            UnmappedCellMapperExpand {},
        );
    }

    #[test]
    #[should_panic(expected = "the destination should replace its cells")]
    fn a_mapped_drain_refuses_a_destination_that_adds() {
        let scope = test_scope();
        let sum = register_sum::expand(&scope, Vec::new());
        let mut adding = window(&scope);
        let TileKindExpand::Memory(memory) = adding.kind_mut() else {
            panic!("Tile::shared should be a memory tile");
        };
        memory.access_mut().write = Write::Accumulate;

        drain_mapped::expand::<UnmappedCellMapper>(
            &scope,
            &sum,
            &adding,
            UnmappedCellMapperExpand {},
        );
    }
}
