//! A tile cut into slices along one dimension, where its holder keeps them ([`DimensionSlices`]).

use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::plane::base::PlaneTileExpand;
use cubecl::prelude::*;

use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::share::{SplitShare, unit_share};
use crate::tile::base::Tile;
use crate::tile::cell_mapper::CellMapper;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::plane::base::{PlanePartition, PlaneTile};
use crate::tile::kind::plane::mma::base::MmaData;
use crate::tile::kind::plane::registers::RegisterData;
use crate::tile::placement::Placement;

/// Who keeps a tile's slices, and so how a slice is read whole.
#[allow(clippy::large_enum_variant)]
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub enum DimensionSlicesKind {
    /// A register block a unit holds whole: a slice runs along its columns, in its registers.
    Registers(RegisterData),
    /// A window of shared memory a plane holds: its units take a slice's cells in turns and meet
    /// on the slice's partials.
    Window(Memory),
    /// A plane's grid of fragments. A manual-mma fragment's cells are read in its registers, each
    /// unit keeping the rows it holds cells of; a cmma fragment's lie where the instruction keeps
    /// them, and are only scaled, through the plane's scratch.
    Fragments(PlanePartition),
    /// One fragment of a plane's, reached the same way.
    Fragment(PlaneTile),
}

/// A tile cut into slices along `dimension`, one for every index of its other dimensions, each read
/// and written whole where the tile's holder keeps it: the verbs an op reducing or broadcasting
/// along one dimension runs. The slices write through to the tile.
///
/// # Assumptions
///
/// `dimension` is the tile's innermost, the one its cells are contiguous along.
///
/// # Panics
///
/// As the kernel expands, naming the dimension, where `dimension` breaks that Assumption.
#[derive(CubeType)]
pub struct DimensionSlices {
    kind: DimensionSlicesKind,
    #[cube(comptime)]
    space: Space,
    #[cube(comptime)]
    dimension: Dimension,
    /// Whether the holder of the slices has every cell of the tile, each summed whole.
    #[cube(comptime)]
    whole: bool,
    /// Whether the tile carries scales its drain applies.
    #[cube(comptime)]
    scaled: bool,
}

#[cube]
pub fn along(this: &Tile, #[comptime] dimension: Dimension) -> DimensionSlices {
    let holder = comptime!(this.placement().holder());
    let space = comptime!(this.placement().space.clone());
    comptime!(assert!(
        space.dimension_at(space.rank() - 1) == dimension,
        "Tile::along: a slice runs along the tile's innermost dimension, and {dimension:?} is not the \
         innermost of {space:?}"
    ));
    let kind = match &this.kind() {
        TileKind::PlanePartition(partition) => partition.slices(),
        TileKind::PlaneTile(tile) => tile.slices(),
        TileKind::Memory(window) => window_slices(window, holder),
        TileKind::TmaGmem(_) | TileKind::Procedural(_) | TileKind::Lines(_) => panic!(
            "Tile::along: a register block, a plane's fragments, or a plane's window holds \
             slices"
        ),
    };
    let whole = comptime!(holds_whole_cells(&this.placement()));
    let scaled = this.carried_scales().scaled();
    DimensionSlices {
        kind,
        space,
        dimension,
        whole,
        scaled,
    }
}

/// Whether the holder of a tile at `place` has all of its cells, no level splitting what a sum of
/// them contracts.
fn holds_whole_cells(place: &Placement) -> bool {
    let space = &place.space;
    space.leaf(place.below()) == *space
        && place.levels.iter().all(|level| {
            !unit_share(level, space).reduces()
                && SplitShare::new(level, space, space) == SplitShare::Whole
        })
}

/// [`along`] of a window, which the plane that holds it reads slice by slice.
#[cube]
fn window_slices(window: &Memory, #[comptime] holder: ComputeScope) -> DimensionSlicesKind {
    comptime!(assert!(
        holder == ComputeScope::Plane,
        "Tile::along: a window of shared memory is read slice by slice by the plane \
         that holds it; this one is held by {holder:?}"
    ));
    DimensionSlicesKind::new_Window(window.clone())
}

#[cube]
pub fn slices_per_unit(this: &Tile, #[comptime] dimension: Dimension) -> comptime_type!(usize) {
    let define!(Served) = this.element();
    let every = comptime!(this.placement().space.shape().slices_along(dimension));
    match &this.kind() {
        TileKind::PlanePartition(partition) => match partition.at(0usize, 0usize) {
            PlaneTile::Mma(fragment) => fragments_slices_per_unit::<Served>(partition, &fragment),
            PlaneTile::Cmma(_) | PlaneTile::Registers(_) => comptime!(every),
            PlaneTile::Wgmma(_) => panic!(
                "Tile::slices_per_unit: a plane group accumulator's slices are not read in \
                 place; drain it first"
            ),
        },
        TileKind::PlaneTile(tile) => match tile {
            PlaneTile::Mma(fragment) => fragment.rows_per_unit::<Served>(),
            PlaneTile::Cmma(_) | PlaneTile::Registers(_) => comptime!(every),
            PlaneTile::Wgmma(_) => panic!(
                "Tile::slices_per_unit: a plane group accumulator's slices are not read in \
                 place; drain it first"
            ),
        },
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(every),
    }
}

/// [`slices_per_unit`] of a plane's manual-mma fragments: the rows a unit holds of each.
#[cube]
fn fragments_slices_per_unit<Served: Numeric>(
    partition: &PlanePartition,
    fragment: &MmaData,
) -> comptime_type!(usize) {
    let rows = fragment.rows_per_unit::<Served>();
    comptime!(partition.tiles().0 * rows)
}

#[cube]
impl DimensionSlices {
    /// `self[c] = mapper(c, self[c])` on a register sum, in place, so
    /// [`drained_into`](Tile::drained_into) stores the mapped values. `c` counts from the tile's
    /// origin in the order of the sum's space: a mapper that needs a cell's place in the launch
    /// adds the region's origin itself.
    ///
    /// # Assumptions
    ///
    /// - The slices are a unit's register block holding every cell of the tile.
    /// - No level splits among units, planes or cubes a dimension the tile's space lacks. Such a
    ///   split is taken to be of the sum's contraction, whether or not an operand holds the
    ///   dimension.
    /// - The sum carries no scales, which its drain would apply after the map.
    /// - `E` is the element the sum holds.
    ///
    /// # Guarantees
    ///
    /// - Every cell of the tile is mapped, those the drain's window masks among them.
    /// - Each line is mapped in `f32` and kept at `E`: an `f64` sum comes out rounded to `f32`.
    ///
    /// # Panics
    ///
    /// Expansion panics where an Assumption is broken.
    pub fn map<E: Float, M: CellMapper>(&mut self, mapper: &M) {
        let whole = self.whole;
        comptime!(assert!(
            whole,
            "DimensionSlices::map: each unit should hold every cell of {:?}, summed whole; a \
             level cuts it into blocks or splits its contraction",
            self.space
        ));
        let scaled = self.scaled;
        comptime!(assert!(
            !scaled,
            "DimensionSlices::map: the sum carries scales its drain applies, after the map"
        ));
        match &mut self.kind {
            DimensionSlicesKind::Registers(block) => block.map_along::<E, M>(mapper, &self.space),
            DimensionSlicesKind::Window(_)
            | DimensionSlicesKind::Fragments(_)
            | DimensionSlicesKind::Fragment(_) => {
                panic!("DimensionSlices::map: only a register block is mapped in place")
            }
        }
    }

    /// `self[i, s] = self[i, s] · scale + bias[i, s]`, the procedural `bias` read at each cell's
    /// coordinates, windowed to the same region as the tile. A cmma fragment is drained first
    /// into a window of shared memory the calling plane holds.
    pub fn scale_add<E: Float>(&mut self, scale: E, bias: &Tile) {
        let recipe = bias.recipe();
        match &mut self.kind {
            DimensionSlicesKind::Registers(block) => {
                block.scale_add_along::<E>(scale, recipe, &self.space)
            }
            DimensionSlicesKind::Window(window) => {
                window.scale_add_along::<E>(scale, recipe, &self.space, self.dimension)
            }
            DimensionSlicesKind::Fragments(partition) => {
                partition.scale_add_along::<E>(scale, recipe, &self.space)
            }
            DimensionSlicesKind::Fragment(tile) => tile.manual_fragment().scale_add_along::<E>(
                scale,
                recipe,
                &self.space,
                (0usize, 0usize),
            ),
        }
    }

    /// `self[i, s] *= factors[i]`, `factors` holding one factor for every slice of the tile in
    /// every unit, as a softmax kept in a window holds its state: where [`mul`](Self::mul) reads a
    /// manual-mma fragment's factors one for each row its unit holds, this reads each row's own.
    pub fn mul_every_slice<E: Float>(&mut self, factors: &Array<E>) {
        match &mut self.kind {
            DimensionSlicesKind::Registers(block) => block.mul_along::<E>(factors, 0usize),
            DimensionSlicesKind::Window(window) => {
                window.mul_along::<E>(factors, &self.space, self.dimension)
            }
            DimensionSlicesKind::Fragments(partition) => partition.mul_every_row::<E>(factors),
            DimensionSlicesKind::Fragment(tile) => tile.mul_every_row(factors, 0usize),
        }
    }

    /// `self[c] = self[c] · exp(bias[c])`, the procedural `bias` read at each cell's coordinates as
    /// a log-weight: a cell whose bias is the minimum value or below is masked and becomes zero,
    /// whatever its score. It weighs scores by a decay instead of a softmax where their holder
    /// keeps them. A cmma fragment is drained into a window first.
    pub fn mul_exp<E: Float>(&mut self, bias: &Tile) {
        let recipe = bias.recipe();
        match &mut self.kind {
            DimensionSlicesKind::Registers(block) => block.mul_exp_along::<E>(recipe, &self.space),
            DimensionSlicesKind::Window(window) => {
                window.mul_exp_along::<E>(recipe, &self.space, self.dimension)
            }
            DimensionSlicesKind::Fragments(partition) => {
                partition.mul_exp_along::<E>(recipe, &self.space)
            }
            DimensionSlicesKind::Fragment(tile) => {
                tile.manual_fragment()
                    .mul_exp_along::<E>(recipe, &self.space, (0usize, 0usize))
            }
        }
    }

    /// `self[i, s] *= factors[i]`: what a softmax's earlier blocks were summed into, under the
    /// factors [`OnlineSoftmax::step`](crate::ops::softmax::OnlineSoftmax::step) returns, held as
    /// this tile's slices are cut. A plane's fragments bounce through its scratch, met on
    /// `sync_plane`: every unit of the plane calls it.
    pub fn mul<E: Float>(&mut self, factors: &Array<E>) {
        match &mut self.kind {
            DimensionSlicesKind::Registers(block) => block.mul_along::<E>(factors, 0usize),
            DimensionSlicesKind::Window(window) => {
                window.mul_along::<E>(factors, &self.space, self.dimension)
            }
            DimensionSlicesKind::Fragments(partition) => partition.mul_along::<E>(factors),
            DimensionSlicesKind::Fragment(tile) => tile.mul_along(factors, 0usize),
        }
    }

    /// `self[c] = exp(self[c] · scale + bias[c] − logsumexp[c])`: the probabilities of a softmax
    /// whose logsumexp is known, read back from it instead of walking the score again. `logsumexp`
    /// is a window of memory that omits the dimension the softmax ran along, which it broadcasts
    /// over: along the slices where that dimension is the innermost, along each slice where it is
    /// not, as a walk owned by the keys holds its scores keys first. Its other dimensions are this
    /// tile's, or one wide. A cell whose logsumexp is the minimum value, every key of its softmax
    /// masked, is left at zero. A plane's manual-mma fragments read each cell's logsumexp in place,
    /// a row's or a column's, so a walk owned by the keys keeps its scores in registers.
    pub fn probabilities<E: Float>(&mut self, scale: E, bias: &Tile, logsumexp: &Tile) {
        let recipe = bias.recipe();
        let broadcast = comptime!(Broadcast::new(&self.space, &logsumexp.placement().space));
        let count = comptime!(logsumexp.placement().space.cells());
        match &mut self.kind {
            DimensionSlicesKind::Registers(block) => block.probabilities_along::<E>(
                scale,
                recipe,
                &logsumexp.cells::<E>(count),
                &self.space,
                broadcast,
            ),
            DimensionSlicesKind::Window(window) => window.probabilities_along::<E>(
                scale,
                recipe,
                &logsumexp.cells::<E>(count),
                &self.space,
                broadcast,
            ),
            DimensionSlicesKind::Fragments(partition) => partition.probabilities_along::<E>(
                scale,
                recipe,
                logsumexp.mem("DimensionSlices::probabilities"),
                &self.space,
                broadcast,
            ),
            DimensionSlicesKind::Fragment(tile) => tile.manual_fragment().probabilities_along::<E>(
                scale,
                recipe,
                logsumexp.mem("DimensionSlices::probabilities"),
                &self.space,
                broadcast,
                (0usize, 0usize),
            ),
        }
    }

    /// `self[c] = probabilities[c] · (self[c] − delta[c])`: a softmax's gradient against its
    /// scores, where `self` holds the gradient against its probabilities and `delta` is, for each
    /// softmax, `Σ probabilities · self` along the dimension it ran along. `delta` broadcasts as
    /// [`probabilities`](DimensionSlices::probabilities)'s logsumexp does; the probabilities are
    /// cut as `self` is, held by the same holder: a unit's block, a plane's window, or a plane's
    /// manual-mma fragments laid alike.
    pub fn softmax_gradient<E: Float>(&mut self, probabilities: &DimensionSlices, delta: &Tile) {
        comptime!(assert!(
            self.space == probabilities.space && self.dimension == probabilities.dimension,
            "DimensionSlices::softmax_gradient: the probabilities are cut as the gradient is, along \
             {:?} of {:?}, not along {:?} of {:?}",
            self.dimension,
            self.space,
            probabilities.dimension,
            probabilities.space
        ));
        let broadcast = comptime!(Broadcast::new(&self.space, &delta.placement().space));
        let count = comptime!(delta.placement().space.cells());
        match (&mut self.kind, &probabilities.kind) {
            (
                DimensionSlicesKind::Registers(block),
                DimensionSlicesKind::Registers(probabilities),
            ) => block.softmax_gradient_along::<E>(
                probabilities,
                &delta.cells::<E>(count),
                broadcast,
            ),
            (DimensionSlicesKind::Window(window), DimensionSlicesKind::Window(probabilities)) => {
                window.softmax_gradient_along::<E>(
                    probabilities,
                    &delta.cells::<E>(count),
                    &self.space,
                    broadcast,
                )
            }
            (
                DimensionSlicesKind::Fragments(partition),
                DimensionSlicesKind::Fragments(probabilities),
            ) => partition.softmax_gradient_along::<E>(
                probabilities,
                delta.mem("DimensionSlices::softmax_gradient"),
                broadcast,
            ),
            (DimensionSlicesKind::Fragment(tile), DimensionSlicesKind::Fragment(probabilities)) => {
                tile.manual_fragment().softmax_gradient_along::<E>(
                    &probabilities.manual_fragment(),
                    delta.mem("DimensionSlices::softmax_gradient"),
                    broadcast,
                    (0usize, 0usize),
                )
            }
            _ => panic!(
                "DimensionSlices::softmax_gradient: the gradient and its probabilities are held alike, \
                 both in a unit's block, a plane's window or a plane's fragments"
            ),
        }
    }
}

#[cube]
impl DimensionSlices {
    /// Each slice's max, starting from `seed`'s.
    pub(crate) fn maxima<E: Float>(&self, seed: &Array<E>) -> Array<E> {
        match &self.kind {
            DimensionSlicesKind::Registers(block) => block.maxima_along::<E>(seed),
            DimensionSlicesKind::Window(window) => {
                window.maxima_along::<E>(seed, &self.space, self.dimension)
            }
            DimensionSlicesKind::Fragments(partition) => partition.maxima_along::<E>(seed),
            DimensionSlicesKind::Fragment(tile) => tile.manual_fragment().maxima_along(seed),
        }
    }

    /// `self[i, s] = 2^(self[i, s] · scale − offsets[i])`: one multiply-add and one
    /// [`exp2`](Exp2::exp2) a cell, the exponential as the hardware computes it. An infinite
    /// offset sends its slice's cells to zero.
    pub(crate) fn exp2_scaled_minus<E: Float>(&mut self, scale: E, offsets: &Array<E>) {
        match &mut self.kind {
            DimensionSlicesKind::Registers(block) => {
                block.exp2_scaled_minus_along::<E>(scale, offsets)
            }
            DimensionSlicesKind::Window(window) => {
                window.exp2_scaled_minus_along::<E>(scale, offsets, &self.space, self.dimension)
            }
            DimensionSlicesKind::Fragments(partition) => {
                partition.exp2_scaled_minus_along::<E>(scale, offsets)
            }
            DimensionSlicesKind::Fragment(tile) => tile
                .manual_fragment()
                .exp2_scaled_minus_along(scale, offsets, 0usize),
        }
    }

    /// Each slice's sum.
    pub(crate) fn sums<E: Float>(&self) -> Array<E> {
        match &self.kind {
            DimensionSlicesKind::Registers(block) => block.sums_along::<E>(),
            DimensionSlicesKind::Window(window) => {
                window.sums_along::<E>(&self.space, self.dimension)
            }
            DimensionSlicesKind::Fragments(partition) => partition.sums_along::<E>(),
            DimensionSlicesKind::Fragment(tile) => tile.manual_fragment().sums_along(),
        }
    }

    /// `values`, the slots a unit of a manual-mma grid keeps for the rows it holds cells of
    /// ([`Tile::slices_per_unit`]), written into `window`, a plane's window of one cell a slice in
    /// slice order: each slice written once, by a unit holding it. The caller meets the plane
    /// before the window is read.
    pub(crate) fn store_held<E: Float>(&self, values: &Array<E>, window: &mut Tile) {
        comptime!(assert!(
            window.placement().holder() == ComputeScope::Plane
                && window.placement().space.cells()
                    == self.space.shape().slices_along(self.dimension),
            "DimensionSlices::store_held: a plane's window of one cell for each of the {} slices of \
             {:?}, not {:?} held by {:?}",
            self.space.shape().slices_along(self.dimension),
            self.space,
            window.placement().space,
            window.placement().holder()
        ));
        match window.kind_mut() {
            TileKind::Memory(memory) => self.store_held_in::<E>(values, memory),
            TileKind::PlanePartition(_)
            | TileKind::PlaneTile(_)
            | TileKind::TmaGmem(_)
            | TileKind::Procedural(_)
            | TileKind::Lines(_) => panic!(
                "DimensionSlices::store_held: the slices' state lands in a window of shared memory"
            ),
        }
    }

    /// [`store_held`](Self::store_held) into the window's memory.
    fn store_held_in<E: Float>(&self, values: &Array<E>, memory: &mut Memory) {
        match &self.kind {
            DimensionSlicesKind::Fragments(partition) => partition.store_along::<E>(values, memory),
            DimensionSlicesKind::Fragment(tile) => tile
                .manual_fragment()
                .store_along::<E>(values, memory, 0usize, 0usize),
            DimensionSlicesKind::Registers(_) | DimensionSlicesKind::Window(_) => panic!(
                "DimensionSlices::store_held: a unit's block and a plane's window keep every slice's \
                 slot alike; only a manual-mma grid's units keep their own rows"
            ),
        }
    }

    /// `2^(value · scale − offset)`, a cell of [`exp2_scaled_minus`](Self::exp2_scaled_minus).
    pub(crate) fn exp2_scaled_minus_cell<E: Float>(value: E, scale: E, offset: E) -> E {
        (value * scale - offset).exp2()
    }

    /// `value · exp(bias)`, zero where `bias` is the minimum value.
    pub(crate) fn mul_exp_cell<E: Float>(value: E, bias: E) -> E {
        select(bias > E::min_value(), value * bias.exp(), E::from_int(0))
    }

    /// `exp(value − slice)`, zero where `slice` is itself masked: a slice with nothing live yet,
    /// whose max is still the minimum value.
    pub(crate) fn exp_minus_cell<E: Float>(value: E, slice: E) -> E {
        let live = slice > E::min_value();
        select(live, (value - slice).exp(), E::from_int(0))
    }
}

/// Where each cell of a tile cut into slices along its innermost dimension reads a tile that omits
/// some of its dimensions, which it broadcasts over: the read cell is an offset for each slice plus
/// one step for each position along the slice.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Broadcast {
    /// The cell of the broadcast tile each slice's first position reads, read by the slice's index.
    pub slice: Vec<usize>,
    /// Cells of the broadcast tile one position along a slice moves: zero where the slices run
    /// along an omitted dimension.
    pub position: usize,
}

impl Broadcast {
    /// How a tile over `space` reads one over `broadcast`.
    ///
    /// # Assumptions
    ///
    /// Every dimension of `broadcast` is one of `space`'s at its extent, or one wide where `space`
    /// omits it.
    ///
    /// # Panics
    ///
    /// Where a dimension of `broadcast` breaks that Assumption.
    pub fn new(space: &Space, broadcast: &Space) -> Self {
        assert!(
            broadcast
                .dimensions()
                .all(|dimension| fits_broadcast(space, broadcast, dimension)),
            "Broadcast::new: every dimension of {broadcast:?} is one of {space:?}'s at its extent, or \
             one wide where it is none of them"
        );
        let innermost = space.dimension_at(space.rank() - 1);
        let outer: Vec<Dimension> = (0..space.rank() - 1)
            .map(|p| space.dimension_at(p))
            .collect();
        let slices = outer.iter().map(|&a| space.extent(a)).product::<usize>();
        let slice = (0..slices)
            .map(|index| {
                let mut rest = index;
                let mut offset = 0;
                for &dimension in outer.iter().rev() {
                    let extent = space.extent(dimension);
                    offset += (rest % extent) * broadcast_stride(broadcast, dimension);
                    rest /= extent;
                }
                offset
            })
            .collect();
        let position = broadcast_stride(broadcast, innermost);
        Self { slice, position }
    }

    /// The broadcast tile's cell that position `position` of slice `slice` reads.
    pub fn at(&self, slice: usize, position: usize) -> usize {
        self.slice[slice] + position * self.position
    }

    /// The cell the first slice's first position reads and the cells one slice and one position
    /// move it, for slices that read the broadcast tile evenly, as a tile of two dimensions does:
    /// what a fragment computes each cell's read from, its row the slice and its column the
    /// position.
    ///
    /// # Panics
    ///
    /// Where the slices do not step evenly.
    pub fn strides(&self) -> (usize, usize, usize) {
        let first = self.slice[0];
        let per_slice = self.slice.get(1).map_or(0, |second| second - first);
        assert!(
            self.slice
                .iter()
                .enumerate()
                .all(|(i, &cell)| cell == first + i * per_slice),
            "Broadcast::strides: the slices read {:?}, not evenly",
            self.slice
        );
        (first, per_slice, self.position)
    }
}

/// Whether `dimension` of `broadcast` is one of `space`'s at its extent, or one wide where `space`
/// omits it.
fn fits_broadcast(space: &Space, broadcast: &Space, dimension: Dimension) -> bool {
    if space.contains(dimension) {
        space.extent(dimension) == broadcast.extent(dimension)
    } else {
        broadcast.extent(dimension) == 1
    }
}

/// Cells of `broadcast` one step along `dimension` moves: zero where `broadcast` omits it.
fn broadcast_stride(broadcast: &Space, dimension: Dimension) -> usize {
    if broadcast.contains(dimension) {
        (broadcast.position(dimension) + 1..broadcast.rank())
            .map(|p| broadcast.extent_at(p))
            .product::<usize>()
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::semiring::Semiring;
    use crate::ops::matmul::software_matmul::SoftwareMatmul;
    use crate::space::coords::Coords;
    use crate::space::matrix::MatrixDimensions;
    use crate::space::partition::level::Level;
    use crate::space::partition::levels::Levels;
    use crate::stage::base::StageStorage;
    use crate::test_scope::test_scope;
    use crate::tile::base::TileExpand;
    use crate::tile::cell_mapper::CellMapperExpand;
    use crate::tile::kind::plane::registers::Accumulation;
    use cubecl::ir::Scope;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    /// The extents of the small sums a map is refused on.
    const ROWS: usize = 2;
    const COLS: usize = 4;
    /// A line of one value, and a step contracting one.
    const SCALAR: usize = 1;
    /// A line of one cell's partials, one for each value a step contracts.
    const PARTIALS: usize = 4;

    #[derive(CubeType, Clone)]
    struct Negation;

    #[cube]
    impl CellMapper for Negation {
        fn map<W: Size>(&self, _at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W> {
            -sum
        }
    }

    /// A `ROWS × COLS` register sum over `[M, N]` with `levels` below it, contracting `step`
    /// values a step, its lines as wide.
    #[cube]
    fn register_sum(#[comptime] levels: Vec<Level>, #[comptime] step: usize) -> Tile {
        let space = comptime!(Space::new(&[(M, ROWS), (N, COLS)]));
        let block = RegisterData::alloc::<f32>(
            ROWS,
            COLS,
            comptime!(MatrixDimensions::trailing(&space)),
            step,
            step,
            comptime!(SoftwareMatmul::with_register_budget(16)),
            comptime!(Accumulation::Contraction(Semiring::SumProd)),
        );
        Tile::new::<f32>(
            TileKind::new_PlaneTile(PlaneTile::new_Registers(block)),
            comptime!(Placement::new(space, 0, levels)),
        )
    }

    /// A `ROWS × COLS` window of shared memory a plane holds.
    #[cube]
    fn plane_window() -> Tile {
        let space = comptime!(Space::new(&[(M, ROWS), (N, COLS)]));
        let window =
            Tile::shared::<f32>(comptime!(space.clone()), comptime!(StageStorage::STRIDED));
        let levels = comptime!(
            Levels::leaf(&[(M, ROWS), (N, COLS)])
                .planes(&[(M, 1)])
                .build()
        );
        Tile::new::<f32>(
            window.kind().clone(),
            comptime!(Placement::new(space, 1, levels)),
        )
    }

    fn map_negated(scope: &Scope, tile: &TileExpand) {
        along::expand(scope, tile, N)
            .__expand_map_method::<f32, Negation>(scope, &NegationExpand {});
    }

    #[test]
    #[should_panic(expected = "a level cuts it into blocks")]
    fn a_sum_cut_into_blocks_is_not_mapped() {
        let scope = test_scope();
        let levels = Levels::leaf(&[(M, 1), (N, 4)]).walk_every(&[M]).build();

        map_negated(&scope, &register_sum::expand(&scope, levels, SCALAR));
    }

    #[test]
    #[should_panic(expected = "splits its contraction")]
    fn a_sum_split_across_units_is_not_mapped() {
        let scope = test_scope();
        let levels = Levels::leaf(&[(K, 4)]).units(&[(K, 2)]).build();

        map_negated(&scope, &register_sum::expand(&scope, levels, SCALAR));
    }

    #[test]
    #[should_panic(expected = "splits its contraction")]
    fn a_sum_split_across_planes_is_not_mapped() {
        let scope = test_scope();
        let levels = Levels::leaf(&[(K, 4)]).planes(&[(K, 2)]).build();

        map_negated(&scope, &register_sum::expand(&scope, levels, SCALAR));
    }

    #[test]
    #[should_panic(expected = "splits its contraction")]
    fn a_sum_split_across_cubes_is_not_mapped() {
        let scope = test_scope();
        let levels = Levels::leaf(&[(K, 4)]).cubes(&[K]).build();

        map_negated(&scope, &register_sum::expand(&scope, levels, SCALAR));
    }

    /// What a gathered `lhs` against an rhs vectorized along `K` leaves in a block.
    #[test]
    #[should_panic(expected = "partials, summed only at its drain")]
    fn a_line_of_partials_is_not_mapped() {
        let scope = test_scope();

        map_negated(&scope, &register_sum::expand(&scope, Vec::new(), PARTIALS));
    }

    #[test]
    #[should_panic(expected = "carries scales its drain applies")]
    fn a_scaled_sum_is_not_mapped() {
        let scope = test_scope();
        let sum = register_sum::expand(&scope, Vec::new(), SCALAR);
        let space = Space::new(&[(M, ROWS), (N, COLS)]);
        let scale = Tile::__expand_shared::<f32>(&scope, space, StageStorage::STRIDED);

        map_negated(&scope, &sum.__expand_mul_method(&scope, &scale));
    }

    #[test]
    #[should_panic(expected = "only a register block is mapped")]
    fn a_window_is_not_mapped() {
        let scope = test_scope();

        map_negated(&scope, &plane_window::expand(&scope));
    }

    /// A tile over a dimension the space spans at another extent is no broadcast of it.
    #[test]
    #[should_panic(expected = "Broadcast::new: every dimension")]
    fn a_broadcast_at_another_extent_panics() {
        let _ = Broadcast::new(&Space::new(&[(M, 4), (N, 8)]), &Space::new(&[(N, 4)]));
    }

    /// A row read by every slice steps along the slice and stays put across slices.
    #[test]
    fn a_row_broadcast_over_the_slices_steps_along_each_slice() {
        let broadcast = Broadcast::new(&Space::new(&[(M, 4), (N, 8)]), &Space::new(&[(N, 8)]));
        assert_eq!(broadcast.strides(), (0, 0, 1));
    }

    /// A column read along each slice stays put along the slice and steps across slices.
    #[test]
    fn a_column_broadcast_along_the_slices_steps_across_them() {
        let broadcast = Broadcast::new(&Space::new(&[(M, 4), (N, 8)]), &Space::new(&[(M, 4)]));
        assert_eq!(broadcast.strides(), (0, 1, 0));
    }

    /// Slices that read a tile unevenly have no one stride between them.
    #[test]
    #[should_panic(expected = "Broadcast::strides")]
    fn uneven_slices_have_no_strides() {
        let broadcast = Broadcast {
            slice: vec![0, 1, 3],
            position: 1,
        };
        let _ = broadcast.strides();
    }
}
