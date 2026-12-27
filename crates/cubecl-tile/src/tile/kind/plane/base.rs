//! The plane-level tile ([`PlaneTile`]) and the grid of them one plane owns
//! ([`PlanePartition`]).

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::plane::mma::base::MmaFragmentExpand;
use crate::tile::kind::plane::mma::block_scaled::assert_block_scaled;
use crate::tile::kind::plane::mma::lane_runs::{lane_run_steps, loads_one_deep_run};
use crate::tile::kind::plane::registers::assert_whole_cells;
use cubecl::{
    cmma::{MatrixIdent, MatrixLayout},
    prelude::*,
};

use crate::algebra::monoid::Monoid;
use crate::algebra::semiring::Semiring;
use crate::operand::packing::Packing;
use crate::ops::matmul::instruction::{BlockScaledOperands, Instruction, MmaShape};
use crate::ops::matmul::leaf::scale::Side;
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::matrix::MatrixDimensions;
use crate::space::partition::level::Level;
use crate::space::partition::levels::Levels;
use crate::space::region::Region;
use crate::space::step::Step;
use crate::tile::accumulator::base::{GridShape, Scratch};
use crate::tile::base::Tile;
use crate::tile::cell_scales::CellScales;
use crate::tile::factor::Factor;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::plane::cells::CellLines;
use crate::tile::kind::plane::cmma::CmmaData;
use crate::tile::kind::plane::load_matrix::PairAxis;
use crate::tile::kind::plane::matrix_grid::MatrixGrid;
use crate::tile::kind::plane::mma::base::{DeepLoad, MmaData, MmaFragment, MmaFragmentSpec};
use crate::tile::kind::plane::registers::{Accumulation, RegisterData};
use crate::tile::kind::plane::wgmma::WgmmaData;
use crate::tile::kind::procedural::kind::Procedural;
use crate::tile::placement::Placement;
use crate::tile::slices::Broadcast;
use crate::tile::slices::DimensionSlicesKind;

/// How a plane-resident accumulator holds its sum.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AccumulatorSpec {
    /// The instruction the sum contracts through.
    pub form: Instruction,
    /// How a register block's cells are shaped; `Some` exactly where `form` is
    /// [`Instruction::Registers`].
    pub register_cells: Option<RegisterCellShape>,
    /// What the sum accumulates under.
    pub accumulation: Accumulation,
}

/// How the cells of a register block accumulator are shaped.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RegisterCellShape {
    /// The cells each of the block's lines holds, in cells.
    pub vector_size: usize,
    /// The values of a cell one step of the rhs brings, in values.
    pub contracted_per_step: usize,
}

/// One plane-level tile, by encoding ([`Instruction`]). A plane group MMA's is a plane group's
/// rather than one plane's: the group's planes hold it between them, as one plane's units hold a
/// fragment.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub enum PlaneTile {
    Cmma(CmmaData),
    Mma(MmaData),
    /// The software leaf's accumulator: a register block, not a hardware fragment.
    Registers(RegisterData),
    /// A plane group's MMA accumulator, its four planes' share of one `64 × n` tile.
    Wgmma(WgmmaData),
}

#[cube]
impl PlaneTile {
    /// The semiring this tile contracts under: a hardware instruction runs the sum of products
    /// alone, a register block the one it was opened with.
    pub fn semiring(&self) -> comptime_type!(Semiring) {
        match self {
            PlaneTile::Cmma(_) | PlaneTile::Mma(_) | PlaneTile::Wgmma(_) => {
                comptime!(Semiring::SumProd)
            }
            PlaneTile::Registers(d) => comptime!(d.accumulation().semiring("PlaneTile::mma")),
        }
    }

    /// Whether this tile contracts through the device's manual MMA.
    pub fn contracts_through_mma(&self) -> comptime_type!(bool) {
        match self {
            PlaneTile::Mma(_) => comptime!(true),
            PlaneTile::Cmma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => comptime!(false),
        }
    }

    /// Whether this tile's sum is backed by a scratch ([`Instruction::takes_scratch`]), so it
    /// drains through one.
    pub fn takes_scratch(&self) -> comptime_type!(bool) {
        let instruction = self.instruction();
        comptime!(instruction.takes_scratch())
    }

    /// How this tile's units write its sum, held at `T`, out of their registers into a
    /// destination bound `width` values a line where it would otherwise bounce
    /// ([`CmmaData::cell_lines_of_width`]); `None` for the forms that write their own cells whatever the
    /// destination, which never bounce.
    pub fn cell_lines_of_width<T: Numeric>(
        &self,
        #[comptime] width: usize,
    ) -> comptime_type!(Option<CellLines>) {
        match self {
            PlaneTile::Cmma(d) => d.cell_lines_of_width::<T>(width),
            PlaneTile::Mma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => comptime!(None),
        }
    }

    /// Whether a contraction rereading this tile as its `A` reads its columns in another order than
    /// they lie ([`MmaData::reorders_as_a`]).
    pub fn reorders_as_a<E: Numeric>(&self) -> comptime_type!(bool) {
        match self {
            PlaneTile::Mma(data) => mma_reorders_as_a::<E>(data),
            PlaneTile::Cmma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => comptime!(false),
        }
    }

    /// Whether this tile contracts through the block-scaled instruction, which reads its factors'
    /// packed codes as they are stored.
    pub fn reads_codes_as_stored(&self) -> comptime_type!(bool) {
        match self {
            PlaneTile::Mma(data) => comptime!(data.operands().block_scaled().is_some()),
            PlaneTile::Cmma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => comptime!(false),
        }
    }

    /// The instruction this fragment or block contracts through.
    pub fn instruction(&self) -> comptime_type!(Instruction) {
        match self {
            PlaneTile::Cmma(_) => comptime!(Instruction::Cmma),
            PlaneTile::Mma(d) => d.instruction(),
            PlaneTile::Registers(r) => comptime!(Instruction::Registers { config: r.config() }),
            PlaneTile::Wgmma(_) => comptime!(Instruction::Wgmma),
        }
    }

    /// `self[i, :] *= factors[first + i]` for every slice `i` along the tile's columns: a register
    /// block in place, a cmma fragment bounced through its slot of the plane's scratch on
    /// `sync_plane`.
    pub fn mul_along<T: Numeric>(&self, factors: &Array<T>, #[comptime] first: usize) {
        match self {
            PlaneTile::Registers(block) => mul_block_along(block, factors, first),
            PlaneTile::Cmma(fragment) => fragment.mul_along(factors, first),
            PlaneTile::Mma(fragment) => mul_fragment_along(fragment, factors, first),
            PlaneTile::Wgmma(_) => panic!(
                "PlaneTile::mul_along: a plane group accumulator is written by the MMAs in flight, \
                 and scaled only once they are done, at its drain"
            ),
        }
    }

    /// `self[i, :] *= factors[first + i]` for every row `i` of the tile, `factors` holding every
    /// row in every unit: a manual-mma fragment reads the factor of each row its unit holds cells
    /// of ([`MmaData::held_rows`]); a register block and a cmma fragment index every row
    /// already, as [`mul_along`](Self::mul_along) does.
    pub fn mul_every_row<T: Numeric>(&self, factors: &Array<T>, #[comptime] first: usize) {
        match self {
            PlaneTile::Mma(fragment) => self.mul_along(&fragment.held_rows(factors, first), 0usize),
            PlaneTile::Registers(_) | PlaneTile::Cmma(_) | PlaneTile::Wgmma(_) => {
                self.mul_along(factors, first)
            }
        }
    }

    /// This accumulator tile with each cell cast to `E` where its units hold it
    /// ([`MmaData::cast`]). A cmma fragment or a register block is cast as it drains.
    pub fn cast<T: Numeric, E: Numeric>(&self) -> PlaneTile {
        match self {
            PlaneTile::Mma(fragment) => PlaneTile::new_Mma(fragment.cast::<T, E>()),
            PlaneTile::Cmma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => panic!(
                "Tile::cast: a manual-mma accumulator is cast in its registers; a cmma fragment, \
                 a register block or a plane group accumulator is cast as it drains"
            ),
        }
    }

    /// Spill this tile into its slot of the plane's scratch. Only a cmma tile bounces.
    pub fn spill_to_scratch<T: Numeric>(&self) {
        match self {
            PlaneTile::Cmma(d) => d.spill_to_scratch::<T>(),
            PlaneTile::Mma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => {
                panic!("PlaneTile::spill_to_scratch: only a cmma tile bounces through a scratch")
            }
        }
    }

    /// Add this tile's spilled cells into `mem`.
    pub fn add_from_scratch<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        match self {
            PlaneTile::Cmma(d) => d.add_from_scratch::<T, Out>(mem, space),
            PlaneTile::Mma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => {
                panic!("PlaneTile::add_from_scratch: only a cmma tile bounces through a scratch")
            }
        }
    }

    /// Commit the plane group MMAs this tile issued since its last commit, and return their
    /// completion. Only a plane group accumulator contracts asynchronously.
    pub fn commit<T: Numeric>(&self) -> Pending<()> {
        match self {
            PlaneTile::Wgmma(d) => commit_group::<T>(d),
            PlaneTile::Cmma(_) | PlaneTile::Mma(_) | PlaneTile::Registers(_) => {
                panic!("Tile::commit: only a plane group's accumulator contracts asynchronously")
            }
        }
    }

    /// The dimensions this accumulator's rows and columns lie along: those a register block was
    /// sized against, `trailing` for any other.
    pub fn sum_dimensions(
        &self,
        #[comptime] trailing: MatrixDimensions,
    ) -> comptime_type!(MatrixDimensions) {
        match self {
            PlaneTile::Registers(block) => block.dimensions(),
            PlaneTile::Cmma(_) | PlaneTile::Mma(_) | PlaneTile::Wgmma(_) => comptime!(trailing),
        }
    }

    pub fn zero<T: Numeric>(&mut self) {
        match self {
            PlaneTile::Cmma(d) => d.zero::<T>(),
            PlaneTile::Mma(d) => d.zero::<T>(),
            PlaneTile::Registers(d) => d.zero::<T>(),
            PlaneTile::Wgmma(d) => d.zero::<T>(),
        }
    }

    pub fn init<T: Numeric>(&mut self, val: T) {
        match self {
            PlaneTile::Cmma(_) | PlaneTile::Mma(_) | PlaneTile::Wgmma(_) => {
                panic!("PlaneTile::init: a hardware mma fragment has no fill other than zero")
            }
            PlaneTile::Registers(d) => d.init::<T>(val),
        }
    }

    /// This accumulator tile, whose first cell lies at `origin` of the sum's window, with each
    /// cell under its `scales` where it is held.
    pub fn scale<T: Numeric>(
        &mut self,
        scales: &mut CellScales,
        #[comptime] origin: (usize, usize),
    ) {
        match self {
            PlaneTile::Cmma(d) => d.scale::<T>(scales, origin),
            PlaneTile::Mma(d) => d.scale::<T>(scales, origin),
            PlaneTile::Registers(d) => d.scale::<T>(scales, origin),
            PlaneTile::Wgmma(_) => panic!(
                "PlaneTile::scale: a plane group accumulator is written by the MMAs in flight, and \
                 scaled only once they are done, at its drain"
            ),
        }
    }

    /// Load this fragment, an `A` held across its sum's products, from `src`'s window, cast as it
    /// loads ([`MmaData::load_cast_window`]).
    pub fn load_cast_window<T: Numeric, R: Numeric>(&mut self, src: &Tile) {
        match self {
            PlaneTile::Mma(fragment) => fragment.load_cast_window::<T, R>(src),
            PlaneTile::Cmma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => {
                panic!("PlaneTile::load_cast_window: only a manual-mma fragment is held cast")
            }
        }
    }

    /// Fill this fragment from a memory `src`, a manual-mma one deeper than its instruction as
    /// `load` says. A cmma fragment steps its rows along `row`, a position in `src`'s space read
    /// off the window of its whole grid: under a contraction of several dimensions, the fragment's
    /// own window does not tell its rows from its columns.
    pub fn load_window<T: Numeric>(
        &mut self,
        src: &Tile,
        #[comptime] load: DeepLoad,
        #[comptime] row: usize,
    ) {
        match self {
            PlaneTile::Cmma(d) => load_cmma_window::<T>(d, src, row),
            PlaneTile::Mma(d) => d.load_window::<T>(src, load),
            PlaneTile::Registers(_) => {
                panic!("PlaneTile::load_window: a register accumulator is not a fill sink")
            }
            PlaneTile::Wgmma(_) => {
                panic!("PlaneTile::load_window: a plane group accumulator is not a fill sink")
            }
        }
    }

    /// Store this tile into `mem`; `space` is the sink window's.
    pub fn store_window<T: Numeric>(&self, mem: &mut Memory, #[comptime] space: &Space) {
        match self {
            PlaneTile::Cmma(d) => d.drain_window::<T>(mem, space),
            PlaneTile::Mma(d) => d.store_window::<T>(mem, space),
            // Same-type store; the block drains through `store_cast_window`.
            PlaneTile::Registers(d) => d.store_cast_window::<T, T>(mem, space),
            PlaneTile::Wgmma(d) => d.store_cast_window::<T, T>(mem, space),
        }
    }

    /// Store this tile into `mem`, casting; `space` is the sink window's.
    pub fn store_cast_window<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        match self {
            PlaneTile::Cmma(d) => d.drain_cast_window::<T, Out>(mem, space),
            PlaneTile::Mma(d) => d.store_cast_window::<T, Out>(mem, space),
            PlaneTile::Registers(d) => d.store_cast_window::<T, Out>(mem, space),
            PlaneTile::Wgmma(d) => d.store_cast_window::<T, Out>(mem, space),
        }
    }

    /// This tile's slices along its columns: a register block's, or one fragment's.
    pub fn slices(&self) -> DimensionSlicesKind {
        match self {
            PlaneTile::Registers(block) => register_slices(block),
            PlaneTile::Cmma(_) | PlaneTile::Mma(_) => {
                DimensionSlicesKind::new_Fragment(self.clone())
            }
            PlaneTile::Wgmma(_) => panic!(
                "Tile::along: a plane group accumulator's slices are not read in place; drain it \
                 first"
            ),
        }
    }

    /// This tile's manual-mma fragment, whose cells are read where its units hold them. A cmma
    /// fragment's cells lie where the instruction keeps them, unknown to the program, and are
    /// read after draining it into its plane's window.
    pub fn manual_fragment(&self) -> MmaData {
        match self {
            PlaneTile::Mma(fragment) => fragment.clone(),
            PlaneTile::Cmma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => panic!(
                "PlaneTile: a cmma fragment's slices are read after draining it into its plane's \
                 window; a manual-mma fragment's are read in place"
            ),
        }
    }
}

/// A homogeneous grid of cmma fragments and how much of it the plane's scratch holds.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
struct CmmaGrid {
    /// The grid's fragments, row-major, read by position.
    pub frags: Sequence<CmmaData>,
    /// How much of this grid the scratch holds.
    #[cube(comptime)]
    pub held: Scratch,
}

/// The homogeneous tiles a [`PlanePartition`] owns, row-major; a plane group MMA holds its one
/// accumulator directly.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
#[allow(dead_code)] // Built through the derived `new_*` expand constructors.
enum PlaneTiles {
    Cmma(CmmaGrid),
    /// Manual-mma fragments, row-major, read by position.
    Mma(Sequence<MmaData>),
    /// Register blocks, row-major, read by position.
    Registers(Sequence<RegisterData>),
    /// A plane group's single MMA accumulator.
    Wgmma(WgmmaData),
}

/// The `m_tiles × n_tiles` grid of homogeneous plane tiles one plane owns, row-major: or one plane
/// group, for a plane group MMA, whose grid is its one accumulator.
/// `Clone` duplicates the handles, not the tiles.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct PlanePartition {
    /// The grid's tiles, row-major, one kind per partition.
    tiles: PlaneTiles,
    #[cube(comptime)]
    m_tiles: usize,
    #[cube(comptime)]
    n_tiles: usize,
    /// One tile's edges along the window's trailing two dimensions.
    #[cube(comptime)]
    rows: usize,
    #[cube(comptime)]
    cols: usize,
}

#[cube]
impl PlanePartition {
    /// The instruction this grid contracts through where it holds several fragments; `None` where
    /// it holds one.
    pub fn grid(&self) -> comptime_type!(Option<Instruction>) {
        let several = comptime!(self.m_tiles * self.n_tiles > 1);
        match &self.tiles {
            PlaneTiles::Cmma(_) => comptime!(grid_of_several(several, Instruction::Cmma)),
            PlaneTiles::Mma(frags) => mma_grid(frags, several),
            PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => comptime!(None),
        }
    }

    /// Whether this grid's tiles are backed by a scratch, the one form that drains through one.
    pub fn takes_scratch(&self) -> comptime_type!(bool) {
        match &self.tiles {
            PlaneTiles::Cmma(_) => comptime!(true),
            PlaneTiles::Mma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => {
                comptime!(false)
            }
        }
    }

    /// Whether this grid contracts through the device's manual MMA.
    pub fn contracts_through_mma(&self) -> comptime_type!(bool) {
        match &self.tiles {
            PlaneTiles::Mma(_) => comptime!(true),
            PlaneTiles::Cmma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => {
                comptime!(false)
            }
        }
    }

    /// Whether this grid contracts through the block-scaled instruction, which reads its factors'
    /// packed codes as they are stored.
    pub fn reads_codes_as_stored(&self) -> comptime_type!(bool) {
        match &self.tiles {
            PlaneTiles::Mma(frags) => mma_reads_codes_as_stored(frags.index(0usize)),
            PlaneTiles::Cmma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => {
                comptime!(false)
            }
        }
    }

    /// The semiring this grid contracts under: a hardware instruction runs the sum of products
    /// alone, a register block the one it was opened with.
    pub fn semiring(&self) -> comptime_type!(Semiring) {
        match &self.tiles {
            PlaneTiles::Cmma(_) | PlaneTiles::Mma(_) | PlaneTiles::Wgmma(_) => {
                comptime!(Semiring::SumProd)
            }
            PlaneTiles::Registers(blocks) => register_semiring(blocks.index(0usize)),
        }
    }

    /// Whether a contraction rereading this grid as its `A` reads its columns in another order
    /// than they lie ([`MmaData::reorders_as_a`]).
    pub fn reorders_as_a<E: Numeric>(&self) -> comptime_type!(bool) {
        match &self.tiles {
            PlaneTiles::Mma(frags) => mma_reorders_as_a::<E>(frags.index(0usize)),
            PlaneTiles::Cmma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => {
                comptime!(false)
            }
        }
    }

    /// A grid of manual-mma operand fragments in role `ident`, `tiles` along its rows and columns,
    /// each `edges` along the window's trailing two dimensions.
    pub fn mma_operands<T: Numeric>(
        #[comptime] ident: MatrixIdent,
        #[comptime] spec: MmaFragmentSpec,
        #[comptime] tiles: (usize, usize),
        #[comptime] edges: (usize, usize),
    ) -> PlanePartition {
        PlanePartition {
            tiles: mma_operand_tiles::<T>(ident, spec, tiles.0 * tiles.1),
            m_tiles: tiles.0,
            n_tiles: tiles.1,
            rows: edges.0,
            cols: edges.1,
        }
    }

    /// This cmma grid with each fragment backed by its slot in `shared` (from `plane_start`,
    /// `cells` per slot), which holds `held` of the grid.
    pub fn with_scratch<T: Numeric>(
        &self,
        shared: Shared<[T]>,
        plane_start: usize,
        #[comptime] cells: usize,
        #[comptime] held: Scratch,
    ) -> PlanePartition {
        match &self.tiles {
            PlaneTiles::Cmma(grid) => {
                self.cmma_with_scratch(&grid.frags, shared, plane_start, cells, held)
            }
            PlaneTiles::Mma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => {
                panic!("PlanePartition::with_scratch: only a cmma grid bounces through a scratch")
            }
        }
    }

    /// One fragment's `(m, n)` shape; only a cmma grid carries it.
    pub fn cmma_shape(&self) -> comptime_type!((usize, usize)) {
        match &self.tiles {
            PlaneTiles::Cmma(grid) => grid.frags.index(0usize).shape(),
            PlaneTiles::Mma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => {
                panic!("PlanePartition::cmma_shape: only a cmma grid states its fragment shape")
            }
        }
    }

    /// This manual-mma grid's fragments, row-major.
    pub fn mma_fragments(&self) -> &Sequence<MmaData> {
        match &self.tiles {
            PlaneTiles::Mma(frags) => frags,
            PlaneTiles::Cmma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => panic!(
                "PlanePartition::mma_fragments: only a manual-mma grid holds manual-mma fragments"
            ),
        }
    }

    /// The instruction each of the grid's tiles contracts through.
    pub fn fragment_instruction(&self) -> comptime_type!(Instruction) {
        match &self.tiles {
            PlaneTiles::Cmma(_) => comptime!(Instruction::Cmma),
            PlaneTiles::Mma(frags) => frags.index(0usize).instruction(),
            PlaneTiles::Registers(blocks) => register_instruction(blocks.index(0usize)),
            PlaneTiles::Wgmma(_) => comptime!(Instruction::Wgmma),
        }
    }

    /// The grid's `(m_tiles, n_tiles)`.
    pub fn tiles(&self) -> comptime_type!((usize, usize)) {
        comptime!((self.m_tiles, self.n_tiles))
    }

    /// One tile's edges along the window's trailing two dimensions.
    pub fn edges(&self) -> comptime_type!((usize, usize)) {
        comptime!((self.rows, self.cols))
    }

    /// How much of this grid the scratch holds.
    pub fn held(&self) -> comptime_type!(Scratch) {
        match &self.tiles {
            PlaneTiles::Cmma(grid) => comptime!(grid.held),
            PlaneTiles::Mma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => {
                comptime!(Scratch::None)
            }
        }
    }

    /// The `(mi, ni)` tile (a handle clone); comptime indices only.
    pub fn at(&self, #[comptime] mi: usize, #[comptime] ni: usize) -> PlaneTile {
        comptime!(assert!(
            mi < self.m_tiles && ni < self.n_tiles,
            "PlanePartition::at: ({mi}, {ni}) out of bounds for {} x {}",
            self.m_tiles,
            self.n_tiles
        ));
        let index = comptime!(mi * self.n_tiles + ni);
        match &self.tiles {
            PlaneTiles::Cmma(grid) => PlaneTile::new_Cmma(grid.frags.index(index).clone()),
            PlaneTiles::Mma(frags) => PlaneTile::new_Mma(frags.index(index).clone()),
            PlaneTiles::Registers(blocks) => PlaneTile::new_Registers(blocks.index(index).clone()),
            PlaneTiles::Wgmma(acc) => PlaneTile::new_Wgmma(acc.clone()),
        }
    }

    /// The one fragment of a `1 × 1` partition.
    pub fn fragment(&self) -> PlaneTile {
        comptime!(assert!(
            self.m_tiles == 1 && self.n_tiles == 1,
            "PlanePartition::fragment: {} x {} fragments are stored one at a time; walk the \
             cells and copy each `acc.at(&cell)`",
            self.m_tiles,
            self.n_tiles
        ));
        self.at(0usize, 0usize)
    }

    /// The `sub_m × sub_n` block of fragments `step` selects, or one fragment if `1 × 1`.
    /// A level that cuts the partition must be walked with comptime coordinates.
    pub fn at_step(&self, step: &Step, #[comptime] space: &Space) -> TileKind {
        let edges = self.step_edges(space);
        let a0 = comptime!(space.dimension_at(edges.row_split));
        let a1 = comptime!(space.dimension_at(edges.col_split));
        // A single-tile dimension is the constant `0`; a `Dynamic` dimension stays runtime
        // (`None`).
        let mi = constant_coord(step, space, a0);
        let ni = constant_coord(step, space, a1);
        match comptime!(mi.zip(ni)) {
            Some((c0, c1)) => self.block_at(step, space, a0, a1, c0, c1),
            None => self.uncut(step, space),
        }
    }

    /// The `(row_origin, col_origin)` in `space` of the fragment `step` selects.
    pub(crate) fn cell_origin(
        &self,
        step: &Step,
        #[comptime] space: &Space,
    ) -> comptime_type!((usize, usize)) {
        let edges = self.step_edges(space);
        let a0 = comptime!(space.dimension_at(edges.row_split));
        let a1 = comptime!(space.dimension_at(edges.col_split));
        let mi = constant_coord(step, space, a0);
        let ni = constant_coord(step, space, a1);
        comptime!({
            let mi =
                mi.expect("a fragment grid cell should have a constant row coordinate") as usize;
            let ni =
                ni.expect("a fragment grid cell should have a constant col coordinate") as usize;
            (mi * self.rows, ni * self.cols)
        })
    }

    /// This grid with each cell cast to `E`, fragment for fragment ([`MmaData::cast`]).
    pub fn cast<T: Numeric, E: Numeric>(&self) -> PlanePartition {
        match &self.tiles {
            PlaneTiles::Mma(frags) => self.cast_mma::<T, E>(frags),
            PlaneTiles::Cmma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => panic!(
                "Tile::cast: a manual-mma accumulator is cast in its registers; a cmma fragment, \
                 a register block or a plane group accumulator is cast as it drains"
            ),
        }
    }

    /// `self[i, :] *= factors[i]` for every slice `i` along the grid's columns, counted down the
    /// whole grid. Each tile is scaled where it is held, unless a cmma scratch holds every
    /// fragment of the grid at once: then the plane spills them all, meets once, scales, meets
    /// once, and reloads them all.
    pub fn mul_along<T: Numeric>(&self, factors: &Array<T>) {
        match &self.tiles {
            PlaneTiles::Cmma(grid) => self.mul_cmma_along(grid, factors),
            PlaneTiles::Mma(frags) => self.mul_mma_along(frags, factors),
            PlaneTiles::Registers(blocks) => self.mul_registers_along(blocks, factors),
            PlaneTiles::Wgmma(_) => panic!(
                "PlaneTile::mul_along: a plane group accumulator is written by the MMAs in flight, \
                 and scaled only once they are done, at its drain"
            ),
        }
    }

    /// `self[i, :] *= factors[i]` for every row `i` of the whole grid, `factors` holding every row
    /// in every unit: a grid of manual-mma accumulators picks each unit's rows once for every row
    /// of tiles ([`MmaData::held_rows`]); any other indexes every row, as
    /// [`mul_along`](Self::mul_along) does.
    pub fn mul_every_row<T: Numeric>(&self, factors: &Array<T>) {
        match &self.tiles {
            PlaneTiles::Mma(frags) => self.mul_mma_every_row(frags, factors),
            PlaneTiles::Cmma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => {
                self.mul_along(factors)
            }
        }
    }

    /// An uninitialized plane-resident accumulator partition mirroring the grid of `place`, each
    /// tile held as `spec` says.
    pub fn mirror<T: Numeric>(
        #[comptime] place: &Placement,
        #[comptime] dimensions: MatrixDimensions,
        #[comptime] grid: GridShape,
        #[comptime] spec: AccumulatorSpec,
    ) -> Tile {
        let (m_tiles, n_tiles) = grid.tiles;
        let MmaShape { m, n, .. } = grid.shape;
        let count = m_tiles * n_tiles;
        let tiles = match spec.form {
            Instruction::Cmma => cmma_acc_tiles::<T>(grid.shape, count),
            Instruction::Mma { io, operands } => {
                mma_acc_tiles::<T>(grid.shape, io, operands, count)
            }
            Instruction::Registers { config } => {
                register_acc_tiles::<T>(m, n, dimensions, spec, config, count)
            }
            Instruction::Wgmma => wgmma_acc_tile::<T>(m, n, dimensions, count),
        };
        // A `Dynamic` extent here is never read; fragments were sized from the statement.
        Tile::from_parts(
            TileKind::new_PlanePartition(PlanePartition {
                tiles,
                m_tiles,
                n_tiles,
                rows: m,
                cols: n,
            }),
            Factor::none(),
            place.clone(),
            elem_type_of::<T>(),
        )
    }

    /// This region of an operand, in the form `instruction` reads it: as it is where it already
    /// holds fragments or the form is a register block, else loaded into fragments contracting
    /// into `acc`, manual-mma ones deeper than their instruction as `load` says.
    pub fn operand<T: Numeric>(
        src: &Tile,
        acc: &Tile,
        #[comptime] instruction: Instruction,
        #[comptime] load: DeepLoad,
    ) -> Tile {
        match &src.kind() {
            TileKind::PlaneTile(_) | TileKind::PlanePartition(_) => src.clone(),
            TileKind::Memory(_)
            | TileKind::TmaGmem(_)
            | TileKind::Procedural(_)
            | TileKind::Lines(_) => match instruction {
                // A plane group MMA reads the window itself, through a descriptor.
                Instruction::Registers { .. } | Instruction::Wgmma => src.clone(),
                Instruction::Cmma | Instruction::Mma { .. } => {
                    PlanePartition::fragments_in::<T>(src, acc, instruction, load)
                }
            },
        }
    }

    /// [`fill_from`](Self::fill_from) with every cell cast from `R`, the element `src` serves, one
    /// `A` fragment at a time ([`MmaData::load_cast_window`]).
    pub fn fill_cast_from<T: Numeric, R: Numeric>(&self, src: &Tile) {
        match &self.tiles {
            PlaneTiles::Mma(frags) => self.fill_mma_cast_from::<T, R>(frags, src),
            PlaneTiles::Cmma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => {
                panic!("PlaneTile::load_cast_window: only a manual-mma fragment is held cast")
            }
        }
    }

    /// Fill each tile from its window of `src`, in row-major order, manual-mma tiles deeper than
    /// their instruction as `load` says. Manual-mma tiles that load beside a neighbour
    /// ([`MmaData::pairs_from`]) load two at a time, along the grid's columns where they come
    /// in pairs, its rows otherwise, out of windows of two tiles each.
    pub fn fill_from<T: Numeric>(&self, src: &Tile, #[comptime] load: DeepLoad) {
        let level = comptime!(fragment_level(
            &src.placement().space,
            (self.rows, self.cols),
            (self.m_tiles, self.n_tiles)
        ));
        let edges = comptime!(grid_dimensions(
            &src.placement().space,
            (self.rows, self.cols),
            (self.m_tiles, self.n_tiles)
        ));
        match &self.tiles {
            PlaneTiles::Mma(frags) => self.fill_mma_from::<T>(frags, src, load, &level, edges),
            PlaneTiles::Cmma(grid) => self.fill_cmma_from::<T>(&grid.frags, src, &level, edges),
            PlaneTiles::Registers(_) => {
                panic!("PlaneTile::load_window: a register accumulator is not a fill sink")
            }
            PlaneTiles::Wgmma(_) => {
                panic!("PlaneTile::load_window: a plane group accumulator is not a fill sink")
            }
        }
    }

    /// Zero every tile.
    pub fn zero<T: Numeric>(&self) {
        let count = comptime!(self.m_tiles * self.n_tiles);
        match &self.tiles {
            PlaneTiles::Cmma(grid) => zero_cmma::<T>(&grid.frags, count),
            PlaneTiles::Mma(frags) => zero_mma::<T>(frags, count),
            PlaneTiles::Registers(blocks) => zero_registers::<T>(blocks, count),
            PlaneTiles::Wgmma(acc) => zero_wgmma::<T>(acc),
        }
    }

    /// Initialize every tile with `val`.
    pub fn init<T: Numeric>(&self, val: T) {
        let count = comptime!(self.m_tiles * self.n_tiles);
        match &self.tiles {
            PlaneTiles::Registers(blocks) => init_registers::<T>(blocks, count, val),
            PlaneTiles::Cmma(_) | PlaneTiles::Mma(_) | PlaneTiles::Wgmma(_) => {
                panic!("PlaneTile::init: a hardware mma fragment has no fill other than zero")
            }
        }
    }

    /// This grid with each cell under its `scales` where it is held.
    pub fn scale<T: Numeric>(&self, scales: &mut CellScales) {
        match &self.tiles {
            PlaneTiles::Cmma(grid) => self.scale_cmma::<T>(&grid.frags, scales),
            PlaneTiles::Mma(frags) => self.scale_mma::<T>(frags, scales),
            PlaneTiles::Registers(blocks) => self.scale_registers::<T>(blocks, scales),
            PlaneTiles::Wgmma(_) => panic!(
                "PlaneTile::scale: a plane group accumulator is written by the MMAs in flight, and \
                 scaled only once they are done, at its drain"
            ),
        }
    }

    /// This grid's slices along its columns: a unit's register block where the grid is one, the
    /// fragments otherwise.
    pub fn slices(&self) -> DimensionSlicesKind {
        match &self.tiles {
            PlaneTiles::Registers(blocks) => self.block_slices(blocks.index(0usize)),
            PlaneTiles::Cmma(_) | PlaneTiles::Mma(_) => {
                DimensionSlicesKind::new_Fragments(self.clone())
            }
            PlaneTiles::Wgmma(_) => panic!(
                "Tile::along: a plane group accumulator's slices are not read in place; drain it \
                 first"
            ),
        }
    }

    /// `self[r, c] = self[r, c] · scale + bias[r, c]` over every fragment, `bias` read at each
    /// cell's coordinates in the window over `space`.
    pub fn scale_add_along<E: Float>(
        &self,
        scale: E,
        bias: &Procedural,
        #[comptime] space: &Space,
    ) {
        let frags = self.manual_fragments();
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                let mut fragment = frags.index(comptime!(mi * self.n_tiles + ni)).clone();
                fragment.scale_add_along::<E>(
                    scale,
                    bias,
                    space,
                    comptime!((mi * self.rows, ni * self.cols)),
                );
            }
        }
    }

    /// [`MmaData::mul_exp_along`] over every fragment, each at its place in the grid.
    pub fn mul_exp_along<E: Float>(&self, bias: &Procedural, #[comptime] space: &Space) {
        let frags = self.manual_fragments();
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                let mut fragment = frags.index(comptime!(mi * self.n_tiles + ni)).clone();
                fragment.mul_exp_along::<E>(
                    bias,
                    space,
                    comptime!((mi * self.rows, ni * self.cols)),
                );
            }
        }
    }

    /// Each row's max, starting from `seed`'s: every fragment's cells on it, then the units'.
    pub fn maxima_along<E: Float>(&self, seed: &Array<E>) -> Array<E> {
        let frags = self.manual_fragments();
        let rows = frags.index(0usize).rows_per_unit::<E>();
        let mut maxima = Array::<E>::new(comptime!(self.m_tiles * rows));
        #[unroll]
        for i in 0..comptime!(self.m_tiles * rows) {
            maxima[i] = seed[i];
        }
        self.reduce_along(frags, &mut maxima, Monoid::Max);
        maxima
    }

    /// Each row's sum: every fragment's cells on it, then the units'.
    pub fn sums_along<E: Float>(&self) -> Array<E> {
        let frags = self.manual_fragments();
        let rows = frags.index(0usize).rows_per_unit::<E>();
        let mut sums = Array::<E>::new(comptime!(self.m_tiles * rows));
        #[unroll]
        for i in 0..comptime!(self.m_tiles * rows) {
            sums[i] = E::from_int(0);
        }
        self.reduce_along(frags, &mut sums, Monoid::Sum);
        sums
    }

    /// `values`, a slot for every row a unit holds cells of, written at the rows of `window`, one
    /// cell a row, each row by one unit ([`MmaData::store_along`]).
    pub fn store_along<E: Float>(&self, values: &Array<E>, window: &mut Memory) {
        let frags = self.manual_fragments();
        let rows = frags.index(0usize).rows_per_unit::<E>();
        #[unroll]
        for mi in 0..self.m_tiles {
            frags.index(comptime!(mi * self.n_tiles)).store_along::<E>(
                values,
                window,
                comptime!(mi * rows),
                comptime!(mi * self.rows),
            );
        }
    }

    /// `every`, a value for every row of the grid in every unit, cut down to a slot for every row
    /// a unit holds cells of, in the order [`store_along`](Self::store_along) writes them
    /// ([`MmaData::held_rows`]).
    pub fn held_along<E: Float>(&self, every: &Array<E>) -> Array<E> {
        let frags = self.manual_fragments();
        let rows = frags.index(0usize).rows_per_unit::<E>();
        let mut held = Array::<E>::new(comptime!(self.m_tiles * rows));
        #[unroll]
        for mi in 0..self.m_tiles {
            let picked = frags
                .index(comptime!(mi * self.n_tiles))
                .held_rows::<E>(every, comptime!(mi * self.rows));
            #[unroll]
            for i in 0..rows {
                held[comptime!(mi * rows + i)] = picked[i];
            }
        }
        held
    }

    /// [`MmaData::probabilities_along`] over every fragment, each at its place in the grid.
    pub fn probabilities_along<E: Float>(
        &self,
        scale: E,
        bias: &Procedural,
        logsumexp: &Memory,
        #[comptime] space: &Space,
        #[comptime] broadcast: Broadcast,
    ) {
        let frags = self.manual_fragments();
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                let mut fragment = frags.index(comptime!(mi * self.n_tiles + ni)).clone();
                fragment.probabilities_along::<E>(
                    scale,
                    bias,
                    logsumexp,
                    space,
                    broadcast.clone(),
                    comptime!((mi * self.rows, ni * self.cols)),
                );
            }
        }
    }

    /// [`MmaData::softmax_gradient_along`] over every fragment against the one at its place in
    /// `probabilities`, a grid laid as this one is.
    pub fn softmax_gradient_along<E: Float>(
        &self,
        probabilities: &PlanePartition,
        delta: &Memory,
        #[comptime] broadcast: Broadcast,
    ) {
        comptime!(assert!(
            self.m_tiles == probabilities.m_tiles
                && self.n_tiles == probabilities.n_tiles
                && self.rows == probabilities.rows
                && self.cols == probabilities.cols,
            "PlanePartition::softmax_gradient_along: probability grid ({}, {}) of ({}, {}) does \
             not match ({}, {}) of ({}, {})",
            probabilities.m_tiles,
            probabilities.n_tiles,
            probabilities.rows,
            probabilities.cols,
            self.m_tiles,
            self.n_tiles,
            self.rows,
            self.cols,
        ));
        let frags = self.manual_fragments();
        let probs = probabilities.manual_fragments();
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                let idx = comptime!(mi * self.n_tiles + ni);
                let mut fragment = frags.index(idx).clone();
                fragment.softmax_gradient_along::<E>(
                    probs.index(idx),
                    delta,
                    broadcast.clone(),
                    comptime!((mi * self.rows, ni * self.cols)),
                );
            }
        }
    }

    /// `self[r, c] = 2^(self[r, c] · scale − offsets[r])` over every fragment.
    pub fn exp2_scaled_minus_along<E: Float>(&self, scale: E, offsets: &Array<E>) {
        let frags = self.manual_fragments();
        let rows = frags.index(0usize).rows_per_unit::<E>();
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                let mut fragment = frags.index(comptime!(mi * self.n_tiles + ni)).clone();
                fragment.exp2_scaled_minus_along(scale, offsets, comptime!(mi * rows));
            }
        }
    }
}

#[cube]
impl PlanePartition {
    /// This grid's manual-mma fragments, whose cells are read where their units hold them. A cmma
    /// fragment's cells lie where the instruction keeps them, unknown to the program, and are
    /// read after draining it into its plane's window.
    fn manual_fragments(&self) -> &Sequence<MmaData> {
        match &self.tiles {
            PlaneTiles::Mma(frags) => frags,
            PlaneTiles::Cmma(_) | PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => panic!(
                "PlaneTile: a cmma fragment's slices are read after draining it into its plane's \
                 window; a manual-mma fragment's are read in place"
            ),
        }
    }

    /// [`with_scratch`](Self::with_scratch) over a cmma grid's fragments.
    fn cmma_with_scratch<T: Numeric>(
        &self,
        frags: &Sequence<CmmaData>,
        shared: Shared<[T]>,
        plane_start: usize,
        #[comptime] cells: usize,
        #[comptime] held: Scratch,
    ) -> PlanePartition {
        comptime!(assert!(
            held != Scratch::None,
            "PlanePartition::with_scratch: a scratch holds at least one tile"
        ));
        let tiles = comptime!(self.m_tiles * self.n_tiles);
        // Each fragment carries its own slot, so drain order doesn't matter.
        let mut backed = Sequence::<CmmaData>::new();
        #[unroll]
        for i in 0..tiles {
            let start = plane_start + (cells * held.slot_of(i, tiles));
            let slot = shared.clone().map(|s| &s[start..start + cells]);
            backed.push(frags.index(i).clone().with_scratch(slot));
        }
        PlanePartition {
            tiles: PlaneTiles::new_Cmma(CmmaGrid {
                frags: backed,
                held,
            }),
            m_tiles: comptime!(self.m_tiles),
            n_tiles: comptime!(self.n_tiles),
            rows: comptime!(self.rows),
            cols: comptime!(self.cols),
        }
    }

    /// [`cast`](Self::cast) over a manual-mma grid's fragments.
    fn cast_mma<T: Numeric, E: Numeric>(&self, frags: &Sequence<MmaData>) -> PlanePartition {
        let mut cast = Sequence::<MmaData>::new();
        #[unroll]
        for i in 0..comptime!(self.m_tiles * self.n_tiles) {
            cast.push(frags.index(i).cast::<T, E>());
        }
        PlanePartition {
            tiles: PlaneTiles::new_Mma(cast),
            m_tiles: comptime!(self.m_tiles),
            n_tiles: comptime!(self.n_tiles),
            rows: comptime!(self.rows),
            cols: comptime!(self.cols),
        }
    }

    /// The edges of this grid a step reads in `space`. A grid of instruction fragments may span a
    /// contraction over several dimensions; a register block's edges are its own, and it reads
    /// the window's trailing pair.
    fn step_edges(&self, #[comptime] space: &Space) -> comptime_type!(MatrixDimensions) {
        let fragments = self.holds_fragments();
        comptime!(if fragments {
            grid_dimensions(space, (self.rows, self.cols), (self.m_tiles, self.n_tiles))
        } else {
            MatrixDimensions::edges(space)
        })
    }

    /// Whether this grid holds instruction fragments, rather than register blocks or a plane
    /// group's accumulator.
    fn holds_fragments(&self) -> comptime_type!(bool) {
        match &self.tiles {
            PlaneTiles::Cmma(_) | PlaneTiles::Mma(_) => comptime!(true),
            PlaneTiles::Registers(_) | PlaneTiles::Wgmma(_) => comptime!(false),
        }
    }

    /// The `m_tiles × n_tiles` sub-partition at `(mi, ni)`, sharing the parent's tiles.
    fn window(
        &self,
        #[comptime] mi: usize,
        #[comptime] ni: usize,
        #[comptime] m_tiles: usize,
        #[comptime] n_tiles: usize,
    ) -> PlanePartition {
        PlanePartition {
            tiles: self.window_tiles(mi, ni, m_tiles, n_tiles),
            m_tiles,
            n_tiles,
            rows: comptime!(self.rows),
            cols: comptime!(self.cols),
        }
    }

    /// The homogeneous tiles of the `m_tiles × n_tiles` sub-partition at `(mi, ni)`.
    fn window_tiles(
        &self,
        #[comptime] mi: usize,
        #[comptime] ni: usize,
        #[comptime] m_tiles: usize,
        #[comptime] n_tiles: usize,
    ) -> PlaneTiles {
        match &self.tiles {
            PlaneTiles::Cmma(grid) => PlaneTiles::new_Cmma(CmmaGrid {
                frags: window_sequence(&grid.frags, self.n_tiles, mi, ni, m_tiles, n_tiles),
                held: comptime!(grid.held),
            }),
            PlaneTiles::Mma(frags) => PlaneTiles::new_Mma(window_sequence(
                frags,
                self.n_tiles,
                mi,
                ni,
                m_tiles,
                n_tiles,
            )),
            PlaneTiles::Registers(blocks) => PlaneTiles::new_Registers(window_sequence(
                blocks,
                self.n_tiles,
                mi,
                ni,
                m_tiles,
                n_tiles,
            )),
            PlaneTiles::Wgmma(_) => {
                panic!("PlanePartition::window: a plane group holds one accumulator")
            }
        }
    }

    /// The tile, or the block of tiles, of this grid at `step`'s compile-time coordinates
    /// `(c0, c1)` along the window's row and column dimensions `a0` and `a1`.
    #[allow(clippy::too_many_arguments)]
    fn block_at(
        &self,
        step: &Step,
        #[comptime] space: &Space,
        #[comptime] a0: Dimension,
        #[comptime] a1: Dimension,
        #[comptime] c0: u64,
        #[comptime] c1: u64,
    ) -> TileKind {
        let (sub_m, sub_n) = comptime!({
            let (cm, cn) = (step.level.tiles(space, a0), step.level.tiles(space, a1));
            assert!(
                self.m_tiles.is_multiple_of(cm) && self.n_tiles.is_multiple_of(cn),
                "Tile::at: the level's grid must divide the partition"
            );
            (self.m_tiles / cm, self.n_tiles / cn)
        });
        let mi = comptime!(c0 as usize * sub_m);
        let ni = comptime!(c1 as usize * sub_n);
        if sub_m == 1 && sub_n == 1 {
            TileKind::new_PlaneTile(self.at(mi, ni))
        } else {
            TileKind::new_PlanePartition(self.window(mi, ni, sub_m, sub_n))
        }
    }

    /// This whole grid, at a `step` whose level does not cut it.
    fn uncut(&self, step: &Step, #[comptime] space: &Space) -> TileKind {
        comptime!(assert!(
            !MatrixGrid::new(&step.level, space).cuts(),
            "Tile::at: a level that cuts a partition must be walked with compile-time \
             coordinates (an unrolled walk)"
        ));
        TileKind::new_PlanePartition(self.clone())
    }

    /// [`mul_along`](Self::mul_along) over a cmma grid.
    fn mul_cmma_along<T: Numeric>(&self, grid: &CmmaGrid, factors: &Array<T>) {
        if comptime!(grid.held == Scratch::WholeGrid) {
            self.mul_cmma_whole_grid(&grid.frags, factors);
        } else {
            self.mul_cmma_each(&grid.frags, factors);
        }
    }

    /// [`mul_along`](Self::mul_along) over a grid of cmma fragments each with a slot of its own.
    fn mul_cmma_whole_grid<T: Numeric>(&self, frags: &Sequence<CmmaData>, factors: &Array<T>) {
        #[unroll]
        for i in 0..comptime!(self.m_tiles * self.n_tiles) {
            frags.index(i).spill_to_scratch::<T>();
        }
        sync_plane();
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                frags
                    .index(comptime!(mi * self.n_tiles + ni))
                    .mul_spilled(factors, comptime!(mi * self.rows));
            }
        }
        sync_plane();
        #[unroll]
        for i in 0..comptime!(self.m_tiles * self.n_tiles) {
            frags.index(i).reload_from_scratch::<T>();
        }
        sync_plane();
    }

    /// [`mul_along`](Self::mul_along) over a cmma grid one fragment at a time.
    fn mul_cmma_each<T: Numeric>(&self, frags: &Sequence<CmmaData>, factors: &Array<T>) {
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                frags
                    .index(comptime!(mi * self.n_tiles + ni))
                    .mul_along(factors, comptime!(mi * self.rows));
            }
        }
    }

    /// [`mul_along`](Self::mul_along) over a manual-mma grid, one fragment at a time.
    fn mul_mma_along<T: Numeric>(&self, frags: &Sequence<MmaData>, factors: &Array<T>) {
        let rows = frags.index(0usize).rows_per_unit::<T>();
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                mul_fragment_along(
                    frags.index(comptime!(mi * self.n_tiles + ni)),
                    factors,
                    comptime!(mi * rows),
                );
            }
        }
    }

    /// [`mul_every_row`](Self::mul_every_row) over a manual-mma grid: accumulators pick each
    /// unit's rows once per row of tiles; any other manual-mma grid scales directly.
    fn mul_mma_every_row<T: Numeric>(&self, frags: &Sequence<MmaData>, factors: &Array<T>) {
        let is_acc = is_mma_accumulator(frags.index(0usize));
        if comptime!(is_acc) {
            self.mul_held_rows(frags, factors);
        } else {
            self.mul_mma_along(frags, factors);
        }
    }

    /// [`mul_every_row`](Self::mul_every_row) over a grid of manual-mma accumulators: the rows a
    /// unit holds are the same in every tile of a row of tiles, so they are picked once.
    fn mul_held_rows<T: Numeric>(&self, frags: &Sequence<MmaData>, factors: &Array<T>) {
        #[unroll]
        for mi in 0..self.m_tiles {
            let held = frags
                .index(comptime!(mi * self.n_tiles))
                .held_rows(factors, comptime!(mi * self.rows));
            #[unroll]
            for ni in 0..self.n_tiles {
                mul_fragment_along(
                    frags.index(comptime!(mi * self.n_tiles + ni)),
                    &held,
                    0usize,
                );
            }
        }
    }

    /// [`mul_along`](Self::mul_along) over a register-block grid, in place.
    fn mul_registers_along<T: Numeric>(&self, blocks: &Sequence<RegisterData>, factors: &Array<T>) {
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                mul_block_along(
                    blocks.index(comptime!(mi * self.n_tiles + ni)),
                    factors,
                    comptime!(mi * self.rows),
                );
            }
        }
    }

    /// [`scale`](Self::scale) over a cmma grid.
    fn scale_cmma<T: Numeric>(&self, frags: &Sequence<CmmaData>, scales: &mut CellScales) {
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                frags
                    .index(comptime!(mi * self.n_tiles + ni))
                    .scale::<T>(scales, comptime!((mi * self.rows, ni * self.cols)));
            }
        }
    }

    /// [`scale`](Self::scale) over a manual-mma grid.
    fn scale_mma<T: Numeric>(&self, frags: &Sequence<MmaData>, scales: &mut CellScales) {
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                let mut frag = frags.index(comptime!(mi * self.n_tiles + ni)).clone();
                frag.scale::<T>(scales, comptime!((mi * self.rows, ni * self.cols)));
            }
        }
    }

    /// [`scale`](Self::scale) over a register-block grid.
    fn scale_registers<T: Numeric>(
        &self,
        blocks: &Sequence<RegisterData>,
        scales: &mut CellScales,
    ) {
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                let mut block = blocks.index(comptime!(mi * self.n_tiles + ni)).clone();
                block.scale::<T>(scales, comptime!((mi * self.rows, ni * self.cols)));
            }
        }
    }

    /// Uninitialized operand fragments for one region under `out`'s contraction, at `place`, of
    /// the form `form` names. `m`/`n` are the accumulator fragment's.
    fn store<T: Numeric>(
        #[comptime] place: &Placement,
        #[comptime] form: Instruction,
        #[comptime] out: &Space,
        #[comptime] grid: (usize, usize),
        #[comptime] m: usize,
        #[comptime] n: usize,
    ) -> Tile {
        let OperandFragments {
            ident,
            layout,
            shape,
            tiles: (t0, t1),
            edges: (e0, e1),
        } = comptime!(OperandFragments::of(&place.space, out, grid, m, n));

        let count = t0 * t1;
        let tiles = match form {
            Instruction::Cmma => cmma_operand_tiles::<T>(ident, shape, layout, count),
            Instruction::Mma { io, operands } => mma_operand_tiles::<T>(
                ident,
                comptime!(MmaFragmentSpec {
                    shape,
                    layout,
                    io,
                    operands,
                }),
                count,
            ),
            Instruction::Registers { .. } => {
                panic!("PlanePartition::store: the software form stages no operand plane tile")
            }
            Instruction::Wgmma => panic!(
                "PlanePartition::store: a plane group MMA reads its operands out of shared \
                 memory, into no fragment"
            ),
        };
        Tile::from_parts(
            TileKind::new_PlanePartition(PlanePartition {
                tiles,
                m_tiles: t0,
                n_tiles: t1,
                rows: e0,
                cols: e1,
            }),
            Factor::none(),
            place.clone(),
            elem_type_of::<T>(),
        )
    }

    fn fragments_in<T: Numeric>(
        src: &Tile,
        acc: &Tile,
        #[comptime] form: Instruction,
        #[comptime] load: DeepLoad,
    ) -> Tile {
        let gathered = src.gathered();
        comptime!(assert!(
            !gathered,
            "PlanePartition::fragments: a gathered operand cannot load into fragments; stage it \
             into shared memory first"
        ));
        let (grid, m, n) = acc.fragment_grid();
        let scaled = src.quantized();
        let packing = src.packing();
        let shared = src.is_shared();
        // The operand's own depth: the extent of the dimensions the accumulator lacks.
        let k = comptime!(
            src.placement()
                .space
                .dimensions()
                .filter(|&dimension| !acc.placement().space.contains(dimension))
                .map(|dimension| src.placement().space.extent(dimension))
                .product::<usize>()
        );
        let scaled_form = comptime!(match form {
            Instruction::Mma { operands, .. } => operands.block_scaled(),
            Instruction::Cmma | Instruction::Registers { .. } | Instruction::Wgmma => None,
        });
        let block_scaled = scaled_form.is_some();
        let shape = comptime!(MmaShape::new(m, n, k));
        if block_scaled {
            assert_block_scaled_operand::<T>(src, acc, scaled_form.unwrap(), shape);
        }
        let place = comptime!(src.placement().clone());
        let mut frags = PlanePartition::store::<T>(
            &place,
            comptime!(form),
            &acc.placement().space,
            comptime!(grid),
            comptime!(m),
            comptime!(n),
        );
        let lane_runs = match form {
            Instruction::Mma { .. } => lane_run_steps::<T>(shape),
            Instruction::Cmma | Instruction::Registers { .. } | Instruction::Wgmma => {
                comptime!(1usize)
            }
        };
        // Codes one instruction deep decode in a lane run as each fragment loads, where the
        // target's run is the instruction's own order and the window admits it.
        let one_deep_run = match form {
            Instruction::Mma { .. } => {
                PlanePartition::loads_one_deep_run_in::<T>(src, acc, comptime!((grid, m, n)), load)
            }
            Instruction::Cmma | Instruction::Registers { .. } | Instruction::Wgmma => {
                comptime!(false)
            }
        };
        let fill = comptime!(FragmentFill::of(
            form,
            block_scaled || lane_runs > 1 || one_deep_run,
            scaled,
            packing,
            shared
        ));
        match fill {
            FragmentFill::EachWindow => PlanePartition::fill_each_window::<T>(&frags, src, load),
            FragmentFill::Landed => PlanePartition::fill_landed::<T>(&mut frags, src, acc),
            FragmentFill::AsItLies => frags.copy_from(src),
        }
        frags
    }

    /// [`loads_one_deep_run`] of the manual-mma fragments of `src` under `acc`'s contraction, a
    /// `grid` of `m × n` accumulator fragments.
    fn loads_one_deep_run_in<T: Numeric>(
        src: &Tile,
        acc: &Tile,
        #[comptime] grid: ((usize, usize), usize, usize),
        #[comptime] load: DeepLoad,
    ) -> comptime_type!(bool) {
        let (tiles, m, n) = grid;
        let fragments = comptime!(OperandFragments::of(
            &src.placement().space,
            &acc.placement().space,
            tiles,
            m,
            n
        ));
        loads_one_deep_run::<T>(
            src,
            fragments.ident,
            fragments.layout,
            fragments.shape,
            load,
        )
    }

    /// `src` loaded into `frags` one fragment's window at a time, nothing landing on the way.
    fn fill_each_window<T: Numeric>(frags: &Tile, src: &Tile, #[comptime] load: DeepLoad) {
        match &frags.kind() {
            TileKind::PlanePartition(partition) => partition.fill_from::<T>(src, load),
            TileKind::Memory(_)
            | TileKind::PlaneTile(_)
            | TileKind::TmaGmem(_)
            | TileKind::Procedural(_)
            | TileKind::Lines(_) => {
                panic!("PlanePartition::fragments: operand fragments are a partition")
            }
        }
    }

    /// `src` landed in its plane's window, as the direct contraction lands it, then loaded into
    /// `frags`, whose loads every unit has made once it returns.
    fn fill_landed<T: Numeric>(frags: &mut Tile, src: &Tile, acc: &Tile) {
        let side = comptime!(Side::of(&src.placement().space, &acc.placement().space));
        let landing = src.landed::<T>(side, &acc.placement().space);
        frags.copy_from(&landing);
        // The landing is this region's until every unit's load has read it.
        sync_plane();
    }

    /// [`fill_cast_from`](Self::fill_cast_from) over a manual-mma grid's fragments.
    fn fill_mma_cast_from<T: Numeric, R: Numeric>(&self, frags: &Sequence<MmaData>, src: &Tile) {
        let level = comptime!(fragment_level(
            &src.placement().space,
            (self.rows, self.cols),
            (self.m_tiles, self.n_tiles)
        ));
        let edges = comptime!(grid_dimensions(
            &src.placement().space,
            (self.rows, self.cols),
            (self.m_tiles, self.n_tiles)
        ));
        #[unroll]
        for mi in 0..comptime!(self.m_tiles) {
            #[unroll]
            for ni in 0..comptime!(self.n_tiles) {
                let window = src.at(&Region::cell(
                    comptime!(src.placement().depth),
                    &src.placement().space,
                    &level,
                    edges,
                    mi,
                    ni,
                ));
                let mut fragment = frags.index(comptime!(mi * self.n_tiles + ni)).clone();
                fragment.load_cast_window::<T, R>(&window);
            }
        }
    }

    /// `(pair_edges, pair_grid)` for loading two neighbouring fragments along `along`.
    fn pair_grid(
        &self,
        #[comptime] along: PairAxis,
    ) -> comptime_type!(((usize, usize), (usize, usize))) {
        comptime!(match along {
            PairAxis::Rows => ((2 * self.rows, self.cols), (self.m_tiles / 2, self.n_tiles)),
            PairAxis::Cols => ((self.rows, 2 * self.cols), (self.m_tiles, self.n_tiles / 2)),
        })
    }

    /// [`fill_from`](Self::fill_from) over a manual-mma grid: pairs where supported, else one
    /// fragment at a time.
    fn fill_mma_from<T: Numeric>(
        &self,
        frags: &Sequence<MmaData>,
        src: &Tile,
        #[comptime] load: DeepLoad,
        #[comptime] level: &Level,
        #[comptime] edges: MatrixDimensions,
    ) {
        let along = comptime!(match (self.m_tiles % 2, self.n_tiles % 2) {
            (_, 0) => Some(PairAxis::Cols),
            (0, _) => Some(PairAxis::Rows),
            _ => None,
        });
        let paired = match along {
            Some(dimension) => self.probe_mma_pair_from::<T>(frags, src, edges, dimension),
            None => comptime!(None),
        };
        match comptime!(paired) {
            Some((along, pairs, pair_level)) => {
                self.fill_mma_pairs_from::<T>(frags, src, along, pairs, &pair_level, edges)
            }
            None => self.fill_mma_each_from::<T>(frags, src, load, level, edges),
        }
    }

    /// Probe whether `src` supports paired `ldmatrix` loading along `dimension`, returning the
    /// pair grid and level when supported.
    fn probe_mma_pair_from<T: Numeric>(
        &self,
        frags: &Sequence<MmaData>,
        src: &Tile,
        #[comptime] edges: MatrixDimensions,
        #[comptime] dimension: PairAxis,
    ) -> comptime_type!(Option<(PairAxis, (usize, usize), Level)>) {
        let (pair, pairs) = self.pair_grid(dimension);
        let pair_level = comptime!(fragment_level(&src.placement().space, pair, pairs));
        let first = src.at(&Region::cell(
            comptime!(src.placement().depth),
            &src.placement().space,
            &pair_level,
            edges,
            0usize,
            0usize,
        ));
        let ok = frags.index(0usize).pairs_from::<T>(&first, dimension);
        comptime!(ok.then_some((dimension, pairs, pair_level)))
    }

    /// [`fill_from`](Self::fill_from) over a manual-mma grid, one tile at a time.
    fn fill_mma_each_from<T: Numeric>(
        &self,
        frags: &Sequence<MmaData>,
        src: &Tile,
        #[comptime] load: DeepLoad,
        #[comptime] level: &Level,
        #[comptime] edges: MatrixDimensions,
    ) {
        #[unroll]
        for mi in 0..comptime!(self.m_tiles) {
            #[unroll]
            for ni in 0..comptime!(self.n_tiles) {
                let mut frag = frags.index(comptime!(mi * self.n_tiles + ni)).clone();
                let window = src.at(&Region::cell(
                    comptime!(src.placement().depth),
                    &src.placement().space,
                    level,
                    edges,
                    mi,
                    ni,
                ));
                frag.load_window::<T>(&window, load);
            }
        }
    }

    /// [`fill_from`](Self::fill_from) over a manual-mma grid, two neighbours at a time along
    /// `along`.
    fn fill_mma_pairs_from<T: Numeric>(
        &self,
        frags: &Sequence<MmaData>,
        src: &Tile,
        #[comptime] along: PairAxis,
        #[comptime] pairs: (usize, usize),
        #[comptime] level: &Level,
        #[comptime] edges: MatrixDimensions,
    ) {
        #[unroll]
        for pi in 0..pairs.0 {
            #[unroll]
            for pj in 0..pairs.1 {
                let window = src.at(&Region::cell(
                    comptime!(src.placement().depth),
                    &src.placement().space,
                    level,
                    edges,
                    pi,
                    pj,
                ));
                let ((mi, ni), (mj, nj)) = comptime!(match along {
                    PairAxis::Rows => ((2 * pi, pj), (2 * pi + 1, pj)),
                    PairAxis::Cols => ((pi, 2 * pj), (pi, 2 * pj + 1)),
                });
                let mut first = frags.index(comptime!(mi * self.n_tiles + ni)).clone();
                let mut second = frags.index(comptime!(mj * self.n_tiles + nj)).clone();
                first.load_pair_window::<T>(&mut second, &window, along);
            }
        }
    }

    /// [`fill_from`](Self::fill_from) over a cmma grid, one tile at a time.
    fn fill_cmma_from<T: Numeric>(
        &self,
        frags: &Sequence<CmmaData>,
        src: &Tile,
        #[comptime] level: &Level,
        #[comptime] edges: MatrixDimensions,
    ) {
        let row = comptime!(edges.row_dimension(&src.placement().space));
        #[unroll]
        for mi in 0..comptime!(self.m_tiles) {
            #[unroll]
            for ni in 0..comptime!(self.n_tiles) {
                let mut frag = frags.index(comptime!(mi * self.n_tiles + ni)).clone();
                let window = src.at(&Region::cell(
                    comptime!(src.placement().depth),
                    &src.placement().space,
                    level,
                    edges,
                    mi,
                    ni,
                ));
                load_cmma_window::<T>(&mut frag, &window, row);
            }
        }
    }

    /// The slices of this grid's one register block.
    fn block_slices(&self, block: &RegisterData) -> DimensionSlicesKind {
        comptime!(assert!(
            self.m_tiles * self.n_tiles == 1,
            "Tile::along: a unit's slices are one register block"
        ));
        register_slices(block)
    }

    /// `slots` combined under `monoid` with every fragment's cells on each row, the unit's own
    /// first and then across the units that share the row: one exchange a row, however many
    /// fragments it spans.
    fn reduce_along<E: Float>(
        &self,
        frags: &Sequence<MmaData>,
        slots: &mut Array<E>,
        #[comptime] monoid: Monoid,
    ) {
        let rows = frags.index(0usize).rows_per_unit::<E>();
        #[unroll]
        for mi in 0..self.m_tiles {
            #[unroll]
            for ni in 0..self.n_tiles {
                frags
                    .index(comptime!(mi * self.n_tiles + ni))
                    .reduce_own_cells(slots, comptime!(mi * rows), monoid);
            }
            frags
                .index(comptime!(mi * self.n_tiles))
                .reduce_across_units(slots, comptime!(mi * rows), monoid);
        }
    }
}

/// Whether `data` is a manual-mma accumulator whose columns reorder when reread as `A`.
#[cube]
fn mma_reorders_as_a<E: Numeric>(data: &MmaData) -> comptime_type!(bool) {
    match data.fragment() {
        MmaFragment::Acc(_) => data.reorders_as_a::<E>(),
        MmaFragment::Lhs(_)
        | MmaFragment::Rhs(_)
        | MmaFragment::LhsBlockScaled(..)
        | MmaFragment::RhsBlockScaled(..) => comptime!(false),
    }
}

/// Whether `data` is a manual-mma accumulator.
#[cube]
fn is_mma_accumulator(data: &MmaData) -> comptime_type!(bool) {
    match data.fragment() {
        MmaFragment::Acc(_) => comptime!(true),
        MmaFragment::Lhs(_)
        | MmaFragment::Rhs(_)
        | MmaFragment::LhsBlockScaled(..)
        | MmaFragment::RhsBlockScaled(..) => comptime!(false),
    }
}

/// [`PlanePartition::grid`] of a manual-mma grid.
#[cube]
fn mma_grid(
    frags: &Sequence<MmaData>,
    #[comptime] several: bool,
) -> comptime_type!(Option<Instruction>) {
    let instruction = frags.index(0usize).instruction();
    comptime!(grid_of_several(several, instruction))
}

/// Whether `data` contracts through the block-scaled instruction.
#[cube]
fn mma_reads_codes_as_stored(data: &MmaData) -> comptime_type!(bool) {
    comptime!(data.operands().block_scaled().is_some())
}

/// The semiring a register block contracts under.
#[cube]
fn register_semiring(block: &RegisterData) -> comptime_type!(Semiring) {
    comptime!(block.accumulation().semiring("PlaneTile::mma"))
}

/// [`PlanePartition::fragment_instruction`] of a register-block grid.
#[cube]
fn register_instruction(block: &RegisterData) -> comptime_type!(Instruction) {
    comptime!(Instruction::Registers {
        config: block.config()
    })
}

/// Load a cmma fragment from a memory window `src`, stepping rows along `row`.
#[cube]
fn load_cmma_window<T: Numeric>(d: &mut CmmaData, src: &Tile, #[comptime] row: usize) {
    match &src.kind() {
        TileKind::Memory(m) => d.load_window::<T>(m, &src.placement().space, row),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("PlaneTile::load_window: a cmma fragment loads from memory")
        }
    }
}

/// Allocate `count` uninitialized cmma accumulator fragments of `shape`.
#[cube]
fn cmma_acc_tiles<T: Numeric>(#[comptime] shape: MmaShape, #[comptime] count: usize) -> PlaneTiles {
    let mut frags = Sequence::<CmmaData>::new();
    #[unroll]
    for _i in 0..count {
        frags.push(CmmaData::alloc::<T>(
            MatrixIdent::Accumulator,
            shape,
            MatrixLayout::RowMajor,
        ));
    }
    PlaneTiles::new_Cmma(CmmaGrid {
        frags,
        held: Scratch::None,
    })
}

/// Allocate `count` uninitialized manual-mma accumulator fragments of `shape`.
#[cube]
fn mma_acc_tiles<T: Numeric>(
    #[comptime] shape: MmaShape,
    #[comptime] io: crate::ops::matmul::mma_io::MmaIo,
    #[comptime] operands: crate::ops::matmul::instruction::MmaOperands,
    #[comptime] count: usize,
) -> PlaneTiles {
    let spec = comptime!(MmaFragmentSpec {
        shape,
        layout: MatrixLayout::RowMajor,
        io,
        operands,
    });
    let mut frags = Sequence::<MmaData>::new();
    #[unroll]
    for _i in 0..count {
        frags.push(MmaData::acc::<T>(spec));
    }
    PlaneTiles::new_Mma(frags)
}

/// Allocate `count` uninitialized register-block accumulators.
#[cube]
fn register_acc_tiles<T: Numeric>(
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] spec: AccumulatorSpec,
    #[comptime] config: crate::ops::matmul::software_matmul::SoftwareMatmul,
    #[comptime] count: usize,
) -> PlaneTiles {
    let cells = spec
        .register_cells
        .expect("PlanePartition::mirror: a register block's spec should state its cells' shape");
    let mut blocks = Sequence::<RegisterData>::new();
    #[unroll]
    for _i in 0..count {
        blocks.push(RegisterData::alloc::<T>(
            m,
            n,
            dimensions,
            cells.vector_size,
            cells.contracted_per_step,
            config,
            spec.accumulation,
        ));
    }
    PlaneTiles::new_Registers(blocks)
}

/// Allocate the single plane-group MMA accumulator; a plane group holds one accumulator.
#[cube]
fn wgmma_acc_tile<T: Numeric>(
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] count: usize,
) -> PlaneTiles {
    comptime!(assert!(
        count == 1,
        "PlanePartition: a plane group holds one accumulator"
    ));
    PlaneTiles::new_Wgmma(WgmmaData::new::<T>(m, n, dimensions))
}

/// Allocate `count` uninitialized cmma operand fragments.
#[cube]
fn cmma_operand_tiles<T: Numeric>(
    #[comptime] ident: MatrixIdent,
    #[comptime] shape: MmaShape,
    #[comptime] layout: MatrixLayout,
    #[comptime] count: usize,
) -> PlaneTiles {
    let mut frags = Sequence::<CmmaData>::new();
    #[unroll]
    for _i in 0..count {
        frags.push(CmmaData::alloc::<T>(ident, shape, layout));
    }
    PlaneTiles::new_Cmma(CmmaGrid {
        frags,
        held: Scratch::None,
    })
}

/// Allocate `count` uninitialized manual-mma operand fragments.
#[cube]
fn mma_operand_tiles<T: Numeric>(
    #[comptime] ident: MatrixIdent,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] count: usize,
) -> PlaneTiles {
    let mut frags = Sequence::<MmaData>::new();
    #[unroll]
    for _i in 0..count {
        frags.push(MmaData::operand::<T>(ident, spec));
    }
    PlaneTiles::new_Mma(frags)
}

#[cube]
fn zero_cmma<T: Numeric>(frags: &Sequence<CmmaData>, #[comptime] count: usize) {
    #[unroll]
    for i in 0..count {
        let mut frag = frags.index(i).clone();
        frag.zero::<T>();
    }
}

#[cube]
fn zero_mma<T: Numeric>(frags: &Sequence<MmaData>, #[comptime] count: usize) {
    #[unroll]
    for i in 0..count {
        let mut frag = frags.index(i).clone();
        frag.zero::<T>();
    }
}

#[cube]
fn zero_registers<T: Numeric>(blocks: &Sequence<RegisterData>, #[comptime] count: usize) {
    #[unroll]
    for i in 0..count {
        let mut block = blocks.index(i).clone();
        block.zero::<T>();
    }
}

#[cube]
fn zero_wgmma<T: Numeric>(acc: &WgmmaData) {
    let mut acc = acc.clone();
    acc.zero::<T>();
}

/// The row-major `m_tiles × n_tiles` sub-sequence of `seq` (stride `stride`) starting at `(mi, ni)`.
#[cube]
fn window_sequence<T: Clone + CubeType<ExpandType: Clone>>(
    seq: &Sequence<T>,
    #[comptime] stride: usize,
    #[comptime] mi: usize,
    #[comptime] ni: usize,
    #[comptime] m_tiles: usize,
    #[comptime] n_tiles: usize,
) -> Sequence<T> {
    let mut sub = Sequence::<T>::new();
    #[unroll]
    for i in 0..m_tiles {
        #[unroll]
        for j in 0..n_tiles {
            let idx = (mi + i) * stride + (ni + j);
            sub.push(seq.index(idx).clone());
        }
    }
    sub
}

#[cube]
fn init_registers<T: Numeric>(blocks: &Sequence<RegisterData>, #[comptime] count: usize, val: T) {
    #[unroll]
    for i in 0..count {
        let mut block = blocks.index(i).clone();
        block.init::<T>(val);
    }
}

/// The slices of a unit's register `block` along its columns.
#[cube]
fn register_slices(block: &RegisterData) -> DimensionSlicesKind {
    comptime!(assert_whole_cells(
        block.contracted_per_step(),
        block.vector_size(),
        "Tile::along"
    ));
    DimensionSlicesKind::new_Registers(block.clone())
}

/// [`PlaneTile::mul_along`] of a register block, in place.
#[cube]
fn mul_block_along<T: Numeric>(block: &RegisterData, factors: &Array<T>, #[comptime] first: usize) {
    let mut block = block.clone();
    block.mul_along(factors, first);
}

/// [`PlaneTile::mul_along`] of a manual-mma fragment, in place.
#[cube]
fn mul_fragment_along<T: Numeric>(
    fragment: &MmaData,
    factors: &Array<T>,
    #[comptime] first: usize,
) {
    let mut fragment = fragment.clone();
    fragment.mul_along(factors, first);
}

/// [`PlaneTile::commit`] of a plane group accumulator.
#[cube]
fn commit_group<T: Numeric>(accumulator: &WgmmaData) -> Pending<()> {
    let mut accumulator = accumulator.clone();
    accumulator.commit::<T>()
}

/// `step`'s coordinate along `dimension` where it is known at expansion: `0` where its level holds
/// one tile along it.
#[cube]
fn constant_coord(
    step: &Step,
    #[comptime] space: &Space,
    #[comptime] dimension: Dimension,
) -> comptime_type!(Option<u64>) {
    if comptime!(step.level.tiles_const(space, dimension) == Some(1)) {
        comptime!(Some(0u64))
    } else {
        step.coord(dimension).constant()
    }
}

/// [`assert_block_scaled`] of `src`, an operand contracting into `acc` through `form`'s
/// instruction of `shape`.
#[cube]
fn assert_block_scaled_operand<T: Numeric>(
    src: &Tile,
    acc: &Tile,
    #[comptime] form: BlockScaledOperands,
    #[comptime] shape: MmaShape,
) {
    let ident = comptime!(
        match Side::of(&src.placement().space, &acc.placement().space) {
            Side::Lhs => MatrixIdent::A,
            Side::Rhs => MatrixIdent::B,
        }
    );
    assert_block_scaled::<T>(src, form, ident, shape);
}

/// The role and tile count of an operand of [`PlanePartition::store`] whose free dimension is
/// `free`: an `A`, `grid.0` tiles along `out`'s rows, where `free` is those rows.
fn operand_role(
    free: Dimension,
    out: &Space,
    out_edges: MatrixDimensions,
    grid: (usize, usize),
) -> (MatrixIdent, usize) {
    if free == out.dimension_at(out_edges.row_split) {
        (MatrixIdent::A, grid.0)
    } else {
        columns_operand(free, out, out_edges, grid.1)
    }
}

/// A pair along an operand window's two matrix dimensions: `along_free` first where the free
/// dimension leads the window, `other` first otherwise.
fn free_first(free_leads: bool, along_free: usize, other: usize) -> (usize, usize) {
    if free_leads {
        (along_free, other)
    } else {
        (other, along_free)
    }
}

/// The edge of an operand window's contraction: of the group its leading matrix dimension heads
/// where the contracted dimension leads, of the trailing group otherwise.
fn contraction_edge(edges: MatrixDimensions, window: &Space, contracted_leads: bool) -> usize {
    if contracted_leads {
        edges.rows(window)
    } else {
        edges.cols(window)
    }
}

/// How an operand's fragments load: row-major where its window lists its role's dimensions in
/// order, col-major where `in_order` is false.
fn operand_layout_in_order(in_order: bool) -> MatrixLayout {
    if in_order {
        MatrixLayout::RowMajor
    } else {
        MatrixLayout::ColMajor
    }
}

/// The role and tile count of an operand whose free dimension `free` is not `out`'s rows: a `B`,
/// `tiles` along `out`'s columns, which `free` is.
fn columns_operand(
    free: Dimension,
    out: &Space,
    out_edges: MatrixDimensions,
    tiles: usize,
) -> (MatrixIdent, usize) {
    assert!(
        free == out.dimension_at(out_edges.col_split),
        "PlanePartition::store: the operand's free dimension must be one of the output's \
         trailing two"
    );
    (MatrixIdent::B, tiles)
}

/// [`PlanePartition::grid`] of a grid of `instruction` fragments: `None` where it holds one.
fn grid_of_several(several: bool, instruction: Instruction) -> Option<Instruction> {
    if several { Some(instruction) } else { None }
}

/// The window's contracted and free matrix dimensions among `a0` and `a1`: the contracted one is
/// the one `out` lacks.
fn contracted_and_free(a0: Dimension, a1: Dimension, out: &Space) -> (Dimension, Dimension) {
    assert!(
        out.contains(a0) != out.contains(a1),
        "PlanePartition::store: one of the window's matrix dimensions is contracted and the \
         other is the accumulator's"
    );
    if out.contains(a1) { (a0, a1) } else { (a1, a0) }
}

/// How a window's operand fragments lie under a contraction: their role, layout, shape, count
/// along the window's two matrix edges and each one's edges there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct OperandFragments {
    /// The fragments' role.
    pub ident: MatrixIdent,
    /// The layout the window lies in.
    pub layout: MatrixLayout,
    /// The shape one fragment covers.
    pub shape: MmaShape,
    /// Fragments along the window's leading and trailing matrix edges.
    pub tiles: (usize, usize),
    /// One fragment's extent along the window's leading and trailing matrix edges.
    pub edges: (usize, usize),
}

impl OperandFragments {
    /// The fragments of `window` under `out`'s contraction, a `grid` of `m × n` accumulator
    /// fragments.
    fn of(window: &Space, out: &Space, grid: (usize, usize), m: usize, n: usize) -> Self {
        let edges = MatrixDimensions::operand(window, out);
        let a0 = window.dimension_at(edges.row_split);
        let a1 = window.dimension_at(edges.col_split);

        // The contracted dimension is the one `out` lacks; `A` shares its rows, `B` its columns.
        let (contracted, free) = contracted_and_free(a0, a1, out);
        let out_edges = MatrixDimensions::edges(out);
        let (ident, tiles) = operand_role(free, out, out_edges, grid);
        // A fragment's edge along the free dimension as the window holds it: the instruction's, or
        // fewer where the product's rows end inside one fragment and the rest read as zeros.
        let rows_along_free = match ident {
            MatrixIdent::A => m,
            MatrixIdent::B | MatrixIdent::Accumulator => n,
        }
        .min(window.extent(free) / tiles);
        // Every dimension of the contraction: the edge of the group `contracted` leads.
        let k = contraction_edge(edges, window, contracted == a0);
        // A window listing the role's dimensions reversed (a weight `{n, k}`) loads col-major.
        let layout = operand_layout_in_order((ident == MatrixIdent::A) == (contracted == a1));
        Self {
            ident,
            layout,
            shape: MmaShape::new(m, n, k),
            tiles: free_first(free == a0, tiles, 1),
            edges: free_first(free == a0, rows_along_free, k),
        }
    }
}

/// How an operand reaches the fragments of a plane's partition.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FragmentFill {
    /// Each fragment loads its own window of the operand where it lies: the instruction reads
    /// stored values and their scales as they lie, a fragment deeper than the instruction decodes
    /// them as it loads, or a manual fragment reads plain values through their view, global memory
    /// included.
    EachWindow,
    /// The operand lands in its plane's window first: a scaled or packed operand, or a global one
    /// the fragment API loads.
    Landed,
    /// The fragment API reads a shared, plain window as it lies.
    AsItLies,
}

impl FragmentFill {
    /// How an operand reaches fragments of `form`, given whether they load it as stored, whether
    /// it is under scales, how it is packed and whether it lies in shared memory.
    fn of(
        form: Instruction,
        loads_as_stored: bool,
        scaled: bool,
        packing: Packing,
        shared: bool,
    ) -> Self {
        let manual_plain =
            matches!(form, Instruction::Mma { .. }) && !scaled && packing == Packing::Plain;
        let lands = scaled || !packing.as_stored() || !shared;
        if loads_as_stored || manual_plain {
            Self::EachWindow
        } else {
            Self::fill_where_lands(lands)
        }
    }

    /// How an operand reaches fragments that do not load it as stored: landed first where it
    /// `lands`, as it lies otherwise.
    fn fill_where_lands(lands: bool) -> Self {
        if lands { Self::Landed } else { Self::AsItLies }
    }
}

/// The matrix a grid of `tiles` fragments of `frag` each spans in `window`: the window's trailing
/// pair where its edges are the grid's, else its dimensions grouped to the grid's two edges, so an
/// edge spelled by several dimensions (a contraction over several dimensions) is one edge.
fn grid_dimensions(
    window: &Space,
    frag: (usize, usize),
    tiles: (usize, usize),
) -> MatrixDimensions {
    let (rows, cols) = (frag.0 * tiles.0, frag.1 * tiles.1);
    let trailing = MatrixDimensions::edges(window);
    if (trailing.rows(window), trailing.cols(window)) == (rows, cols) {
        return trailing;
    }
    let mut grouped = MatrixDimensions::new(window, rows, cols).unwrap_or(trailing);
    // Dimensions of one leading the row group are batch: the group starts at the dimension a grid
    // cuts.
    while grouped.row_split + 1 < grouped.col_split && window.extent_at(grouped.row_split) == 1 {
        grouped.row_split += 1;
    }
    grouped
}

/// The never-walked level cutting an operand's window into the partition's fragments: the window's
/// matrix grouped to `frag` times `tiles` along each edge, an edge spelled by several dimensions (a
/// contraction over several dimensions) held whole by every fragment, an edge of one dimension cut.
fn fragment_level(window: &Space, frag: (usize, usize), tiles: (usize, usize)) -> Level {
    let edges = grid_dimensions(window, frag, tiles);
    let (p0, p1, rank) = (edges.row_split, edges.col_split, window.rank());
    // The one dimension longer than one an edge's group spans, where it spans one: the dimension a
    // grid of fragments cuts along that edge.
    let only = |group: core::ops::Range<usize>| {
        let mut long = group.filter(|&p| window.extent_at(p) > 1);
        match (long.next(), long.next()) {
            (Some(p), None) => Some(p),
            _ => None,
        }
    };
    let (rows_dimension, cols_dimension) = (only(p0..p1), only(p1..rank));
    // The fragment edge and count at position `p`, where it is the one dimension of its edge.
    let cut = |p: usize| match Some(p) {
        q if q == rows_dimension => Some((frag.0, tiles.0)),
        q if q == cols_dimension => Some((frag.1, tiles.1)),
        _ => None,
    };
    let dimensions: Vec<Dimension> = window.dimensions().collect();
    let leaf: Vec<(Dimension, usize)> = dimensions
        .iter()
        .enumerate()
        .map(|(p, &dimension)| {
            (
                dimension,
                cut(p).map_or(window.extent(dimension), |(edge, _)| edge),
            )
        })
        .collect();
    let counts: Vec<(Dimension, usize)> = dimensions
        .iter()
        .enumerate()
        .map(|(p, &dimension)| (dimension, cut(p).map_or(1, |(_, count)| count)))
        .collect();
    for (&(dimension, edge), &(_, count)) in leaf.iter().zip(&counts) {
        assert!(
            edge * count == window.extent(dimension),
            "PlanePartition::fill_from: {count} fragments of {edge} do not cover the {} of {dimension:?}",
            window.extent(dimension)
        );
    }
    assert!(
        (rows_dimension.is_some() || tiles.0 == 1) && (cols_dimension.is_some() || tiles.1 == 1),
        "PlanePartition::fill_from: an edge spelled by several dimensions is a contraction every \
         fragment holds whole, and {tiles:?} fragments of {frag:?} cut one of {window:?}"
    );
    Levels::leaf(&leaf).walk(&counts).build().remove(0)
}

impl PlanePartitionExpand {
    /// The grid's `(m_tiles, n_tiles)`, readable as the kernel expands.
    pub fn tiles(&self) -> (usize, usize) {
        (self.m_tiles, self.n_tiles)
    }

    /// One tile's edges along the window's trailing two dimensions, readable as the kernel
    /// expands.
    pub fn edges(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// How much of this grid the scratch holds, readable as the kernel expands.
    pub fn held(&self) -> Scratch {
        match &self.tiles {
            PlaneTilesExpand::Cmma(grid) => grid.held,
            PlaneTilesExpand::Mma(_)
            | PlaneTilesExpand::Registers(_)
            | PlaneTilesExpand::Wgmma(_) => Scratch::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::matmul::software_matmul::SoftwareMatmul;
    use crate::test_scope::test_scope;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);

    fn register_partition(scope: &Scope, tiles: (usize, usize)) -> PlanePartitionExpand {
        let space = Space::new(&[(M, 4 * tiles.0), (N, 4 * tiles.1)]);
        let place = Placement::new(space.clone(), 0, Vec::new());
        let dimensions = MatrixDimensions::edges(&space);
        let grid = GridShape {
            tiles,
            shape: MmaShape::new(4, 4, 4),
        };
        let spec = AccumulatorSpec {
            form: Instruction::Registers {
                config: SoftwareMatmul::with_register_budget(16),
            },
            register_cells: Some(RegisterCellShape {
                vector_size: 1,
                contracted_per_step: 1,
            }),
            accumulation: Accumulation::Contraction(Semiring::SumProd),
        };
        let tile = PlanePartition::__expand_mirror::<f32>(scope, &place, dimensions, grid, spec);
        match tile.kind().clone() {
            TileKindExpand::PlanePartition(partition) => partition,
            _ => panic!("PlanePartition::mirror should build a PlanePartition"),
        }
    }

    #[test]
    #[should_panic(expected = "a plane group holds one accumulator")]
    fn wgmma_mirror_refuses_several_tiles() {
        let scope = test_scope();
        let space = Space::new(&[(M, 128), (N, 16)]);
        let place = Placement::new(space.clone(), 0, Vec::new());
        let dimensions = MatrixDimensions::edges(&space);
        let grid = GridShape {
            tiles: (2, 1),
            shape: MmaShape::new(64, 16, 16),
        };
        let spec = AccumulatorSpec {
            form: Instruction::Wgmma,
            register_cells: None,
            accumulation: Accumulation::Contraction(Semiring::SumProd),
        };
        let _ = PlanePartition::__expand_mirror::<f32>(&scope, &place, dimensions, grid, spec);
    }

    #[test]
    fn non_cmma_partition_reports_grid_shape() {
        let scope = test_scope();
        let partition = register_partition(&scope, (2, 1));
        assert_eq!(partition.tiles(), (2, 1));
        assert_eq!(partition.edges(), (4, 4));
    }

    #[test]
    fn cell_origin_scales_grid_coords_by_fragment_edges() {
        use cubecl::frontend::IntoExpand;
        let scope = test_scope();
        let partition = register_partition(&scope, (2, 3));
        let space = Space::new(&[(M, 8), (N, 12)]);
        let level = crate::space::partition::levels::Levels::leaf(&[(M, 4), (N, 4)])
            .walk(&[(M, 2), (N, 3)])
            .level();
        let mut coords = crate::space::coords::Coords::<u32>::__expand_new(&scope);
        coords.__expand_push_method(&scope, 1u32.into_expand(&scope));
        coords.__expand_push_method(&scope, 2u32.into_expand(&scope));
        let step = Step::__expand_new(&scope, coords, space.clone(), level, 0);
        assert_eq!(
            partition.__expand_cell_origin_method(&scope, step, &space),
            (4, 8)
        );
    }

    #[test]
    fn non_cmma_partition_holds_no_scratch() {
        let scope = test_scope();
        let partition = register_partition(&scope, (2, 1));
        assert_eq!(partition.held(), Scratch::None);
        assert!(!partition.__expand_takes_scratch_method(&scope));
    }

    #[test]
    fn register_partition_does_not_contract_through_mma() {
        let scope = test_scope();
        let partition = register_partition(&scope, (1, 1));
        assert!(!partition.__expand_contracts_through_mma_method(&scope));
    }

    #[test]
    #[should_panic(expected = "only a manual-mma grid holds manual-mma fragments")]
    fn non_mma_partition_refuses_mma_fragments() {
        let scope = test_scope();
        let partition = register_partition(&scope, (1, 1));
        let _ = partition.__expand_mma_fragments_method(&scope);
    }

    #[test]
    #[should_panic(expected = "only a cmma grid states its fragment shape")]
    fn non_cmma_partition_refuses_cmma_shape() {
        let scope = test_scope();
        let partition = register_partition(&scope, (1, 1));
        let _ = partition.__expand_cmma_shape_method(&scope);
    }

    #[test]
    #[should_panic(expected = "a manual-mma accumulator is cast in its registers")]
    fn non_mma_partition_refuses_cast() {
        let scope = test_scope();
        let partition = register_partition(&scope, (1, 1));
        let _ = partition.__expand_cast_method::<f32, half::f16>(&scope);
    }

    #[test]
    #[should_panic(expected = "a register block's spec should state its cells' shape")]
    fn register_mirror_requires_register_cells() {
        let scope = test_scope();
        let space = Space::new(&[(M, 4), (N, 4)]);
        let place = Placement::new(space.clone(), 0, Vec::new());
        let dimensions = MatrixDimensions::edges(&space);
        let grid = GridShape {
            tiles: (1, 1),
            shape: MmaShape::new(4, 4, 4),
        };
        let spec = AccumulatorSpec {
            form: Instruction::Registers {
                config: SoftwareMatmul::with_register_budget(16),
            },
            register_cells: None,
            accumulation: Accumulation::Contraction(Semiring::SumProd),
        };
        let _ = PlanePartition::__expand_mirror::<f32>(&scope, &place, dimensions, grid, spec);
    }

    #[test]
    #[should_panic(expected = "out of bounds for 1 x 1")]
    fn partition_at_rejects_out_of_bounds_index() {
        let scope = test_scope();
        let partition = register_partition(&scope, (1, 1));
        let _ = partition.__expand_at_method(&scope, 1, 0);
    }
}
