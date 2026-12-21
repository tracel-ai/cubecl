//! Where a contraction runs, read off the tile it is called on ([`Descent`]), and the run there
//! ([`Descent::contract`]).

use crate::tile::kind::base::TileKindExpand;
use cubecl::prelude::*;

use super::base::{load_cell_mma_factor, plane_tile_mma};
use super::leaf::{Side, deep_load, memory};
use crate::ops::matmul::instruction::{FragmentSource, Instruction};
use crate::ops::matmul::mma_io::LoadMethod;
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::partition::level::Level;
use crate::space::region::Region;
use crate::stage::pipeline::pipelining::{FragmentLoads, PipelineBoundary};
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::plane::base::PlanePartition;
use crate::tile::kind::plane::mma::base::DeepLoad;
use crate::tile::kind::plane::mma::lane_runs::LaneMap;
use crate::tile::navigation::witnessed_space;
use crate::tile::placement::Placement;
use cubecl::cmma::MatrixIdent;
use cubecl::ir::TargetProperties;

/// Where `acc += lhs · rhs` runs, from the accumulator it is called on and the level below it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Descent {
    /// `acc` holds one fragment or block, or is a memory window: its instruction runs here.
    Here,
    /// `acc` is a grid of fragments and the level below steps the contraction, or one cmma
    /// fragment under a level that does: each of its regions contracts in turn, through the
    /// grid's instruction.
    Steps(Instruction),
    /// `acc` is a grid of fragments and the level below only moves its cells: each operand's
    /// fragments load once in the instruction's form, then every cell contracts.
    Cells(Instruction),
}

impl Descent {
    /// The descent into an accumulator placed at `acc`, a grid contracting through `grid`'s
    /// instruction or `None` where it holds one fragment of `fragment`, which loads its factors
    /// deeper than its instruction itself where `loads_deep`, from operands spanning `lhs` and
    /// `rhs`.
    ///
    /// A cmma fragment reads its factors no deeper than its instruction, nor does a manual-mma one
    /// where the target lays out no lane runs to load deeper ones in, so one such fragment under a
    /// level that walks the contraction steps it: run here, it would ask the device for a
    /// fragment as deep as the whole walk.
    pub fn of(
        grid: Option<Instruction>,
        fragment: Instruction,
        loads_deep: bool,
        acc: &Placement,
        lhs: &Space,
        rhs: &Space,
    ) -> Self {
        let operands = Space::merge(&[lhs, rhs]);
        match grid {
            None => Self::of_fragment(fragment, loads_deep, acc, &operands),
            Some(instruction) => Self::of_grid(instruction, acc, &operands),
        }
    }
}

#[cube]
impl Descent {
    /// The leaf contraction `acc += lhs · rhs`, dispatched on the accumulator's form.
    pub fn contract<E: Numeric, Lhs: Numeric, Rhs: Numeric>(
        acc: &mut Tile,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] fragments: FragmentLoads,
    ) {
        // A clone holds the same fragments: writes through it land in `acc`.
        let grid = acc.clone();
        let descent = Self::of_tile(&grid, lhs, rhs);
        match comptime!((descent, fragments)) {
            (Descent::Here, _) => Self::here::<E, Lhs, Rhs>(acc, lhs, rhs, fragments),
            (Descent::Steps(instruction), _) => Self::steps::<E, Lhs, Rhs>(
                &grid,
                lhs,
                rhs,
                instruction,
                fragments,
                fragments.boundary(),
            ),
            (Descent::Cells(Instruction::Mma { .. }), FragmentLoads::Ahead { .. }) => {
                Self::cells_loaded_at_each::<E, Lhs, Rhs>(
                    &grid,
                    lhs,
                    rhs,
                    fragments,
                    fragments.boundary(),
                )
            }
            (Descent::Cells(instruction), _) => {
                Self::cells::<E, Lhs, Rhs>(&grid, lhs, rhs, instruction)
            }
        }
    }
}

impl Descent {
    /// [`Descent::of`] one fragment of `fragment`: stepped where it cannot load as deep as a
    /// level below `acc` walks the contraction.
    fn of_fragment(
        fragment: Instruction,
        loads_deep: bool,
        acc: &Placement,
        operands: &Space,
    ) -> Self {
        let walked = acc
            .below()
            .iter()
            .any(|level| walks_contraction(level, acc, operands));
        if !loads_deep && walked {
            Descent::Steps(fragment)
        } else {
            Descent::Here
        }
    }

    /// [`Descent::of`] a grid contracting through `instruction`, from the level right below `acc`.
    fn of_grid(instruction: Instruction, acc: &Placement, operands: &Space) -> Self {
        let below = acc.below().first().unwrap_or_else(|| {
            panic!("mma: a grid of fragments contracts at a level with its cells below it")
        });
        if walks_contraction(below, acc, operands) {
            Descent::Steps(instruction)
        } else {
            Descent::Cells(instruction)
        }
    }
}

/// Whether `level` steps a dimension of `operands` that the accumulator placed at `acc` lacks: a
/// dimension of the contraction.
fn walks_contraction(level: &Level, acc: &Placement, operands: &Space) -> bool {
    level
        .dimensions()
        .any(|dimension| operands.contains(dimension) && !acc.space.contains(dimension))
}

/// Whether one fragment of `fragment` takes factors of `element` deeper than its instruction on
/// `target` when sourced from `lhs_source` and `rhs_source`.
///
/// A factor already held as accumulators (`FragmentSource::Fragments`) rereads one instruction
/// deep (`MmaDrainer::reread_as_a`), never in lane runs, so a single manual-mma fragment steps
/// `K` instead of loading deep.
fn fragment_loads_deep_for(
    target: &TargetProperties,
    fragment: Instruction,
    element: ElemType,
    lhs_source: FragmentSource,
    rhs_source: FragmentSource,
) -> bool {
    let held_fragments = matches!(lhs_source, FragmentSource::Fragments { .. })
        || matches!(rhs_source, FragmentSource::Fragments { .. });
    match fragment {
        Instruction::Cmma => false,
        Instruction::Mma { .. } => {
            !held_fragments && LaneMap::try_from(target).is_ok() && element.size_bits() == 16
        }
        Instruction::Registers { .. } | Instruction::Wgmma => true,
    }
}

/// Whether one fragment of `fragment` takes factors of `element` deeper than its instruction
/// itself, as the device compiled for lays it out: a register block and the plane group MMA
/// always, the crate's transport in lane runs for 16-bit memory factors on a target whose
/// instruction lane runs read, and the fragment API or a factor already held in fragments never.
#[cube]
fn fragment_loads_deep(
    #[comptime] fragment: Instruction,
    #[comptime] element: ElemType,
    #[comptime] lhs_source: FragmentSource,
    #[comptime] rhs_source: FragmentSource,
) -> comptime_type!(bool) {
    let target = comptime::target_properties().comptime();
    comptime!(fragment_loads_deep_for(
        &target, fragment, element, lhs_source, rhs_source
    ))
}

/// The `(m_tiles, n_tiles)` grid shape of an accumulator tile, `(1, 1)` when not a partition.
#[cube]
fn acc_grid_tiles(acc: &Tile) -> comptime_type!((usize, usize)) {
    match &acc.kind() {
        TileKind::PlanePartition(p) => comptime!(p.tiles()),
        _ => comptime!((1, 1)),
    }
}

/// One fragment's `(rows, cols)` edges of an accumulator partition, `(0, 0)` when not a partition.
#[cube]
fn acc_grid_edges(acc: &Tile) -> comptime_type!((usize, usize)) {
    match &acc.kind() {
        TileKind::PlanePartition(p) => comptime!(p.edges()),
        _ => comptime!((0, 0)),
    }
}

/// Unique `(m_dim, n_dim)` dimensions walked by `acc`'s cell level, where `m_dim` belongs to
/// `lhs` alone and `n_dim` to `rhs` alone; `None` when either edge is multi-dimensional or absent.
fn cell_grid_dims(acc: &Placement, lhs: &Space, rhs: &Space) -> Option<(Dimension, Dimension)> {
    let below = acc.below().first()?;
    let mut m_dim = None;
    let mut n_dim = None;
    for dim in below.dimensions() {
        match (lhs.contains(dim), rhs.contains(dim)) {
            (true, false) if m_dim.replace(dim).is_some() => return None,
            (false, true) if n_dim.replace(dim).is_some() => return None,
            _ => {}
        }
    }
    Some((m_dim?, n_dim?))
}

/// [`cell_grid_dims`] lifted to comptime inside a cube function.
#[cube]
fn acc_cell_dims(
    acc: &Tile,
    lhs: &Tile,
    rhs: &Tile,
) -> comptime_type!(Option<(Dimension, Dimension)>) {
    comptime!(cell_grid_dims(
        &acc.placement(),
        &lhs.placement().space,
        &rhs.placement().space,
    ))
}

/// Whether the level below `acc` steps only dimensions the sum does not hold: the contraction.
fn steps_contraction_only(acc: &Placement) -> bool {
    acc.below().first().is_some_and(|level| {
        level
            .dimensions()
            .all(|dimension| !acc.space.contains(dimension))
    })
}

#[cube]
impl Descent {
    /// The descent a contraction into `acc` takes.
    pub(crate) fn of_tile(acc: &Tile, lhs: &Tile, rhs: &Tile) -> comptime_type!(Descent) {
        match &acc.kind() {
            TileKind::PlanePartition(p) => {
                Self::of_fragments(acc, lhs, rhs, p.grid(), p.fragment_instruction())
            }
            TileKind::PlaneTile(t) => Self::of_fragments(acc, lhs, rhs, None, t.instruction()),
            TileKind::Memory(_)
            | TileKind::TmaGmem(_)
            | TileKind::Procedural(_)
            | TileKind::Lines(_) => comptime!(Descent::Here),
        }
    }

    /// [`Descent::of`] an accumulator of fragments of `fragment`, a grid contracting through
    /// `grid`'s instruction or `None` where it holds one.
    fn of_fragments(
        acc: &Tile,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] grid: Option<Instruction>,
        #[comptime] fragment: Instruction,
    ) -> comptime_type!(Descent) {
        let lhs_source = lhs.fragment_source();
        let rhs_source = rhs.fragment_source();
        let raw = lhs.element();
        let element = comptime!(lhs_source.element(rhs_source).unwrap_or(raw));
        let loads_deep = fragment_loads_deep(fragment, element, lhs_source, rhs_source);
        comptime!(Descent::of(
            grid,
            fragment,
            loads_deep,
            &acc.placement(),
            &lhs.placement().space,
            &rhs.placement().space
        ))
    }

    /// [`Descent::Steps`]: each region of the level below, walked over the whole contraction's box
    /// (`acc`'s alone lacks the contracted dimensions).
    ///
    /// Each region is closed by a mark of `boundary`, `fragments`' own: where fragments load ahead,
    /// no region's loads rise above an earlier instruction; where they load whole, nothing.
    ///
    /// A factor the tensor cores read through a landing, scaled or packed, lands once for every
    /// step, a whole load at a time: a step of the instruction may be narrower than one of its
    /// loads, and its scales are read once for the box rather than once a step.
    fn steps<E: Numeric, Lhs: Numeric, Rhs: Numeric>(
        acc: &Tile,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] instruction: Instruction,
        #[comptime] fragments: FragmentLoads,
        boundary: PipelineBoundary,
    ) {
        let out = comptime!(acc.placement().space.clone());
        let lhs_lands = super::leaf::cmma::needs_landing(lhs, instruction);
        let rhs_lands = super::leaf::cmma::needs_landing(rhs, instruction);
        let lhs = lhs.landed_for::<Lhs>(comptime!(Side::Lhs), &out, instruction);
        let rhs = rhs.landed_for::<Rhs>(comptime!(Side::Rhs), &out, instruction);
        let operands = comptime!(Space::merge(&[
            &acc.placement().space,
            &lhs.placement().space,
            &rhs.placement().space
        ]));
        let space = witnessed_space(&operands, acc, &lhs, &rhs);
        let walk = Region::rooted(
            &space,
            comptime!(acc.placement().levels.clone()),
            comptime!(acc.placement().depth),
        )
        .walk();
        // A level that steps the contraction alone, over operands in memory, only offsets their
        // windows and never picks a fragment of the sum: one rolled loop, so a deep walk is not
        // expanded step by step.
        let contraction_only = comptime!(steps_contraction_only(&acc.placement()));
        let (lhs_memory, rhs_memory) = (lhs.is_memory(), rhs.is_memory());
        let walk = if comptime!(contraction_only && lhs_memory && rhs_memory) {
            walk
        } else {
            walk.unrolled()
        };
        for region in walk {
            let mut acc_region = acc.at(&region);
            Self::contract::<E, Lhs, Rhs>(
                &mut acc_region,
                &lhs.at(&region),
                &rhs.at(&region),
                fragments,
            );
            boundary.mark();
        }
        if comptime!(lhs_lands || rhs_lands) {
            sync_plane();
        }
    }

    /// Loads `operand`'s fragments once into registers when `preload` holds, or returns `operand`
    /// unchanged so each cell streams its own fragment.
    fn maybe_load_operand<T: Numeric>(
        operand: &Tile,
        acc: &Tile,
        #[comptime] instruction: Instruction,
        #[comptime] load: DeepLoad,
        #[comptime] preload: bool,
    ) -> Tile {
        if preload {
            PlanePartition::operand::<T>(operand, acc, instruction, load)
        } else {
            operand.clone()
        }
    }

    /// [`Descent::Cells`]: each operand's fragments loaded once where more than one cell reuses
    /// them, then every cell of the grid. On manual-mma grids without paired `ldmatrix` B loads:
    /// - when `m == 1` or `n == 1`, streams the non-reused side per cell;
    /// - when both `m > 1` and `n > 1` and both factors lie in memory over unique grid dimensions,
    ///   preloads only the smaller-footprint side and streams the other one tile at a time across
    ///   all partner tiles, keeping zero redundant loads/decodes while cutting live fragment
    ///   registers (e.g., `2 × 4 × 8`: `128 → 80`, `4 × 2 × 8`: `160 → 64`).
    fn cells<E: Numeric, Lhs: Numeric, Rhs: Numeric>(
        acc: &Tile,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] instruction: Instruction,
    ) {
        let (m_tiles, n_tiles) = acc_grid_tiles(acc);
        let (frag_rows, frag_cols) = acc_grid_edges(acc);
        let manual_mma = comptime!(matches!(instruction, Instruction::Mma { .. }));
        let loads_b_pairs = comptime!(matches!(
            instruction,
            Instruction::Mma { io, .. } if io.load_method(MatrixIdent::B) == LoadMethod::LoadMatrix
        ));
        let block_scaled = comptime!(matches!(
            instruction,
            Instruction::Mma { operands, .. } if operands.block_scaled().is_some()
        ));
        let (lhs_mem, rhs_mem) = (lhs.is_memory(), rhs.is_memory());
        let cell_dims = acc_cell_dims(acc, lhs, rhs);
        let load = deep_load(lhs, rhs);
        let keys = lhs.rhs_keys();
        let stream_one_side = comptime!(
            manual_mma
                && !loads_b_pairs
                && !block_scaled
                && m_tiles > 1
                && n_tiles > 1
                && (lhs_mem || rhs_mem)
                && cell_dims.is_some()
        );
        if comptime!(stream_one_side) {
            let (m_dim, n_dim) = comptime!(cell_dims.unwrap());
            let stream_rhs = comptime!(
                rhs_mem && (!lhs_mem || frag_rows * (m_tiles - 1) <= frag_cols * (n_tiles - 1))
            );
            if comptime!(stream_rhs) {
                let lhs_loaded = PlanePartition::operand::<Lhs>(lhs, acc, instruction, load);
                #[unroll]
                for ni in 0..n_tiles {
                    let col_walk = acc.walk().routed(n_dim, ni);
                    let first = col_walk.region(0usize);
                    let rhs_frag = load_cell_mma_factor::<Rhs>(
                        &acc.at(&first),
                        &lhs.at(&first),
                        &rhs.at(&first),
                        false,
                        load,
                    );
                    for cell in col_walk.unrolled() {
                        let mut acc_cell = acc.at(&cell);
                        Self::contract::<E, Lhs, Rhs>(
                            &mut acc_cell,
                            &lhs_loaded.at(&cell),
                            &rhs_frag,
                            FragmentLoads::Whole,
                        );
                    }
                }
            } else {
                let rhs_loaded = PlanePartition::operand::<Rhs>(
                    rhs,
                    acc,
                    comptime!(instruction.reading_keys(keys)),
                    load,
                );
                #[unroll]
                for mi in 0..m_tiles {
                    let row_walk = acc.walk().routed(m_dim, mi);
                    let first = row_walk.region(0usize);
                    let lhs_frag = load_cell_mma_factor::<Lhs>(
                        &acc.at(&first),
                        &lhs.at(&first),
                        &rhs.at(&first),
                        true,
                        load,
                    );
                    for cell in row_walk.unrolled() {
                        let mut acc_cell = acc.at(&cell);
                        Self::contract::<E, Lhs, Rhs>(
                            &mut acc_cell,
                            &lhs_frag,
                            &rhs_loaded.at(&cell),
                            FragmentLoads::Whole,
                        );
                    }
                }
            }
            return;
        }
        let lhs = Self::maybe_load_operand::<Lhs>(
            lhs,
            acc,
            instruction,
            load,
            comptime!(!manual_mma || n_tiles > 1),
        );
        let rhs = Self::maybe_load_operand::<Rhs>(
            rhs,
            acc,
            comptime!(instruction.reading_keys(keys)),
            load,
            comptime!(!manual_mma || m_tiles > 1 || loads_b_pairs),
        );
        for cell in acc.walk().unrolled() {
            let mut acc_cell = acc.at(&cell);
            Self::contract::<E, Lhs, Rhs>(
                &mut acc_cell,
                &lhs.at(&cell),
                &rhs.at(&cell),
                FragmentLoads::Whole,
            );
        }
    }

    /// [`Descent::Cells`] of manual-mma fragments with each cell's fragments loaded at that cell,
    /// each cell's contraction closed by a mark of `boundary`, `fragments`' own: a unit holds one cell's fragments of each operand
    /// rather than every cell's, at the cost of loading again a fragment several cells share.
    fn cells_loaded_at_each<E: Numeric, Lhs: Numeric, Rhs: Numeric>(
        acc: &Tile,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] fragments: FragmentLoads,
        boundary: PipelineBoundary,
    ) {
        for cell in acc.walk().unrolled() {
            let mut acc_cell = acc.at(&cell);
            Self::contract::<E, Lhs, Rhs>(&mut acc_cell, &lhs.at(&cell), &rhs.at(&cell), fragments);
            boundary.mark();
        }
    }

    /// [`Descent::Here`]: `acc += lhs · rhs` into the one fragment or block `acc` holds, or the
    /// memory window it is.
    fn here<E: Numeric, Lhs: Numeric, Rhs: Numeric>(
        acc: &mut Tile,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] fragments: FragmentLoads,
    ) {
        let space = comptime!(acc.placement().space.clone());
        let tile_kind = acc.kind_mut();
        match tile_kind {
            TileKind::PlaneTile(t) => plane_tile_mma::<E, Lhs, Rhs>(t, lhs, rhs, &space, fragments),
            TileKind::PlanePartition(p) => {
                Self::contract_first_fragment::<E, Lhs, Rhs>(&*p, lhs, rhs, &space, fragments)
            }
            TileKind::Memory(g) => Self::contract_window::<E, Lhs, Rhs>(g, lhs, rhs, &space),
            TileKind::TmaGmem(_) => panic!("mma: a tma source is not an accumulator sink"),
            TileKind::Procedural(_) | TileKind::Lines(_) => {
                panic!("mma: a procedural tile and the plane's units are not an accumulator sink")
            }
        }
    }

    /// [`Descent::Here`] into the one fragment the grid `p` holds.
    fn contract_first_fragment<E: Numeric, Lhs: Numeric, Rhs: Numeric>(
        p: &PlanePartition,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] space: &Space,
        #[comptime] fragments: FragmentLoads,
    ) {
        let mut t = p.at(0usize, 0usize);
        plane_tile_mma::<E, Lhs, Rhs>(&mut t, lhs, rhs, space, fragments)
    }

    /// [`Descent::Here`] into the memory window `g`, contracted as it states.
    fn contract_window<E: Numeric, Lhs: Numeric, Rhs: Numeric>(
        g: &mut Memory,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] space: &Space,
    ) {
        let contraction = g.stated_contraction();
        memory::contract::<E, Lhs, Rhs>(
            g,
            lhs,
            rhs,
            space,
            contraction.matmul,
            contraction.semiring,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::matmul::instruction::MmaOperands;
    use crate::ops::matmul::mma_io::MmaIo;
    use crate::space::dimension::Dimension;
    use crate::space::partition::levels::Levels;
    use cubecl::ir::FloatKind;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    /// A 2×2 grid of 8×8 fragments, with `below` the level under it.
    fn grid_over(below: Level) -> Placement {
        Placement::new(Space::new(&[(M, 16), (N, 16)]), 0, vec![below])
    }

    /// The descent into a grid of cmma fragments, or of one cmma fragment where `grid` is `None`.
    fn descent(grid: Option<Instruction>, below: Level) -> Descent {
        descent_of(grid, Instruction::Cmma, false, below)
    }

    fn descent_of(
        grid: Option<Instruction>,
        fragment: Instruction,
        loads_deep: bool,
        below: Level,
    ) -> Descent {
        let lhs = Space::new(&[(M, 16), (K, 16)]);
        let rhs = Space::new(&[(K, 16), (N, 16)]);
        Descent::of(grid, fragment, loads_deep, &grid_over(below), &lhs, &rhs)
    }

    fn mma() -> Instruction {
        Instruction::Mma {
            io: MmaIo::default(),
            operands: MmaOperands::Plain,
        }
    }

    /// One fragment under levels that leave the contraction whole runs its instruction where it
    /// is called.
    #[test]
    fn one_fragment_contracts_here() {
        let below = Levels::leaf(&[(M, 8), (N, 8)])
            .walk(&[(M, 2), (N, 2)])
            .level();
        assert_eq!(descent(None, below), Descent::Here);
    }

    /// One cmma fragment under a level that walks `K` steps it: run here, it would load a fragment
    /// as deep as the whole walk, which a device offering only its instruction's depth (Metal's
    /// `8x8x8`) cannot compile.
    #[test]
    fn one_cmma_fragment_over_the_contraction_steps_it() {
        let below = Levels::leaf(&[(M, 16), (N, 16), (K, 8)])
            .walk(&[(K, 2)])
            .level();
        assert_eq!(descent(None, below), Descent::Steps(Instruction::Cmma));
    }

    /// One manual-mma fragment that loads deeper fragments in lane runs walks a contraction deeper
    /// than its instruction itself, so it still runs where it is called; one that cannot steps it.
    #[test]
    fn one_manual_mma_fragment_over_the_contraction_contracts_here_where_it_loads_deep() {
        let below = || {
            Levels::leaf(&[(M, 16), (N, 16), (K, 8)])
                .walk(&[(K, 2)])
                .level()
        };
        assert_eq!(descent_of(None, mma(), true, below()), Descent::Here);
        assert_eq!(
            descent_of(None, mma(), false, below()),
            Descent::Steps(mma())
        );
    }

    /// A level that steps only the grid's cells loads each operand's fragments once above it.
    #[test]
    fn a_grid_over_its_cells_loads_its_operands_once() {
        let below = Levels::leaf(&[(M, 8), (N, 8)])
            .walk(&[(M, 2), (N, 2)])
            .level();
        assert_eq!(
            descent(Some(Instruction::Cmma), below),
            Descent::Cells(Instruction::Cmma)
        );
    }

    /// A level that also steps `K` contracts each of its regions in turn, `K` included.
    #[test]
    fn a_grid_over_the_contraction_steps_it() {
        let below = Levels::leaf(&[(M, 8), (N, 8), (K, 8)])
            .walk(&[(M, 2), (N, 2), (K, 2)])
            .level();
        assert_eq!(
            descent(Some(Instruction::Cmma), below),
            Descent::Steps(Instruction::Cmma)
        );
    }

    #[test]
    fn cell_grid_dims_identifies_unique_lhs_and_rhs_dimensions() {
        let below = Levels::leaf(&[(M, 16), (N, 8)])
            .walk(&[(M, 2), (N, 4)])
            .level();
        let acc = Placement::new(Space::new(&[(M, 32), (N, 32)]), 0, vec![below]);
        let lhs = Space::new(&[(M, 32), (K, 128)]);
        let rhs = Space::new(&[(K, 128), (N, 32)]);
        assert_eq!(cell_grid_dims(&acc, &lhs, &rhs), Some((M, N)));
        // Swapped roles (`Rows::N`) reverse the identified dimensions cleanly.
        assert_eq!(cell_grid_dims(&acc, &rhs, &lhs), Some((N, M)));
    }

    fn rdna3_target() -> TargetProperties {
        use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
        TargetProperties {
            mma: AmdMatrixCore::Wmma(AmdWmma::Rdna3).mma_properties(),
        }
    }

    /// A 16-bit memory contraction on a lane-map target loads deep in one manual-mma fragment.
    #[test]
    fn one_manual_mma_fragment_from_memory_loads_deep_on_lane_map_target() {
        let bf16 = ElemType::Float(FloatKind::BF16);
        let mem = FragmentSource::Values(bf16);
        assert!(fragment_loads_deep_for(
            &rdna3_target(),
            mma(),
            bf16,
            mem,
            mem
        ));
    }

    /// Accumulators reread as the `A` operand are one instruction deep, so a single manual-mma
    /// fragment over a `K`-walking level must step `K` rather than loading deep in lane runs.
    #[test]
    fn one_manual_mma_fragment_rereading_accumulators_steps_contraction() {
        let bf16 = ElemType::Float(FloatKind::BF16);
        let held = FragmentSource::Fragments {
            instruction: mma(),
            cell: [16, 16],
        };
        let mem = FragmentSource::Values(bf16);
        let loads_deep = fragment_loads_deep_for(&rdna3_target(), mma(), bf16, held, mem);
        assert!(!loads_deep);
        let below = Levels::leaf(&[(M, 16), (N, 16), (K, 16)])
            .walk(&[(K, 4)])
            .level();
        assert_eq!(
            descent_of(None, mma(), loads_deep, below),
            Descent::Steps(mma())
        );
    }
}
