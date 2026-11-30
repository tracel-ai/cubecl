//! The manual-mma leaf: `acc += lhs · rhs` via
//! [`MmaDefinition::execute`](cubecl::cmma::MmaDefinition).

use cubecl::cmma::{MatrixIdent, MatrixLayout};
use cubecl::prelude::*;

use crate::*;

#[cube]
impl MmaData {
    /// `acc += lhs · rhs`, `k` deep: the leaf this accumulator was opened at, or the run of
    /// accumulators its left factor holds ([`PlaneTile::mma`]).
    pub fn mma<A: Numeric, L: Numeric, R: Numeric>(
        &mut self,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] k: usize,
    ) {
        let m = comptime!(self.m);
        let n = comptime!(self.n);
        let io = comptime!(self.io);
        let operands = comptime!(self.operands);
        let (lhs_layout, rhs_layout) = comptime!(window_layouts(
            &lhs.placement().space,
            &rhs.placement().space
        ));
        let load = deep_load(lhs, rhs);
        let keys = lhs.rhs_keys();
        let rhs_io = comptime!(MmaIo {
            rhs_keys: keys,
            ..io
        });
        let a = lhs.mma_operand::<L>(MatrixIdent::A, m, n, k, lhs_layout, io, operands, load);
        let b = rhs.mma_operand::<R>(MatrixIdent::B, m, n, k, rhs_layout, rhs_io, operands, load);

        match &mut self.fragment {
            MmaFragment::Acc(acc) => match (&a.fragment, &b.fragment) {
                (MmaFragment::Lhs(af), MmaFragment::Rhs(bf)) => {
                    mma_execute::<L, R, A>(af.at::<L>(), bf.at::<R>(), acc.at_mut::<A>(), m, n, k)
                }
                (
                    MmaFragment::LhsBlockScaled(af, a_scales),
                    MmaFragment::RhsBlockScaled(bf, b_scales),
                ) => mma_execute_block_scaled::<A>(
                    af,
                    a_scales,
                    bf,
                    b_scales,
                    acc.at_mut::<A>(),
                    operands.block_scaled().expect(
                        "MmaData::mma: block-scaled fragments are contracted under their form",
                    ),
                    m,
                    n,
                    k,
                ),
                _ => panic!(
                    "MmaData::mma: operands must carry the Lhs/Rhs roles, both block-scaled or \
                     neither"
                ),
            },
            MmaFragment::Lhs(_)
            | MmaFragment::Rhs(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("MmaData::mma: the accumulator must carry the Acc role")
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn mma_operand<T: Numeric>(
    this: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
    #[comptime] layout: MatrixLayout,
    #[comptime] io: MmaIo,
    #[comptime] operands: MmaOperands,
    #[comptime] load: DeepLoad,
) -> MmaData {
    match &this.kind() {
        TileKind::PlaneTile(tile) => match tile {
            PlaneTile::Mma(data) => match &data.fragment {
                // A left factor held as an accumulator, a run of one.
                MmaFragment::Acc(_) => accumulator_as_a::<T>(tile, ident, m, n, k, io, operands),
                MmaFragment::Lhs(_)
                | MmaFragment::Rhs(_)
                | MmaFragment::LhsBlockScaled(..)
                | MmaFragment::RhsBlockScaled(..) => data.clone(),
            },
            PlaneTile::Cmma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => {
                panic!("Tile::mma_operand: a held operand must be an mma fragment")
            }
        },
        // A left factor held as accumulators along `k`: an instruction deeper than they are
        // wide reads them as one `A`, as an attention's value reads its scores.
        TileKind::PlanePartition(partition) => {
            grid_as_a::<T>(partition, ident, m, n, k, layout, io, operands)
        }
        TileKind::Memory(_) => {
            loaded_operand::<T>(this, ident, m, n, k, layout, io, operands, load)
        }
        TileKind::TmaGmem(_) | TileKind::Procedural(_) | TileKind::Lines(_) => {
            panic!("Tile::mma_operand: an operand must be a fragment or a memory window")
        }
    }
}

/// The one accumulator `tile`, reread as a run of one as the `A` operand.
#[cube]
fn accumulator_as_a<T: Numeric>(
    tile: &PlaneTile,
    #[comptime] ident: MatrixIdent,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
    #[comptime] io: MmaIo,
    #[comptime] operands: MmaOperands,
) -> MmaData {
    comptime!(assert!(
        ident == MatrixIdent::A,
        "Tile::mma_operand: an accumulator is reread as the A operand alone"
    ));
    let mut run = Sequence::<PlaneTile>::new();
    run.push(tile.clone());
    accumulators_as_a::<T>(&run, m, n, k, io, operands)
}

/// The grid of accumulators `partition`, one along `m`, reread as the `A` operand of one
/// instruction.
#[cube]
#[allow(clippy::too_many_arguments)]
fn grid_as_a<T: Numeric>(
    partition: &PlanePartition,
    #[comptime] ident: MatrixIdent,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
    #[comptime] layout: MatrixLayout,
    #[comptime] io: MmaIo,
    #[comptime] operands: MmaOperands,
) -> MmaData {
    comptime!(assert!(
        ident == MatrixIdent::A && partition.m_tiles == 1 && layout == MatrixLayout::RowMajor,
        "Tile::mma_operand: a grid of fragments is an operand only as accumulators \
         along the contraction, read as the A operand of one instruction"
    ));
    accumulators_as_a::<T>(&partition.frags, m, n, k, io, operands)
}

/// A new `ident` fragment loaded from the memory window `this` is.
#[cube]
#[allow(clippy::too_many_arguments)]
fn loaded_operand<T: Numeric>(
    this: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
    #[comptime] layout: MatrixLayout,
    #[comptime] io: MmaIo,
    #[comptime] operands: MmaOperands,
    #[comptime] load: DeepLoad,
) -> MmaData {
    let mut data = MmaData::operand::<T>(ident, m, n, k, layout, io, operands);
    data.load_window::<T>(this, load);
    data
}

/// How a contraction loads its factors' fragments where they are deeper than its instruction:
/// in lane runs where both are memory windows and either lies in global memory, where whole loads
/// pay, or holds packed codes under scales that are not words, which only a lane run decodes as
/// it loads; else a step at a time, which `ldmatrix` reads out of shared memory and a factor
/// already in fragments holds.
#[cube]
pub fn deep_load(lhs: &Tile, rhs: &Tile) -> comptime_type!(DeepLoad) {
    let (lhs_window, rhs_window) = (lhs.is_memory(), rhs.is_memory());
    let (lhs_shared, rhs_shared) = (lhs.is_shared(), rhs.is_shared());
    let (lhs_packing, rhs_packing) = (lhs.packing(), rhs.packing());
    let lhs_words = lhs.innermost_factor().holds_words();
    let rhs_words = rhs.innermost_factor().holds_words();
    comptime!({
        let decoded_in_runs = |packing: Packing, words: bool| !packing.as_stored() && !words;
        let packed_codes =
            decoded_in_runs(lhs_packing, lhs_words) || decoded_in_runs(rhs_packing, rhs_words);
        match lhs_window && rhs_window && (!(lhs_shared && rhs_shared) || packed_codes) {
            true => DeepLoad::LaneRuns,
            false => DeepLoad::Steps,
        }
    })
}

/// Each factor's window layout: `A` row-major and `B` col-major when its trailing dimension is
/// contracted, the opposite otherwise.
pub fn window_layouts(lhs: &Space, rhs: &Space) -> (MatrixLayout, MatrixLayout) {
    let trailing = |space: &Space| space.dimension_at(space.rank() - 1);
    let lhs_layout = match rhs.contains(trailing(lhs)) {
        true => MatrixLayout::RowMajor,
        false => MatrixLayout::ColMajor,
    };
    let rhs_layout = match lhs.contains(trailing(rhs)) {
        true => MatrixLayout::ColMajor,
        false => MatrixLayout::RowMajor,
    };
    (lhs_layout, rhs_layout)
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: Dimension = Dimension(0);
    const M: Dimension = Dimension(1);
    const N: Dimension = Dimension(2);
    const K: Dimension = Dimension(3);
    const TAPS: Dimension = Dimension(4);

    /// Layout follows whether each factor's trailing dimension is contracted.
    #[test]
    fn a_window_reads_in_its_trailing_dimension_order() {
        let lhs = Space::new(&[(B, 2), (M, 16), (K, 16)]);
        let row_weight = Space::new(&[(B, 2), (K, 16), (N, 16)]);
        let col_weight = Space::new(&[(B, 2), (N, 16), (K, 16)]);
        let lhs_transposed = Space::new(&[(B, 2), (K, 16), (M, 16)]);
        use MatrixLayout::{ColMajor, RowMajor};
        assert!(matches!(
            window_layouts(&lhs, &row_weight),
            (RowMajor, RowMajor)
        ));
        assert!(matches!(
            window_layouts(&lhs, &col_weight),
            (RowMajor, ColMajor)
        ));
        assert!(matches!(
            window_layouts(&lhs_transposed, &col_weight),
            (ColMajor, ColMajor)
        ));
    }

    /// Two contracted trailing dimensions read the same as one.
    #[test]
    fn a_window_contracted_over_two_dimensions_reads_as_over_one() {
        let lhs = Space::new(&[(M, 16), (TAPS, 3), (K, 16)]);
        let weight = Space::new(&[(N, 16), (TAPS, 3), (K, 16)]);
        use MatrixLayout::{ColMajor, RowMajor};
        assert!(matches!(
            window_layouts(&lhs, &weight),
            (RowMajor, ColMajor)
        ));
    }
}
