//! The manual-mma leaf: `acc += lhs · rhs` via
//! [`MmaDefinition::execute`](cubecl::cmma::MmaDefinition).

use cubecl::cmma::{MatrixIdent, MatrixLayout, MmaDefinition};
use cubecl::prelude::*;

use crate::tile::kind::plane::mma::widths::{NA, NL, NR};
use crate::*;

/// [`MmaData::mma`]: `this += lhs · rhs`, `k` deep, through the manual-mma instruction.
#[cube]
pub fn mma<A: Numeric, L: Numeric, R: Numeric>(
    this: &mut MmaData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] k: usize,
) {
    let spec = comptime!(this.spec());
    let shape = comptime!(MmaShape { k, ..spec.shape });
    let operands = spec.operands;
    let (lhs_layout, rhs_layout) = comptime!(window_layouts(
        &lhs.placement().space,
        &rhs.placement().space
    ));
    let load = deep_load(lhs, rhs);
    let keys = lhs.rhs_keys();
    let lhs_spec = comptime!(MmaFragmentSpec {
        shape,
        layout: lhs_layout,
        ..spec
    });
    let rhs_spec = comptime!(MmaFragmentSpec {
        shape,
        layout: rhs_layout,
        io: MmaIo {
            rhs_keys: keys,
            ..spec.io
        },
        ..spec
    });
    let depth = instruction_depth::<L>(shape);
    let stepped = contracts_as_it_loads(lhs, rhs, operands, load, depth, shape);
    if stepped {
        match this.fragment_mut() {
            MmaFragment::Acc(acc) => {
                mma_as_it_loads::<A, L, R>(lhs, rhs, acc.at_mut::<A>(), lhs_spec, rhs_spec, depth)
            }
            MmaFragment::Lhs(_)
            | MmaFragment::Rhs(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("MmaData::mma: the accumulator must carry the Acc role")
            }
        }
    } else {
        mma_loaded_whole::<A, L, R>(this, lhs, rhs, lhs_spec, rhs_spec, load, shape);
    }
}

/// Whether a contraction of `lhs · rhs` under `operands`, loaded as `load` says, is `shape.k`
/// deep, deeper than its `depth`-deep instruction, out of two plain shared-memory windows: each
/// step then loads its own fragments and contracts them before the next step loads, rather than
/// both factors loading whole first, which would hold every step of both in registers at once.
#[cube]
fn contracts_as_it_loads(
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] operands: MmaOperands,
    #[comptime] load: DeepLoad,
    #[comptime] depth: usize,
    #[comptime] shape: MmaShape,
) -> comptime_type!(bool) {
    let (lhs_memory, rhs_memory) = (lhs.is_memory(), rhs.is_memory());
    let (lhs_packing, rhs_packing) = (lhs.packing(), rhs.packing());
    comptime!(
        operands.block_scaled().is_none()
            && load == DeepLoad::Steps
            && lhs_memory
            && rhs_memory
            && matches!(lhs_packing, Packing::Plain)
            && matches!(rhs_packing, Packing::Plain)
            && depth < shape.k
    )
}

/// `acc += lhs · rhs` out of two plain shared-memory windows `lhs_spec.shape.k` deep, a
/// `depth`-deep instruction at a time: each step's fragments are loaded, then contracted, so a
/// unit holds one step of each factor rather than every step of both.
#[cube]
fn mma_as_it_loads<A: Numeric, L: Numeric, R: Numeric>(
    lhs: &Tile,
    rhs: &Tile,
    acc: &mut Array<Vector<A, NA>>,
    #[comptime] lhs_spec: MmaFragmentSpec,
    #[comptime] rhs_spec: MmaFragmentSpec,
    #[comptime] depth: usize,
) {
    let MmaShape { m, n, k } = lhs_spec.shape;
    let def = MmaDefinition::<L, R, A>::new(m, n, depth);
    register_lhs_size::<L>(&MmaDefinition::<L, L, L>::new(m, n, depth));
    register_rhs_size::<R>(&MmaDefinition::<R, R, R>::new(m, n, depth));
    let a_registers = def.vectors_per_lane(MatrixIdent::A);
    let b_registers = def.vectors_per_lane(MatrixIdent::B);
    #[unroll]
    for s in 0..k / depth {
        let mut a = Array::<Vector<L, NL>>::new(a_registers);
        load_fragment(
            lhs,
            &mut a,
            &def,
            comptime!(FragmentWindow {
                ident: MatrixIdent::A,
                layout: lhs_spec.layout,
                edges: (m, k),
                k_offset: s * depth,
            }),
            lhs_spec.io,
        );
        let mut b = Array::<Vector<R, NR>>::new(b_registers);
        load_fragment(
            rhs,
            &mut b,
            &def,
            comptime!(FragmentWindow {
                ident: MatrixIdent::B,
                layout: rhs_spec.layout,
                edges: (k, n),
                k_offset: s * depth,
            }),
            rhs_spec.io,
        );
        def.execute_inplace(&a, &b, acc);
    }
}

/// [`mma`] with each factor's fragments loaded whole, every step of them, before any instruction.
#[cube]
fn mma_loaded_whole<A: Numeric, L: Numeric, R: Numeric>(
    this: &mut MmaData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] lhs_spec: MmaFragmentSpec,
    #[comptime] rhs_spec: MmaFragmentSpec,
    #[comptime] load: DeepLoad,
    #[comptime] shape: MmaShape,
) {
    let operands = lhs_spec.operands;
    let a = lhs.mma_operand::<L>(MatrixIdent::A, lhs_spec, load);
    let b = rhs.mma_operand::<R>(MatrixIdent::B, rhs_spec, load);

    match this.fragment_mut() {
        MmaFragment::Acc(acc) => match (a.fragment(), b.fragment()) {
            (MmaFragment::Lhs(af), MmaFragment::Rhs(bf)) => {
                mma_execute::<L, R, A>(af.at::<L>(), bf.at::<R>(), acc.at_mut::<A>(), shape)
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
                operands
                    .block_scaled()
                    .expect("MmaData::mma: block-scaled fragments are contracted under their form"),
                shape,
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

#[cube]
pub fn mma_operand<T: Numeric>(
    this: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] load: DeepLoad,
) -> MmaData {
    match &this.kind() {
        TileKind::PlaneTile(tile) => match tile {
            PlaneTile::Mma(data) => match data.fragment() {
                // A left factor held as an accumulator, a run of one.
                MmaFragment::Acc(_) => accumulator_as_a::<T>(tile, ident, spec),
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
        TileKind::PlanePartition(partition) => grid_as_a::<T>(partition, ident, spec),
        TileKind::Memory(_) => loaded_operand::<T>(this, ident, spec, load),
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
    #[comptime] spec: MmaFragmentSpec,
) -> MmaData {
    comptime!(assert!(
        ident == MatrixIdent::A,
        "Tile::mma_operand: an accumulator is reread as the A operand alone"
    ));
    let mut run = Sequence::<PlaneTile>::new();
    run.push(tile.clone());
    accumulators_as_a::<T>(&run, spec)
}

/// The grid of accumulators `partition`, one along `m`, reread as the `A` operand of one
/// instruction.
#[cube]
fn grid_as_a<T: Numeric>(
    partition: &PlanePartition,
    #[comptime] ident: MatrixIdent,
    #[comptime] spec: MmaFragmentSpec,
) -> MmaData {
    comptime!(assert!(
        ident == MatrixIdent::A
            && partition.tiles().0 == 1
            && spec.layout == MatrixLayout::RowMajor,
        "Tile::mma_operand: a grid of fragments is an operand only as accumulators \
         along the contraction, read as the A operand of one instruction"
    ));
    accumulators_as_a::<T>(partition.fragments(), spec)
}

/// A new `ident` fragment loaded from the memory window `this` is.
#[cube]
fn loaded_operand<T: Numeric>(
    this: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] load: DeepLoad,
) -> MmaData {
    let mut data = MmaData::operand::<T>(ident, spec);
    data.load_window::<T>(this, load);
    data
}

/// How a contraction loads its factors' fragments where they are deeper than its instruction:
/// in lane runs where both are memory windows and either holds packed codes under scales that are
/// not words, which only a lane run decodes as it loads, at any depth; in lane runs where either
/// lies in global memory, where whole loads pay; else a step at a time, which `ldmatrix` reads out
/// of shared memory and a factor already in fragments holds.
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
        match (
            lhs_window && rhs_window,
            packed_codes,
            lhs_shared && rhs_shared,
        ) {
            (true, true, _) => DeepLoad::CodeRuns,
            (true, false, false) => DeepLoad::LaneRuns,
            _ => DeepLoad::Steps,
        }
    })
}

/// Each factor's window layout: `A` row-major and `B` col-major when its trailing dimension is
/// contracted, the opposite otherwise.
pub fn window_layouts(lhs: &Space, rhs: &Space) -> (MatrixLayout, MatrixLayout) {
    (
        window_layout(lhs, rhs, [MatrixLayout::RowMajor, MatrixLayout::ColMajor]),
        window_layout(rhs, lhs, [MatrixLayout::ColMajor, MatrixLayout::RowMajor]),
    )
}

/// The layout of a factor spanning `own` against one spanning `other`: the first of `layouts`
/// where `other` spans its trailing dimension, the contracted one, the second otherwise.
fn window_layout(own: &Space, other: &Space, layouts: [MatrixLayout; 2]) -> MatrixLayout {
    if other.contains(own.dimension_at(own.rank() - 1)) {
        layouts[0]
    } else {
        layouts[1]
    }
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
