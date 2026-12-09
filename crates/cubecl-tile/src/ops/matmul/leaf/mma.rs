//! The manual-mma leaf: `acc += lhs · rhs` via
//! [`MmaDefinition::execute`](cubecl::cmma::MmaDefinition).

use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::plane::base::PlaneTileExpand;
use crate::tile::kind::plane::mma::accumulators_as_a;
use crate::tile::kind::plane::mma::base::{
    MmaFragmentExpand, load_fragment, mma_execute, register_lhs_size, register_rhs_size,
};
use crate::tile::kind::plane::mma::block_scaled::mma_execute_block_scaled;
use crate::tile::kind::plane::mma::lane_runs::instruction_depth;
use crate::tile::kind::plane::mma::steps::steps_decline;
use cubecl::cmma::{MatrixIdent, MatrixLayout, MmaDefinition};
use cubecl::prelude::*;

use crate::operand::packing::Packing;
use crate::ops::matmul::instruction::MmaShape;
use crate::ops::matmul::mma_io::MmaIo;
use crate::space::base::Space;
use crate::stage::pipeline::pipelining::{FragmentLoads, PipelineBoundary};
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::plane::base::{PlanePartition, PlaneTile};
use crate::tile::kind::plane::mma::base::{
    DeepLoad, FragmentWindow, MmaData, MmaFragment, MmaFragmentSpec,
};
use crate::tile::kind::plane::mma::widths::{NA, NL, NR};

/// [`MmaData::mma`]: `this += lhs · rhs`, `k` deep, through the manual-mma instruction, its
/// fragments loaded out of shared memory as `fragments` says.
#[cube]
pub fn mma<A: Numeric, L: Numeric, R: Numeric>(
    this: &mut MmaData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] k: usize,
    #[comptime] fragments: FragmentLoads,
) {
    let spec = comptime!(this.spec());
    let shape = comptime!(MmaShape { k, ..spec.shape });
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
    match this.fragment_mut() {
        MmaFragment::Acc(acc) => contract_into::<A, L, R>(
            lhs,
            rhs,
            acc.at_mut::<A>(),
            lhs_spec,
            rhs_spec,
            load,
            fragments,
        ),
        MmaFragment::Lhs(_)
        | MmaFragment::Rhs(_)
        | MmaFragment::LhsBlockScaled(..)
        | MmaFragment::RhsBlockScaled(..) => {
            panic!("MmaData::mma: the accumulator must carry the Acc role")
        }
    }
}

/// `acc += lhs · rhs`, a step at a time as its fragments load where the contraction
/// [`contracts_as_it_loads`] and `fragments` loads them ahead, else every step loaded whole first.
#[cube]
fn contract_into<A: Numeric, L: Numeric, R: Numeric>(
    lhs: &Tile,
    rhs: &Tile,
    acc: &mut Array<Vector<A, NA>>,
    #[comptime] lhs_spec: MmaFragmentSpec,
    #[comptime] rhs_spec: MmaFragmentSpec,
    #[comptime] load: DeepLoad,
    #[comptime] fragments: FragmentLoads,
) {
    let stepped = contracts_as_it_loads::<L, R>(lhs, rhs, lhs_spec, rhs_spec, load);
    match comptime!((stepped, fragments)) {
        (true, FragmentLoads::Ahead { steps_ahead }) => mma_as_it_loads::<A, L, R>(
            lhs,
            rhs,
            acc,
            lhs_spec,
            rhs_spec,
            steps_ahead,
            fragments.boundary(),
        ),
        _ => mma_loaded_whole::<A, L, R>(lhs, rhs, acc, lhs_spec, rhs_spec, load),
    }
}

/// Whether a contraction of `lhs · rhs`, loaded as `load` says, is a step at a time out of two
/// plain, unscaled shared-memory windows deeper than its instruction, under no block-scaled form:
/// the contraction whose steps can each load their own fragments, ahead of their instruction.
/// Each window is held to [`steps_decline`], the condition the whole load of its steps holds it to.
#[cube]
fn contracts_as_it_loads<L: Numeric, R: Numeric>(
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] lhs_spec: MmaFragmentSpec,
    #[comptime] rhs_spec: MmaFragmentSpec,
    #[comptime] load: DeepLoad,
) -> comptime_type!(bool) {
    let (lhs_memory, rhs_memory) = (lhs.is_memory(), rhs.is_memory());
    let (lhs_packing, rhs_packing) = (lhs.packing(), rhs.packing());
    let lhs_decline = steps_decline::<L>(lhs, MatrixIdent::A, lhs_spec.layout, lhs_spec.shape);
    let rhs_decline = steps_decline::<R>(rhs, MatrixIdent::B, rhs_spec.layout, rhs_spec.shape);
    comptime!(
        lhs_spec.operands.block_scaled().is_none()
            && load == DeepLoad::Steps
            && lhs_memory
            && rhs_memory
            && matches!(lhs_packing, Packing::Plain)
            && matches!(rhs_packing, Packing::Plain)
            && lhs_decline.is_none()
            && rhs_decline.is_none()
    )
}

/// `acc += lhs · rhs` out of two plain shared-memory windows `lhs_spec.shape.k` deep, an
/// instruction at a time, each step's fragments loaded `steps_ahead` steps before its instruction
/// into a ring of `steps_ahead + 1` slots of each factor, each instruction between two marks of
/// `boundary`: no load moves across one, and the unit holds the ring alone, rather
/// than every step of both factors.
#[cube]
fn mma_as_it_loads<A: Numeric, L: Numeric, R: Numeric>(
    lhs: &Tile,
    rhs: &Tile,
    acc: &mut Array<Vector<A, NA>>,
    #[comptime] lhs_spec: MmaFragmentSpec,
    #[comptime] rhs_spec: MmaFragmentSpec,
    #[comptime] steps_ahead: usize,
    boundary: PipelineBoundary,
) {
    let shape = lhs_spec.shape;
    let MmaShape { m, n, k } = shape;
    let depth = instruction_depth::<L>(shape);
    let def = MmaDefinition::<L, R, A>::new(m, n, depth);
    register_lhs_size::<L>(&MmaDefinition::<L, L, L>::new(m, n, depth));
    register_rhs_size::<R>(&MmaDefinition::<R, R, R>::new(m, n, depth));
    let a_vectors = def.vectors_per_lane(MatrixIdent::A);
    let b_vectors = def.vectors_per_lane(MatrixIdent::B);
    let ring = comptime!(FragmentRing::new(
        k / depth,
        depth,
        steps_ahead,
        (a_vectors, b_vectors)
    ));
    let mut a_ring = Array::<Vector<L, NL>>::new(ring.slot_count * ring.a_vector_count);
    let mut b_ring = Array::<Vector<R, NR>>::new(ring.slot_count * ring.b_vector_count);
    #[unroll]
    for step in 0..ring.ahead_step_count {
        load_step::<A, L, R>(
            lhs,
            rhs,
            &mut a_ring,
            &mut b_ring,
            &def,
            lhs_spec,
            rhs_spec,
            ring,
            step,
        );
    }
    #[unroll]
    for step in 0..ring.step_count {
        let loaded = step + ring.ahead_step_count;
        if loaded < ring.step_count {
            load_step::<A, L, R>(
                lhs,
                rhs,
                &mut a_ring,
                &mut b_ring,
                &def,
                lhs_spec,
                rhs_spec,
                ring,
                loaded,
            );
        }
        boundary.mark();
        let slots = ring.slots_of(step);
        let mut a = Array::<Vector<L, NL>>::new(ring.a_vector_count);
        let mut b = Array::<Vector<R, NR>>::new(ring.b_vector_count);
        #[unroll]
        for i in 0..ring.a_vector_count {
            a[i] = a_ring[slots.a_vector + i];
        }
        #[unroll]
        for i in 0..ring.b_vector_count {
            b[i] = b_ring[slots.b_vector + i];
        }
        def.execute_inplace(&a, &b, acc);
        boundary.mark();
    }
}

/// Where the fragments of each step of a contraction `step_count` instructions deep lie in the
/// rings [`mma_as_it_loads`] keeps, `ahead_step_count` steps loading while one is contracted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FragmentRing {
    /// The contraction's instructions.
    pub step_count: usize,
    /// The depth along `k` of one instruction.
    pub step_depth: usize,
    /// The steps loaded ahead of the one contracted, fewer than `step_count`.
    pub ahead_step_count: usize,
    /// The steps each ring holds.
    pub slot_count: usize,
    /// The vectors of the `A` factor's fragment, per step.
    pub a_vector_count: usize,
    /// The vectors of the `B` factor's fragment, per step.
    pub b_vector_count: usize,
}

/// The first vector of one step's fragment of each factor in its ring ([`FragmentRing::slots_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RingSlots {
    /// The first vector of the `A` fragment.
    pub a_vector: usize,
    /// The first vector of the `B` fragment.
    pub b_vector: usize,
}

impl FragmentRing {
    /// The ring of a contraction `step_count` instructions `step_depth` deep, loading
    /// `steps_ahead` of them ahead where it has that many after the first, with
    /// `(a, b)_vector_counts` vectors a step.
    pub fn new(
        step_count: usize,
        step_depth: usize,
        steps_ahead: usize,
        (a_vector_count, b_vector_count): (usize, usize),
    ) -> Self {
        let ahead_step_count = steps_ahead.min(step_count.saturating_sub(1));
        Self {
            step_count,
            step_depth,
            ahead_step_count,
            slot_count: ahead_step_count + 1,
            a_vector_count,
            b_vector_count,
        }
    }

    /// Where step `step`'s fragments lie in their rings: the slot its index wraps to.
    pub fn slots_of(&self, step: usize) -> RingSlots {
        let slot = step % self.slot_count;
        RingSlots {
            a_vector: slot * self.a_vector_count,
            b_vector: slot * self.b_vector_count,
        }
    }
}

/// Step `step`'s fragments of both factors, loaded into their slots of `a_ring` and `b_ring`.
#[cube]
fn load_step<A: Numeric, L: Numeric, R: Numeric>(
    lhs: &Tile,
    rhs: &Tile,
    a_ring: &mut Array<Vector<L, NL>>,
    b_ring: &mut Array<Vector<R, NR>>,
    def: &MmaDefinition<L, R, A>,
    #[comptime] lhs_spec: MmaFragmentSpec,
    #[comptime] rhs_spec: MmaFragmentSpec,
    #[comptime] ring: FragmentRing,
    #[comptime] step: usize,
) {
    let MmaShape { m, n, k } = lhs_spec.shape;
    let slots = ring.slots_of(step);
    let mut a = Array::<Vector<L, NL>>::new(ring.a_vector_count);
    load_fragment(
        lhs,
        &mut a,
        def,
        comptime!(FragmentWindow {
            ident: MatrixIdent::A,
            layout: lhs_spec.layout,
            edges: (m, k),
            k_offset: step * ring.step_depth,
        }),
        lhs_spec.io,
    );
    let mut b = Array::<Vector<R, NR>>::new(ring.b_vector_count);
    load_fragment(
        rhs,
        &mut b,
        def,
        comptime!(FragmentWindow {
            ident: MatrixIdent::B,
            layout: rhs_spec.layout,
            edges: (k, n),
            k_offset: step * ring.step_depth,
        }),
        rhs_spec.io,
    );
    #[unroll]
    for i in 0..ring.a_vector_count {
        a_ring[slots.a_vector + i] = a[i];
    }
    #[unroll]
    for i in 0..ring.b_vector_count {
        b_ring[slots.b_vector + i] = b[i];
    }
}

/// [`mma`] with each factor's fragments loaded whole, every step of them, before any instruction.
#[cube]
fn mma_loaded_whole<A: Numeric, L: Numeric, R: Numeric>(
    lhs: &Tile,
    rhs: &Tile,
    acc: &mut Array<Vector<A, NA>>,
    #[comptime] lhs_spec: MmaFragmentSpec,
    #[comptime] rhs_spec: MmaFragmentSpec,
    #[comptime] load: DeepLoad,
) {
    let shape = lhs_spec.shape;
    let operands = lhs_spec.operands;
    let a = lhs.mma_operand::<L>(MatrixIdent::A, lhs_spec, load);
    let b = rhs.mma_operand::<R>(MatrixIdent::B, rhs_spec, load);

    match (a.fragment(), b.fragment()) {
        (MmaFragment::Lhs(af), MmaFragment::Rhs(bf)) => {
            mma_execute::<L, R, A>(af.at::<L>(), bf.at::<R>(), acc, shape)
        }
        (MmaFragment::LhsBlockScaled(af, a_scales), MmaFragment::RhsBlockScaled(bf, b_scales)) => {
            mma_execute_block_scaled::<A>(
                af,
                a_scales,
                bf,
                b_scales,
                acc,
                operands
                    .block_scaled()
                    .expect("MmaData::mma: block-scaled fragments are contracted under their form"),
                shape,
            )
        }
        _ => panic!(
            "MmaData::mma: operands must carry the Lhs/Rhs roles, both block-scaled or neither"
        ),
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
                MmaFragment::Acc(_) => accumulator_as_a::<T>(data, ident, spec),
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

/// The one accumulator `data`, reread as a run of one as the `A` operand.
#[cube]
fn accumulator_as_a<T: Numeric>(
    data: &MmaData,
    #[comptime] ident: MatrixIdent,
    #[comptime] spec: MmaFragmentSpec,
) -> MmaData {
    comptime!(assert!(
        ident == MatrixIdent::A,
        "Tile::mma_operand: an accumulator is reread as the A operand alone"
    ));
    let mut run = Sequence::<MmaData>::new();
    run.push(data.clone());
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
    accumulators_as_a::<T>(partition.mma_fragments(), spec)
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
mod ring_tests {
    use super::{FragmentRing, RingSlots};

    /// Each step lands in the slot its index wraps to, the ring holding one step more than it
    /// loads ahead.
    #[test]
    fn a_step_lands_in_its_wrapped_slot() {
        let ring = FragmentRing::new(8, 16, 1, (4, 2));
        let slots = |a_vector, b_vector| RingSlots { a_vector, b_vector };
        assert_eq!(
            [
                ring.slots_of(0),
                ring.slots_of(1),
                ring.slots_of(2),
                ring.slots_of(3)
            ],
            [slots(0, 0), slots(4, 2), slots(0, 0), slots(4, 2)]
        );
    }

    /// A contraction loads ahead no further than its last step.
    #[test]
    fn ahead_stops_at_the_last_step() {
        assert_eq!(FragmentRing::new(2, 16, 5, (4, 4)).ahead_step_count, 1);
        assert_eq!(FragmentRing::new(1, 16, 3, (4, 4)).ahead_step_count, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::dimension::Dimension;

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
