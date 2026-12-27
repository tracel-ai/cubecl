//! `c.mm(a, b)` and `c.mma(a, b)` at a final tile, each descending to its leaf through
//! [`Descent::contract`].

use crate::ops::matmul::leaf::mma::{deep_load, mma_operand};
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::plane::base::PlaneTileExpand;
use crate::tile::kind::plane::mma::block_scaled::assert_block_scaled;
use crate::tile::kind::plane::mma::lane_runs::{lane_run_steps, loads_one_deep_run};
use cubecl::cmma::{MatrixIdent, MatrixLayout};
use cubecl::prelude::*;

use crate::algebra::semiring::Semiring;
use crate::dialect::MmaOp;
use crate::operand::packing::Packing;
use crate::ops::matmul::descent::Descent;
use crate::ops::matmul::instruction::{BlockScaledOperands, Instruction, MmaShape};
use crate::ops::matmul::leaf::memory::gather;
use crate::ops::matmul::leaf::scale::Side;
use crate::ops::matmul::leaf::{FragmentRead, window_layouts};
use crate::ops::matmul::mma_io::MmaIo;
use crate::ops::matmul::software_matmul::SoftwareMatmul;
use crate::space::base::Space;
use crate::space::extent::Shape;
use crate::space::matrix::{MatrixDimensions, NoMatrix};
use crate::stage::pipeline::pipelining::FragmentLoads;
use crate::tile::accumulator::accumulate_view::InitFrom;
use crate::tile::base::Tile;
use crate::tile::cell_scales::CellScales;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::{AddressSpace, Memory, WindowContraction};
use crate::tile::kind::plane::base::{PlanePartition, PlaneTile};
use crate::tile::kind::plane::cmma::CmmaData;
use crate::tile::kind::plane::mma::base::{DeepLoad, MmaData, MmaFragmentSpec};
use crate::tile::kind::plane::registers::RegisterData;
use crate::tile::kind::plane::wgmma::WgmmaData;

#[cube]
pub fn mm(this: &mut Tile, lhs: &Tile, rhs: &Tile, #[comptime] fragments: FragmentLoads) {
    let in_memory = this.is_memory();
    if comptime!(in_memory) {
        mm_into_window(this, lhs, rhs, fragments)
    } else {
        reset_then_mma(this, lhs, rhs, fragments)
    }
}

/// [`mm`] into a memory window: its first contraction seeds it with the semiring's identity,
/// every later one adds to it.
#[cube]
fn mm_into_window(this: &mut Tile, lhs: &Tile, rhs: &Tile, #[comptime] fragments: FragmentLoads) {
    // A clone holds the same window: reading it reads `this`.
    let acc = this.clone();
    let contraction = match &acc.kind() {
        TileKind::Memory(g) => g.stated_contraction(),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::mm: only a memory window states its contraction")
        }
    };
    let semiring = contraction.semiring;
    let init_from = this.request_init_from(comptime!(InitFrom::Identity));
    let define!(Served) = this.element();
    match comptime!(init_from) {
        InitFrom::Identity => {}
        InitFrom::Cell => this.init_identity::<Served>(comptime!(semiring.add())),
    }
    mma(this, lhs, rhs, fragments);
    this.request_init_from(comptime!(InitFrom::Cell));
}

/// [`mm`] into a plane-resident accumulator: back to its identity, then contracted into.
#[cube]
fn reset_then_mma(this: &mut Tile, lhs: &Tile, rhs: &Tile, #[comptime] fragments: FragmentLoads) {
    this.reset();
    mma(this, lhs, rhs, fragments);
}

#[cube]
pub fn dequantized(this: &Tile, operand: &Tile, #[comptime] element: ElemType) -> Tile {
    let (quantized, packing) = (operand.quantized(), operand.packing());
    let decodes = comptime!(quantized || !packing.as_stored());
    let mma = contracts_through_mma(this);
    if comptime!(!decodes || mma) {
        operand.clone()
    } else {
        decoded_for_fragments(this, operand, element)
    }
}

/// [`dequantized`] for an operand the accumulator's fragments read decoded.
#[cube]
fn decoded_for_fragments(this: &Tile, operand: &Tile, #[comptime] element: ElemType) -> Tile {
    let out = comptime!(this.placement().space.clone());
    let define!(Target) = element;
    match &this.kind() {
        TileKind::PlanePartition(partition) => {
            decoded_for_grid::<Target>(this, operand, partition, &out)
        }
        TileKind::PlaneTile(fragment) => fragment_for::<Target>(operand, fragment, &out),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::dequantized: an operand is dequantized for the fragments it meets")
        }
    }
}

/// [`dequantized`] for the grid of fragments `partition` that `this` holds.
#[cube]
fn decoded_for_grid<T: Numeric>(
    this: &Tile,
    operand: &Tile,
    partition: &PlanePartition,
    #[comptime] out: &Space,
) -> Tile {
    let own = comptime!(operand.placement().space.clone());
    let grid = partition.grid();
    let fragment = partition.fragment_instruction();
    // A manual-mma sum returned above: this one's fragments are the fragment API's,
    // which load no deeper than their instruction.
    match comptime!(Descent::of(
        grid,
        fragment,
        false,
        &this.placement(),
        &own,
        &own
    )) {
        Descent::Here => fragment_for::<T>(operand, &partition.at(0usize, 0usize), out),
        Descent::Cells(instruction) => {
            PlanePartition::operand::<T>(operand, this, instruction, DeepLoad::Steps)
        }
        Descent::Steps(instruction) => match comptime!(instruction) {
            Instruction::Cmma => operand.landed::<T>(comptime!(Side::of(&own, out)), out),
            Instruction::Mma { .. } | Instruction::Registers { .. } | Instruction::Wgmma => {
                panic!(
                    "Tile::dequantized: a grid that steps its contraction through \
                     manual-mma fragments holds each region's operand only while it \
                     contracts; walk the regions and dequantize each one into the \
                     accumulator's region"
                )
            }
        },
    }
}

/// This operand as the fragment the one-fragment `acc`'s leaf loads it into, at `T`.
#[cube]
fn fragment_for<T: Numeric>(this: &Tile, acc: &PlaneTile, #[comptime] out: &Space) -> Tile {
    let fragment = match acc {
        PlaneTile::Cmma(_) => cmma_fragment_for::<T>(this, out),
        PlaneTile::Mma(_) => panic!(
            "Tile::dequantized: a manual-mma sum decodes its factor as its contraction loads it"
        ),
        PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => panic!(
            "Tile::dequantized: a register block and a plane group MMA read their operands \
             where they lie"
        ),
    };
    Tile::new::<T>(
        TileKind::new_PlaneTile(fragment),
        comptime!(this.placement().clone()),
    )
}

/// This operand loaded into a cmma fragment at `T`, on the side of the product it fills against
/// `out`.
#[cube]
fn cmma_fragment_for<T: Numeric>(this: &Tile, #[comptime] out: &Space) -> PlaneTile {
    let own = comptime!(this.placement().space.clone());
    let side = comptime!(Side::of(&own, out));
    let ident = comptime!(match side {
        Side::Lhs => MatrixIdent::A,
        Side::Rhs => MatrixIdent::B,
    });
    let order = this.stage_order();
    let read = comptime!(FragmentRead::new(side, &own, out, order));
    let fragment = this.cmma_fragment::<T>(ident, read.clone());
    PlaneTile::new_Cmma(CmmaData::holding::<T>(
        fragment,
        ident,
        read.layout,
        comptime!((read.m, read.n)),
    ))
}

#[cube]
pub fn mma(this: &mut Tile, lhs: &Tile, rhs: &Tile, #[comptime] fragments: FragmentLoads) {
    intrinsic!(|scope| MmaOp::trace(scope, |scope| {
        contract::expand(scope, this, lhs, rhs, fragments)
    }))
}

/// [`mma`](Tile::mma)'s contraction, as tracing writes it inside the op.
#[cube]
fn contract(this: &mut Tile, lhs: &Tile, rhs: &Tile, #[comptime] fragments: FragmentLoads) {
    let lhs = this.read_following_sum(lhs);
    let rhs = this.read_following_sum(rhs);
    let reversed = factors_reversed(&*this, &lhs, &rhs);
    if reversed {
        mma_in_order(this, &rhs, &lhs, fragments)
    } else {
        mma_in_order(this, &lhs, &rhs, fragments)
    }
}

/// Whether this accumulator's contraction of `lhs · rhs` takes `rhs` as its instruction's `A`:
/// the factor carrying the accumulator's rows fills `A`, whichever order they are handed over in.
#[cube]
fn factors_reversed(this: &Tile, lhs: &Tile, rhs: &Tile) -> comptime_type!(bool) {
    let mma = contracts_through_mma(this);
    let cmma = contracts_through_cmma(this);
    comptime!({
        let lhs_side = Side::of(&lhs.placement().space, &this.placement().space);
        let rhs_side = Side::of(&rhs.placement().space, &this.placement().space);
        lhs_side == Side::Rhs && (mma || cmma && rhs_side == Side::Lhs)
    })
}

/// The factor of `lhs · rhs` on `side`, loaded into the fragments this accumulator's
/// [`mma`](Tile::mma) of them loads it into, at the element that contraction decodes it at; the
/// factor as it is where the contraction loads neither a fragment grid nor a single manual-MMA
/// fragment of its own. What a kernel issues ahead of the contraction, handing `mma` the fragments
/// of both factors after.
#[cube]
pub fn factor_fragments(this: &Tile, lhs: &Tile, rhs: &Tile, #[comptime] side: Side) -> Tile {
    let lhs = this.read_following_sum(lhs);
    let rhs = this.read_following_sum(rhs);
    let reversed = factors_reversed(this, &lhs, &rhs);
    // As `mma_in_order` takes them: `a` fills the instruction's `A`.
    let (a, b) = if comptime!(reversed) {
        (rhs.clone(), lhs.clone())
    } else {
        (lhs.clone(), rhs.clone())
    };
    let in_a = comptime!((side == Side::Lhs) != reversed);
    let (a_element, b_element) = read_elements(this, &a, &b);
    let define!(A) = a_element;
    let define!(B) = b_element;
    let descent = Descent::of_tile(this, &a, &b);
    let a_plain = unscaled_if_stage_block_scaled(&a);
    let b_plain = unscaled_if_stage_block_scaled(&b);
    let loaded = match comptime!(descent) {
        Descent::Cells(instruction) => {
            factor_fragments_in_cells::<A, B>(this, &a_plain, &b_plain, instruction, in_a)
        }
        Descent::Here => factor_fragment_here::<A, B>(this, &a_plain, &b_plain, in_a),
        Descent::Steps(_) => select_factor(&a_plain, &b_plain, in_a),
    };
    if in_a {
        with_stage_block_scales(loaded, &a)
    } else {
        with_stage_block_scales(loaded, &b)
    }
}

/// [`factor_fragments`] over a multi-fragment grid (`Descent::Cells`).
#[cube]
fn factor_fragments_in_cells<A: Numeric, B: Numeric>(
    this: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] instruction: Instruction,
    #[comptime] in_a: bool,
) -> Tile {
    let load = deep_load(a, b);
    // The fragments carry the split they were decoded under, for `mma` to check.
    if in_a {
        PlanePartition::operand::<A>(a, this, instruction, load).decoded_as(a)
    } else {
        let keys = a.rhs_keys();
        PlanePartition::operand::<B>(b, this, comptime!(instruction.reading_keys(keys)), load)
            .decoded_as(b)
    }
}

/// [`factor_fragments`] for a single accumulator (`Descent::Here`): loads one manual-MMA operand
/// fragment when both factors lie in memory so `deep_load` preserves `CodeRuns` for packed
/// operands, and returns the factor unchanged otherwise.
#[cube]
fn factor_fragment_here<A: Numeric, B: Numeric>(
    this: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] in_a: bool,
) -> Tile {
    let (a_mem, b_mem) = (a.is_memory(), b.is_memory());
    if comptime!(a_mem && b_mem) {
        factor_fragment_of_kind::<A, B>(this, a, b, in_a)
    } else {
        select_factor(a, b, in_a)
    }
}

/// [`factor_fragment_here`] dispatched on `this`'s tile kind.
#[cube]
fn factor_fragment_of_kind<A: Numeric, B: Numeric>(
    this: &Tile,
    a: &Tile,
    b: &Tile,
    #[comptime] in_a: bool,
) -> Tile {
    match &this.kind() {
        TileKind::PlaneTile(tile) => factor_plane_tile_here::<A, B>(tile, a, b, in_a),
        TileKind::PlanePartition(partition) => factor_partition_here::<A, B>(partition, a, b, in_a),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => select_factor(a, b, in_a),
    }
}

/// [`factor_fragment_here`] on a `1 × 1` manual-MMA partition; non-MMA partitions return the
/// factor unchanged.
#[cube]
fn factor_partition_here<A: Numeric, B: Numeric>(
    partition: &PlanePartition,
    a: &Tile,
    b: &Tile,
    #[comptime] in_a: bool,
) -> Tile {
    let mma = partition.contracts_through_mma();
    if comptime!(mma) {
        factor_plane_tile_here::<A, B>(&partition.fragment(), a, b, in_a)
    } else {
        select_factor(a, b, in_a)
    }
}

/// [`factor_fragment_here`] on one plane tile.
#[cube]
fn factor_plane_tile_here<A: Numeric, B: Numeric>(
    tile: &PlaneTile,
    a: &Tile,
    b: &Tile,
    #[comptime] in_a: bool,
) -> Tile {
    match tile {
        PlaneTile::Mma(d) => load_mma_factor::<A, B>(d, a, b, in_a),
        PlaneTile::Cmma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => {
            select_factor(a, b, in_a)
        }
    }
}

/// Loads `a` (when `in_a`) or `b` into one `PlaneTile::Mma` fragment matching `d`.
#[cube]
fn load_mma_factor<A: Numeric, B: Numeric>(
    d: &MmaData,
    a: &Tile,
    b: &Tile,
    #[comptime] in_a: bool,
) -> Tile {
    let spec = comptime!(d.spec());
    let shape = spec.shape;
    let (lhs_layout, rhs_layout) =
        comptime!(window_layouts(&a.placement().space, &b.placement().space,));
    let load = deep_load(a, b);
    let form = spec.operands.block_scaled();
    if in_a {
        load_mma_lhs_factor::<A>(a, form, spec, shape, lhs_layout, load)
    } else {
        load_mma_rhs_factor::<B>(a, b, form, spec, shape, rhs_layout, load)
    }
}

/// Loads `a` into a `MatrixIdent::A` manual-MMA fragment.
#[cube]
fn load_mma_lhs_factor<A: Numeric>(
    a: &Tile,
    #[comptime] form: Option<BlockScaledOperands>,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] shape: MmaShape,
    #[comptime] layout: MatrixLayout,
    #[comptime] load: DeepLoad,
) -> Tile {
    assert_block_scaled_in_memory::<A>(a, form, MatrixIdent::A, shape);
    let steps = lane_run_steps::<A>(shape);
    let run = loads_one_deep_run::<A>(a, MatrixIdent::A, layout, shape, load);
    refuse_factor_for_mma_where(a, comptime!(form.is_none() && steps == 1 && !run));
    let lhs_spec = comptime!(MmaFragmentSpec {
        shape,
        layout,
        ..spec
    });
    let data = mma_operand::<A>(a, MatrixIdent::A, lhs_spec, load);
    Tile::new::<A>(
        TileKind::new_PlaneTile(PlaneTile::new_Mma(data)),
        comptime!(a.placement().clone()),
    )
    .decoded_as(a)
}

/// Loads `b` into a `MatrixIdent::B` manual-MMA fragment, carrying `a`'s key order.
#[cube]
fn load_mma_rhs_factor<B: Numeric>(
    a: &Tile,
    b: &Tile,
    #[comptime] form: Option<BlockScaledOperands>,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] shape: MmaShape,
    #[comptime] layout: MatrixLayout,
    #[comptime] load: DeepLoad,
) -> Tile {
    assert_block_scaled_in_memory::<B>(b, form, MatrixIdent::B, shape);
    let steps = lane_run_steps::<B>(shape);
    let run = loads_one_deep_run::<B>(b, MatrixIdent::B, layout, shape, load);
    refuse_factor_for_mma_where(b, comptime!(form.is_none() && steps == 1 && !run));
    let keys = a.rhs_keys();
    let rhs_spec = comptime!(MmaFragmentSpec {
        shape,
        layout,
        io: MmaIo {
            rhs_keys: keys,
            ..spec.io
        },
        ..spec
    });
    let data = mma_operand::<B>(b, MatrixIdent::B, rhs_spec, load);
    Tile::new::<B>(
        TileKind::new_PlaneTile(PlaneTile::new_Mma(data)),
        comptime!(b.placement().clone()),
    )
    .decoded_as(b)
}

/// Returns `a` when `in_a` and `b` otherwise.
#[cube]
fn select_factor(a: &Tile, b: &Tile, #[comptime] in_a: bool) -> Tile {
    if in_a { a.clone() } else { b.clone() }
}

/// The element a factor read at `own.0` decodes at against one read at `other.0`, each with
/// whether it reads as stored: a manual-mma instruction (`mma`) multiplies two factors of one
/// element, so a packed factor against a plain one decodes at that one's.
fn decoded_against(mma: bool, own: (ElemType, bool), other: (ElemType, bool)) -> ElemType {
    if mma && !own.1 && other.1 {
        other.0
    } else {
        own.0
    }
}

/// [`mma`](Tile::mma) with `lhs` filling the instruction's `A`.
#[cube]
fn mma_in_order(this: &mut Tile, lhs: &Tile, rhs: &Tile, #[comptime] fragments: FragmentLoads) {
    let mma = contracts_through_mma(&*this);
    refuse_misplaced_for_mma(&*this, lhs, rhs, mma);
    let (lhs_element, rhs_element) = read_elements(&*this, lhs, rhs);
    let define!(Served) = this.element();
    let define!(Lhs) = lhs_element;
    let define!(Rhs) = rhs_element;
    let stored = reads_codes_as_stored(&*this);
    let lhs_has_scales = carries_stage_block_scales(lhs);
    let rhs_has_scales = carries_stage_block_scales(rhs);
    let lhs_scaled = comptime!(mma && !stored && lhs_has_scales);
    let rhs_scaled = comptime!(mma && !stored && rhs_has_scales);
    match comptime!((lhs_scaled, rhs_scaled)) {
        (true, false) => Descent::contract_scaled::<Served, Lhs, Rhs>(
            this,
            &lhs.unscaled(),
            rhs,
            lhs,
            fragments,
        ),
        (false, true) => Descent::contract_scaled::<Served, Lhs, Rhs>(
            this,
            lhs,
            &rhs.unscaled(),
            rhs,
            fragments,
        ),
        (false, false) => Descent::contract::<Served, Lhs, Rhs>(this, lhs, rhs, fragments),
        (true, true) => {
            panic!("Tile::mma: at most one operand may carry per-step staged block scales")
        }
    }
}

/// Whether `operand` is a plain tile carrying staged block scales to apply to each manual-mma
/// step's partial sum.
#[cube]
fn carries_stage_block_scales(operand: &Tile) -> comptime_type!(bool) {
    let packing = operand.packing();
    let scaled = operand.carried_scales().scaled();
    comptime!(matches!(packing, Packing::Plain) && scaled)
}

/// `operand` with its staged block scales stripped when [`carries_stage_block_scales`] holds, so
/// fragment loads see plain unscaled values.
#[cube]
fn unscaled_if_stage_block_scaled(operand: &Tile) -> Tile {
    let scaled = carries_stage_block_scales(operand);
    if comptime!(scaled) {
        operand.unscaled()
    } else {
        operand.clone()
    }
}

/// Copies `source`'s carried scales onto `tile` when `source` carries staged block scales, so
/// preloaded fragments keep their block scales for the subsequent `mma` call.
#[cube]
fn with_stage_block_scales(tile: Tile, source: &Tile) -> Tile {
    intrinsic!(|scope| {
        let plain = matches!(
            source.clone().__expand_packing_method(scope),
            Packing::Plain
        );
        if plain && source.carried_scales().scaled() {
            tile.with_factor(source.carried_scales().clone())
        } else {
            tile
        }
    })
}

/// The elements this accumulator's contraction reads `lhs` and `rhs` at, `lhs` filling the
/// instruction's `A`: their codes as stored where the instruction reads them so, else each
/// factor's read element, a packed one decoded at the other's against a manual-mma instruction.
#[cube]
fn read_elements(this: &Tile, lhs: &Tile, rhs: &Tile) -> comptime_type!((ElemType, ElemType)) {
    let stored = reads_codes_as_stored(this);
    let mma = contracts_through_mma(this);
    let (lhs_read, rhs_read) = (lhs.read_element(), rhs.read_element());
    let (lhs_packing, rhs_packing) = (lhs.packing(), rhs.packing());
    comptime!({
        let lhs_pair = (lhs_read, lhs_packing.as_stored());
        let rhs_pair = (rhs_read, rhs_packing.as_stored());
        match stored {
            true => (lhs.element(), rhs.element()),
            false => (
                decoded_against(mma, lhs_pair, rhs_pair),
                decoded_against(mma, rhs_pair, lhs_pair),
            ),
        }
    })
}

/// Refuses factors out of place for an accumulator contracting through the manual-mma
/// instruction, which takes its factors by position.
#[cube]
fn refuse_misplaced_for_mma(this: &Tile, lhs: &Tile, rhs: &Tile, #[comptime] mma: bool) {
    if mma {
        comptime!(Side::refuse_misplaced(
            &lhs.placement().space,
            &rhs.placement().space,
            &this.placement().space
        ));
    }
}

/// Whether this accumulator's fragments contract through the vendor's fragment API.
#[cube]
fn contracts_through_cmma(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::PlaneTile(tile) => is_cmma(tile.instruction()),
        TileKind::PlanePartition(partition) => is_cmma(partition.fragment_instruction()),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// Whether `instruction` is the vendor's fragment API.
#[cube]
fn is_cmma(#[comptime] instruction: Instruction) -> comptime_type!(bool) {
    comptime!(instruction == Instruction::Cmma)
}

/// Whether this accumulator's fragments contract through the device's manual MMA.
#[cube]
fn contracts_through_mma(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::PlaneTile(tile) => tile.contracts_through_mma(),
        TileKind::PlanePartition(partition) => partition.contracts_through_mma(),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// Whether this accumulator's contraction decodes its factors' packed codes as its fragments load
/// them: through the manual MMA, unless the instruction reads them as stored.
#[cube]
pub fn decodes_codes_as_loaded(this: &Tile) -> comptime_type!(bool) {
    let mma = contracts_through_mma(this);
    let stored = reads_codes_as_stored(this);
    comptime!(mma && !stored)
}

/// Whether this accumulator's fragments read their factors' packed codes as stored; a memory
/// window decodes them.
#[cube]
fn reads_codes_as_stored(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::PlaneTile(tile) => tile.reads_codes_as_stored(),
        TileKind::PlanePartition(partition) => partition.reads_codes_as_stored(),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

#[cube]
pub fn reset(this: &mut Tile) {
    // A clone holds the same fragments: reading it reads `this`.
    let acc = this.clone();
    let semiring = match &acc.kind() {
        TileKind::PlaneTile(t) => t.semiring(),
        TileKind::PlanePartition(p) => p.semiring(),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::reset: only a plane-resident accumulator has an identity to return to")
        }
    };
    let define!(Served) = this.element();
    this.init_identity::<Served>(comptime!(semiring.add()));
}

#[cube]
pub fn commit(this: &Tile) -> Pending<()> {
    let define!(Served) = this.element();
    match &this.kind() {
        TileKind::PlanePartition(p) => p.fragment().commit::<Served>(),
        TileKind::PlaneTile(t) => t.commit::<Served>(),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::commit: only a plane group's accumulator contracts asynchronously")
        }
    }
}

#[cube]
pub fn accumulating(
    this: &Tile,
    #[comptime] matmul: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) -> Tile {
    match &this.kind() {
        TileKind::Memory(g) => window_accumulating(this, g, matmul, semiring),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => panic!(
            "Tile::accumulating: a memory window states how it is contracted into; a \
             plane-resident accumulator states it when opened (Tile::accumulator)"
        ),
    }
}

/// [`accumulating`] for the memory window `g` that `this` is.
#[cube]
fn window_accumulating(
    this: &Tile,
    g: &Memory,
    #[comptime] matmul: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) -> Tile {
    let mut g = g.clone();
    g.set_contraction(comptime!(WindowContraction { matmul, semiring }));
    Tile::from_parts(
        TileKind::new_Memory(g),
        this.carried_scales().clone(),
        comptime!(this.placement().clone()),
        comptime!(this.element()),
    )
}

/// Contract `this` plane tile, each factor times whatever scales it carries.
#[cube]
pub fn plane_tile_mma<E: Numeric, EL: Numeric, ER: Numeric>(
    this: &mut PlaneTile,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
    #[comptime] fragments: FragmentLoads,
    #[comptime] load: Option<DeepLoad>,
) {
    match this {
        PlaneTile::Cmma(d) => cmma_mma::<E, EL, ER>(d, lhs, rhs, out),
        PlaneTile::Mma(d) => manual_mma::<E, EL, ER>(d, lhs, rhs, out, fragments, load),
        PlaneTile::Wgmma(d) => wgmma_mma::<E, EL, ER>(d, lhs, rhs, out),
        PlaneTile::Registers(d) => registers_mma::<E, EL, ER>(d, lhs, rhs, out),
    }
}

/// Contract `lhs · rhs` into a temporary zeroed manual-mma fragment, scale it by `scales`, and
/// accumulate into `this` in place.
#[cube]
pub fn plane_tile_mma_scaled<E: Numeric, EL: Numeric, ER: Numeric>(
    this: &mut PlaneTile,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
    #[comptime] fragments: FragmentLoads,
    #[comptime] load: Option<DeepLoad>,
    scales: &mut CellScales,
    #[comptime] origin: (usize, usize),
) {
    match this {
        PlaneTile::Mma(d) => {
            let spec = d.spec();
            let mut partial = MmaData::acc::<E>(spec);
            partial.zero::<E>();
            manual_mma::<E, EL, ER>(&mut partial, lhs, rhs, out, fragments, load);
            d.add_scaled::<E>(&partial, scales, origin);
        }
        PlaneTile::Cmma(_) | PlaneTile::Wgmma(_) | PlaneTile::Registers(_) => {
            panic!("Tile::mma_scaled: only a manual-mma accumulator scales each step's partial sum")
        }
    }
}

/// [`plane_tile_mma`] into a register block, from a held register block or from memory.
#[cube]
fn registers_mma<E: Numeric, EL: Numeric, ER: Numeric>(
    d: &mut RegisterData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
) {
    match &lhs.kind() {
        TileKind::PlaneTile(block) => registers_mma_plane_tile::<E, EL, ER>(d, block, rhs),
        TileKind::PlanePartition(block) => {
            registers_mma_plane_tile::<E, EL, ER>(d, &block.fragment(), rhs)
        }
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => registers_mma_from_memory::<E, EL, ER>(d, lhs, rhs, out),
    }
}

/// [`registers_mma`] from a held register-block tile `block`.
#[cube]
fn registers_mma_plane_tile<E: Numeric, EL: Numeric, ER: Numeric>(
    d: &mut RegisterData,
    block: &PlaneTile,
    rhs: &Tile,
) {
    match block {
        PlaneTile::Registers(block) => d.mma_block::<E, EL, ER>(block, rhs),
        PlaneTile::Cmma(_) | PlaneTile::Mma(_) | PlaneTile::Wgmma(_) => {
            panic!("mma: a register block contracts a register block it holds, or memory")
        }
    }
}

/// [`plane_tile_mma`] into a cmma fragment.
#[cube]
fn cmma_mma<E: Numeric, EL: Numeric, ER: Numeric>(
    d: &mut CmmaData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
) {
    let (lhs_window, rhs_window) = comptime!(window_layouts(
        &lhs.placement().space,
        &rhs.placement().space
    ));
    let lhs_along_m = read_col_major(lhs, lhs_window);
    let rhs_along_k = read_col_major(rhs, rhs_window);
    strided_2d(lhs, rhs, out, lhs_along_m, rhs_along_k);
    d.mma::<E, EL, ER>(lhs, rhs, out)
}

/// The depth one call of the manual-mma fragment `d` contracts against the left factor `lhs`
/// into `out`: a left factor held as a run of accumulators along the contraction is as deep as
/// the run, one instruction a call
/// ([`MmaData::from_accumulators_as_a`](crate::tile::kind::plane::mma::MmaData::from_accumulators_as_a)); every other
/// factor contracts at the leaf the accumulator was opened at.
#[cube]
fn manual_mma_depth(d: &MmaData, lhs: &Tile, #[comptime] out: &Space) -> comptime_type!(usize) {
    match &lhs.kind() {
        TileKind::PlanePartition(_) => {
            comptime!(lhs.placement().space.shape().contracted_extent(out.shape()))
        }
        TileKind::PlaneTile(_)
        | TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(d.k()),
    }
}

/// [`plane_tile_mma`] into a manual-mma fragment.
///
/// The manual-mma instruction reads registers, where a scaled factor cannot land, unless the
/// device's block-scaled instruction takes the scales beside the values, or a fragment deeper
/// than its instruction decodes them into its registers as it loads, a step at a time out of
/// shared memory ([`steps`](crate::tile::kind::plane::mma::steps)) or in lane runs out of global
/// memory ([`lane_runs`](crate::tile::kind::plane::mma::lane_runs)), each of which says why where
/// it cannot.
#[cube]
fn manual_mma<E: Numeric, EL: Numeric, ER: Numeric>(
    d: &mut MmaData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
    #[comptime] fragments: FragmentLoads,
    #[comptime] load: Option<DeepLoad>,
) {
    let (m, n) = comptime!((d.m(), d.n()));
    let k = manual_mma_depth(&*d, lhs, out);
    let shape = comptime!(MmaShape::new(m, n, k));
    let form = comptime!(d.operands().block_scaled());
    assert_block_scaled_in_memory::<EL>(lhs, form, MatrixIdent::A, shape);
    assert_block_scaled_in_memory::<ER>(rhs, form, MatrixIdent::B, shape);
    let steps = lane_run_steps::<EL>(shape);
    let default_load = deep_load(lhs, rhs);
    let load = comptime!(load.unwrap_or(default_load));
    let (lhs_layout, rhs_layout) = comptime!(window_layouts(
        &lhs.placement().space,
        &rhs.placement().space
    ));
    // A factor one instruction deep decodes its scales only in a lane run.
    let lhs_run = loads_one_deep_run::<EL>(lhs, MatrixIdent::A, lhs_layout, shape, load);
    let rhs_run = loads_one_deep_run::<ER>(rhs, MatrixIdent::B, rhs_layout, shape, load);
    let refuses = comptime!(form.is_none() && steps == 1);
    refuse_factor_for_mma_where(lhs, comptime!(refuses && !lhs_run));
    refuse_factor_for_mma_where(rhs, comptime!(refuses && !rhs_run));
    flattened_k(lhs, rhs, out);
    d.mma::<E, EL, ER>(lhs, rhs, k, fragments, load)
}

/// Asserts that `factor` fits the block-scaled instruction `form`, where there is one and
/// `factor` lies in memory.
///
/// An operand already in fragments was held to the instruction as it loaded
/// (`PlanePartition::operand`), and a fragment no longer states its storage.
#[cube]
fn assert_block_scaled_in_memory<F: Numeric>(
    factor: &Tile,
    #[comptime] form: Option<BlockScaledOperands>,
    #[comptime] ident: MatrixIdent,
    #[comptime] shape: MmaShape,
) {
    let in_memory = factor.is_memory();
    if comptime!(form.is_some() && in_memory) {
        assert_block_scaled::<F>(factor, form.unwrap(), ident, shape);
    }
}

/// Refuses a scaled `factor` into a manual-mma fragment where `refuses`.
#[cube]
fn refuse_factor_for_mma_where(factor: &Tile, #[comptime] refuses: bool) {
    if refuses {
        factor.refuse_factor("PlaneTile::Mma")
    }
}

/// [`plane_tile_mma`] into a plane group's MMA accumulator.
#[cube]
fn wgmma_mma<E: Numeric, EL: Numeric, ER: Numeric>(
    d: &mut WgmmaData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
) {
    lhs.refuse_factor("PlaneTile::Wgmma");
    rhs.refuse_factor("PlaneTile::Wgmma");
    d.mma::<E, EL, ER>(lhs, rhs, out)
}

/// [`plane_tile_mma`] into a register block, from factors it does not hold.
#[cube]
fn registers_mma_from_memory<E: Numeric, EL: Numeric, ER: Numeric>(
    d: &mut RegisterData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
) {
    let gathers = gather::needs_gather(lhs, rhs);
    if comptime!(gathers) {
        gather::contract_held::<E, EL, ER>(d, lhs, rhs, out)
    } else {
        registers_mma_from_matrices::<E, EL, ER>(d, lhs, rhs, out)
    }
}

/// [`registers_mma_from_memory`] of factors each read as one matrix.
#[cube]
fn registers_mma_from_matrices<E: Numeric, EL: Numeric, ER: Numeric>(
    d: &mut RegisterData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
) {
    let rhs_along_k = comptime!(
        lhs.placement().space.contains(
            rhs.placement()
                .space
                .dimension_at(rhs.placement().space.rank() - 1)
        )
    );
    // A register block reads its lhs along `k`.
    strided_2d(lhs, rhs, out, false, rhs_along_k);
    d.mma::<E, EL, ER>(lhs, rhs, out)
}

/// Asserts that operands are not gathered and read as one matrix each.
#[cube]
fn strided_2d(
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
    #[comptime] lhs_along_m: bool,
    #[comptime] rhs_along_k: bool,
) {
    let lhs_gathered = lhs.gathered();
    let rhs_gathered = rhs.gathered();
    let flat = comptime!({
        let kc = Space::merge(&[&lhs.placement().space, &rhs.placement().space])
            .shape()
            .contracted_extent(out.shape());
        let dimensions = MatrixDimensions::accumulator(out, &lhs.placement().space);
        let cols = dimensions.cols(out);
        let rows = dimensions.rows(out);
        contracted_matrix(&rhs.placement().space, kc, cols, !rhs_along_k).is_ok()
            && contracted_matrix(&lhs.placement().space, kc, rows, lhs_along_m).is_ok()
    });
    comptime!(assert!(
        !lhs_gathered && !rhs_gathered && flat,
        "mma: a cmma or plane-register fragment reads one `k` edge off a directly addressed \
         operand; a gather into a cmma fragment, or a contraction these dimensions give no edge \
         for, needs the manual-mma leaf, or an unpromoted Gmem/Smem accumulator, whose software \
         instruction is the `memory` arm of `Descent::contract`: {:?} · {:?} into {out:?}",
        lhs.placement().space,
        rhs.placement().space
    ));
}

/// `space` read as one matrix of `kc` contracted values against `edge` kept ones, the contraction
/// along its rows where `k_rows` and along its columns otherwise.
pub fn contracted_matrix(
    space: &Space,
    kc: usize,
    edge: usize,
    k_rows: bool,
) -> Result<MatrixDimensions, NoMatrix> {
    if k_rows {
        MatrixDimensions::new(space, kc, edge)
    } else {
        MatrixDimensions::new(space, edge, kc)
    }
}

/// Whether `factor` is read col-major: a col-major cmma fragment, or a staged window laid out as
/// `window` says (the lhs along its rows, the rhs along `k`). Only a shared stage can answer
/// column-major; a gmem factor never does.
#[cube]
fn read_col_major(factor: &Tile, #[comptime] window: MatrixLayout) -> comptime_type!(bool) {
    match &factor.kind() {
        TileKind::PlaneTile(t) => match t {
            PlaneTile::Cmma(d) => comptime!(d.layout() == MatrixLayout::ColMajor),
            PlaneTile::Mma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => comptime!(false),
        },
        TileKind::Memory(m) => {
            comptime!(m.address() == AddressSpace::Shared && window == MatrixLayout::ColMajor)
        }
        TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// Asserts that operands contract their shared dimensions in the same order.
#[cube]
fn flattened_k(lhs: &Tile, rhs: &Tile, #[comptime] out: &Space) {
    comptime!(assert!(
        Shape::contraction_agrees(
            lhs.placement().space.shape(),
            rhs.placement().space.shape(),
            out.shape()
        ),
        "mma: the operands list their contracted dimensions in different orders ({:?} against {:?}), \
         so their `k` edges do not line up",
        lhs.placement()
            .space
            .shape()
            .difference(out.shape())
            .collect::<Vec<_>>(),
        rhs.placement()
            .space
            .shape()
            .difference(out.shape())
            .collect::<Vec<_>>()
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Dimension, Grid, Launcher, Levels, Partitioning, Space, TileSpec, TileTensorLaunch,
    };
    use cubecl::ir::{
        DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties, MmaLanes,
        MmaProperties, TargetProperties,
        features::{Features, MmaConfig, Plane},
    };
    extern crate cubecl as cubecl_runtime;
    use half::f16;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    fn cuda_f16_mma_properties() -> std::sync::Arc<DeviceProperties> {
        let mut features = Features::default();
        features.plane.insert(Plane::Ops);
        let f16_ty = f16::elem_type_native();
        let f32_ty = f32::elem_type_native();
        features.matmul.mma.insert(MmaConfig {
            a_type: f16_ty,
            b_type: f16_ty,
            cd_type: f32_ty,
            m: 16,
            n: 8,
            k: 16,
        });
        std::sync::Arc::new(DeviceProperties::new(
            features,
            MemoryDeviceProperties::new(u64::MAX, 256),
            HardwareProperties {
                load_width: 128,
                vector_register_count: None,
                max_unit_register_count: None,
                plane_size_min: 32,
                plane_size_max: 32,
                max_bindings: 32,
                max_shared_memory_size: 65536,
                max_cube_count: (u32::MAX, u16::MAX as u32, u16::MAX as u32),
                max_units_per_cube: 1024,
                max_cube_dim: (1024, 1024, 1024),
                num_streaming_multiprocessors: None,
                num_tensor_cores: None,
                min_tensor_cores_dim: None,
                num_cpu_cores: None,
                num_cpu_physical_cores: None,
                last_level_cache_size: None,
                max_vector_size: VectorSize::MAX,
                cube_mma_reserved_shared_memory: 0,
            },
            cubecl::profile::TimingMethod::Device,
            DeviceIdentity {
                name: "cuda-mma-stub".to_string(),
                fingerprint: "cuda-mma-stub".to_string(),
                physical: None,
            },
        ))
    }

    fn cuda_mma_target() -> std::sync::Arc<TargetProperties> {
        std::sync::Arc::new(TargetProperties {
            mma: MmaProperties {
                lanes: MmaLanes::MmaSync,
                ..MmaProperties::default()
            },
        })
    }

    #[cube(launch, create_dummy_kernel)]
    fn check_one_by_one_factor_fragments(
        a: &crate::TileTensor<'_>,
        b0: &crate::TileTensor<'_>,
        b1: &crate::TileTensor<'_>,
        out: &mut crate::TileTensor<'_>,
        space: Partitioning,
        #[comptime] rows_along_n: bool,
    ) {
        let a_tile = a.tile(&space);
        let b0_tile = b0.tile(&space);
        let b1_tile = b1.tile(&space);
        let out_tile = out.tile(&space);
        for cube in space {
            let c_box = out_tile.at(&cube);
            let a_box = a_tile.at(&cube);
            let b0_box = b0_tile.at(&cube);
            let b1_box = b1_tile.at(&cube);
            let (mut sum_0, mut sum_1) = if rows_along_n {
                (
                    c_box.accumulator::<f32>(&b0_box, &a_box, Semiring::SumProd),
                    c_box.accumulator::<f32>(&b1_box, &a_box, Semiring::SumProd),
                )
            } else {
                (
                    c_box.accumulator::<f32>(&a_box, &b0_box, Semiring::SumProd),
                    c_box.accumulator::<f32>(&a_box, &b1_box, Semiring::SumProd),
                )
            };
            sum_0.zero();
            sum_1.zero();
            for unit in cube.walk() {
                let mut u0 = sum_0.at(&unit);
                let mut u1 = sum_1.at(&unit);
                let au = a_box.at(&unit);
                let b0u = b0_box.at(&unit);
                let b1u = b1_box.at(&unit);
                let descent = Descent::of_tile(&u0, &au, &b0u);
                comptime!(assert_eq!(descent, Descent::Here));
                if rows_along_n {
                    let a_frags = u0.factor_fragments(&b0u, &au, Side::Rhs);
                    let b0_frags = u0.factor_fragments(&b0u, &au, Side::Lhs);
                    let b1_frags = u1.factor_fragments(&b1u, &au, Side::Lhs);
                    let (am, b0m, b1m) = (
                        a_frags.is_memory(),
                        b0_frags.is_memory(),
                        b1_frags.is_memory(),
                    );
                    comptime!(assert!(!am && !b0m && !b1m));
                    u0.mma(&b0_frags, &a_frags);
                    u1.mma(&b1_frags, &a_frags);
                } else {
                    let a_frags = u0.factor_fragments(&au, &b0u, Side::Lhs);
                    let b0_frags = u0.factor_fragments(&au, &b0u, Side::Rhs);
                    let b1_frags = u1.factor_fragments(&au, &b1u, Side::Rhs);
                    let (am, b0m, b1m) = (
                        a_frags.is_memory(),
                        b0_frags.is_memory(),
                        b1_frags.is_memory(),
                    );
                    comptime!(assert!(!am && !b0m && !b1m));
                    u0.mma(&a_frags, &b0_frags);
                    u1.mma(&a_frags, &b1_frags);
                }
            }
        }
    }

    fn expand_one_by_one(
        m: usize,
        n: usize,
        k: usize,
        step_k: usize,
        rows_along_n: bool,
    ) -> String {
        let client = cubecl_runtime::test_device().client();
        let space = Space::new(&[(M, m), (N, n), (K, k)]);
        let levels = Levels::leaf(&[(M, m), (N, n), (K, step_k)])
            .walk(&[(K, k / step_k)])
            .cubes(&[M, N])
            .build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: CubeDim::new_1d(1),
        };
        let launcher = Launcher::new(&client, partitioning, &space, grid).unwrap();
        let make_tensor = |dims: &[Dimension], shape: [usize; 2]| {
            let elem_count = shape[0] * shape[1];
            let handle = client.empty(elem_count * core::mem::size_of::<f16>());
            let z_shape = cubecl::zspace::Shape::new(shape);
            let z_strides = cubecl::zspace::Strides::new(&[shape[1], 1]);
            TileTensorLaunch::new(
                unsafe { TensorArg::from_raw_parts(handle, z_strides, z_shape) },
                f16::elem_type_native(),
                8,
                TileSpec::direct(dims),
            )
        };
        let a = make_tensor(&[M, K], [m, k]);
        let b0 = make_tensor(&[N, K], [n, k]);
        let b1 = make_tensor(&[N, K], [n, k]);
        let out = make_tensor(&[M, N], [m, n]);
        let kernel = check_one_by_one_factor_fragments::create_dummy_kernel(
            cuda_f16_mma_properties(),
            cuda_mma_target(),
            launcher.cube_count(),
            CubeDim::new_1d(32),
            a,
            b0,
            b1,
            out,
            launcher.partitioning_arg(),
            rows_along_n,
        );
        kernel.define().body.to_string()
    }

    #[test]
    fn factor_fragments_preloads_one_by_one_manual_mma_for_reuse() {
        let m_rows = expand_one_by_one(16, 8, 64, 16, false);
        assert_eq!(m_rows.matches("matrix.mma_manual").count(), 2, "{m_rows}");
        let n_rows = expand_one_by_one(8, 16, 64, 16, true);
        assert_eq!(n_rows.matches("matrix.mma_manual").count(), 2, "{n_rows}");
        let deep_n_rows = expand_one_by_one(8, 16, 256, 128, true);
        assert_eq!(
            deep_n_rows.matches("matrix.mma_manual").count(),
            16,
            "{deep_n_rows}"
        );
        // Neither `tile.mma` body re-reads global memory; both reuse preloaded fragment registers.
        for ir in [&m_rows, &n_rows, &deep_n_rows] {
            let mma_tail = ir
                .split_once("tile.mma")
                .expect("expanded IR should contain tile.mma")
                .1;
            assert!(!mma_tail.contains("Global<0>"), "{mma_tail}");
            assert!(!mma_tail.contains("Global<1>"), "{mma_tail}");
            assert!(!mma_tail.contains("Global<2>"), "{mma_tail}");
        }
    }
}
