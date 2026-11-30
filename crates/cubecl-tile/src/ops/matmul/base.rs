//! `c.mm(a, b)` and `c.mma(a, b)` at a final tile, each descending to its leaf through
//! [`Descent::contract`].

use cubecl::cmma::{MatrixIdent, MatrixLayout};
use cubecl::prelude::*;

use crate::dialect::MmaOp;
use crate::ops::matmul::leaf::{FragmentRead, window_layouts};
use crate::*;

#[cube]
pub fn mm(this: &mut Tile, lhs: &Tile, rhs: &Tile) {
    let in_memory = this.is_memory();
    if comptime!(in_memory) {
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
        this.mma(lhs, rhs);
        this.request_init_from(comptime!(InitFrom::Cell));
    } else {
        this.reset();
        this.mma(lhs, rhs);
    }
}

#[cube]
pub fn dequantized(this: &Tile, operand: &Tile, #[comptime] element: ElemType) -> Tile {
    let (quantized, packing) = (operand.quantized(), operand.packing());
    let decodes = comptime!(quantized || !packing.as_stored());
    let mma = contracts_through_mma(this);
    if comptime!(!decodes || mma) {
        operand.clone()
    } else {
        let out = comptime!(this.placement().space.clone());
        let own = comptime!(operand.placement().space.clone());
        let define!(Target) = element;
        match &this.kind() {
            TileKind::PlanePartition(partition) => {
                let grid = partition.grid();
                let fragment = partition.frags.index(0usize).instruction();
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
                    Descent::Here => {
                        fragment_for::<Target>(operand, &partition.at(0usize, 0usize), &out)
                    }
                    Descent::Cells(instruction) => PlanePartition::operand::<Target>(
                        operand,
                        this,
                        instruction,
                        DeepLoad::Steps,
                    ),
                    Descent::Steps(instruction) => match comptime!(instruction) {
                        Instruction::Cmma => {
                            let side = comptime!(Side::of(&own, &out));
                            operand.landed::<Target>(side, &out)
                        }
                        Instruction::Mma { .. }
                        | Instruction::Registers { .. }
                        | Instruction::Wgmma => panic!(
                            "Tile::dequantized: a grid that steps its contraction through \
                             manual-mma fragments holds each region's operand only while it \
                             contracts; walk the regions and dequantize each one into the \
                             accumulator's region"
                        ),
                    },
                }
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
}

/// This operand as the fragment the one-fragment `acc`'s leaf loads it into, at `T`.
#[cube]
fn fragment_for<T: Numeric>(this: &Tile, acc: &PlaneTile, #[comptime] out: &Space) -> Tile {
    let own = comptime!(this.placement().space.clone());
    let side = comptime!(Side::of(&own, out));
    let ident = comptime!(match side {
        Side::Lhs => MatrixIdent::A,
        Side::Rhs => MatrixIdent::B,
    });
    let fragment = match acc {
        PlaneTile::Cmma(_) => {
            let order = this.stage_order();
            let read = comptime!(FragmentRead::new(side, &own, out, order));
            let fragment = this.cmma_fragment::<T>(ident, read.clone());
            PlaneTile::new_Cmma(CmmaData {
                fragment: unsafe { fragment.downcast_unchecked::<Held>() },
                ident,
                layout: read.layout,
                shape: comptime!((read.m, read.n)),
                scratch: ComptimeOption::new_None(),
            })
        }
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

#[cube]
pub fn mma(this: &mut Tile, lhs: &Tile, rhs: &Tile) {
    intrinsic!(|scope| MmaOp::trace(scope, |scope| { contract::expand(scope, this, lhs, rhs) }))
}

/// [`mma`](Tile::mma)'s contraction, as tracing writes it inside the op.
#[cube]
fn contract(this: &mut Tile, lhs: &Tile, rhs: &Tile) {
    let mma = contracts_through_mma(&*this);
    let cmma = contracts_through_cmma(&*this);
    let reversed = comptime!({
        let lhs_side = Side::of(&lhs.placement().space, &this.placement().space);
        let rhs_side = Side::of(&rhs.placement().space, &this.placement().space);
        lhs_side == Side::Rhs && (mma || cmma && rhs_side == Side::Lhs)
    });
    if reversed {
        mma_in_order(this, rhs, lhs)
    } else {
        mma_in_order(this, lhs, rhs)
    }
}

/// [`mma`](Tile::mma) with `lhs` filling the instruction's `A`.
#[cube]
fn mma_in_order(this: &mut Tile, lhs: &Tile, rhs: &Tile) {
    let stored = reads_codes_as_stored(&*this);
    let mma = contracts_through_mma(&*this);
    // The manual-mma instruction takes its factors by position.
    if comptime!(mma) {
        comptime!(Side::refuse_misplaced(
            &lhs.placement().space,
            &rhs.placement().space,
            &this.placement().space
        ));
    }
    let (lhs_read, rhs_read) = (lhs.read_element(), rhs.read_element());
    let (lhs_packing, rhs_packing) = (lhs.packing(), rhs.packing());
    // A manual-mma instruction multiplies two factors of one element, so a packed factor
    // against a plain one decodes at that one's element.
    let (lhs_read, rhs_read) =
        comptime!(
            match (mma, lhs_packing.as_stored(), rhs_packing.as_stored()) {
                (true, false, true) => (rhs_read, rhs_read),
                (true, true, false) => (lhs_read, lhs_read),
                _ => (lhs_read, rhs_read),
            }
        );
    let define!(Served) = this.element();
    let define!(Lhs) = comptime!(if stored { lhs.element() } else { lhs_read });
    let define!(Rhs) = comptime!(if stored { rhs.element() } else { rhs_read });
    Descent::contract::<Served, Lhs, Rhs>(this, lhs, rhs)
}

/// Whether this accumulator's fragments contract through the vendor's fragment API.
#[cube]
fn contracts_through_cmma(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::PlaneTile(tile) => {
            let instruction = tile.instruction();
            comptime!(instruction == Instruction::Cmma)
        }
        TileKind::PlanePartition(partition) => {
            let instruction = partition.at(0usize, 0usize).instruction();
            comptime!(instruction == Instruction::Cmma)
        }
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// Whether this accumulator's fragments contract through the device's manual MMA.
#[cube]
fn contracts_through_mma(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::PlaneTile(tile) => tile.contracts_through_mma(),
        TileKind::PlanePartition(partition) => partition.at(0usize, 0usize).contracts_through_mma(),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// Whether this accumulator's fragments read their factors' packed codes as stored; a memory
/// window decodes them.
#[cube]
fn reads_codes_as_stored(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::PlaneTile(tile) => tile.reads_codes_as_stored(),
        TileKind::PlanePartition(partition) => partition.at(0usize, 0usize).reads_codes_as_stored(),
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
        TileKind::PlanePartition(p) => p.at(0usize, 0usize).semiring(),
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
        TileKind::Memory(g) => {
            let mut g = g.clone();
            g.set_contraction(comptime!(WindowContraction { matmul, semiring }));
            Tile::from_parts(
                TileKind::new_Memory(g),
                this.carried_scales().clone(),
                comptime!(this.placement().clone()),
                comptime!(this.element()),
            )
        }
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

#[cube]
impl PlaneTile {
    /// Contract this plane tile, each factor times whatever scales it carries.
    pub(crate) fn mma<E: Numeric, EL: Numeric, ER: Numeric>(
        &mut self,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] out: &Space,
    ) {
        match self {
            PlaneTile::Cmma(d) => {
                let (lhs_window, rhs_window) = comptime!(window_layouts(
                    &lhs.placement().space,
                    &rhs.placement().space
                ));
                let lhs_along_m = read_col_major(lhs, lhs_window);
                let rhs_along_k = read_col_major(rhs, rhs_window);
                strided_2d(lhs, rhs, out, lhs_along_m, rhs_along_k);
                d.mma::<E, EL, ER>(lhs, rhs, out)
            }
            PlaneTile::Mma(d) => {
                // The manual-mma instruction reads registers, where a scaled factor cannot land,
                // unless the device's block-scaled instruction takes the scales beside the values,
                // or a fragment deeper than its instruction decodes them into its registers as it
                // loads, a step at a time out of shared memory
                // ([`steps`](crate::tile::kind::plane::mma::steps)) or in lane runs out of global
                // memory ([`lane_runs`](crate::tile::kind::plane::mma::lane_runs)), each of which
                // says why where it cannot.
                // A left factor held as a run of accumulators along the contraction is as deep as
                // the run, one instruction a call ([`accumulators_as_a`]); every other factor
                // contracts at the leaf the accumulator was opened at.
                let run = match &lhs.kind() {
                    TileKind::PlanePartition(_) => comptime!(true),
                    TileKind::PlaneTile(_)
                    | TileKind::Memory(_)
                    | TileKind::TmaGmem(_)
                    | TileKind::Procedural(_)
                    | TileKind::Lines(_) => comptime!(false),
                };
                let (m, n) = comptime!((d.m, d.n));
                let k = comptime!(match run {
                    true => lhs.placement().space.contracted_extent(out),
                    false => d.k,
                });
                let form = comptime!(d.operands.block_scaled());
                let block_scaled = form.is_some();
                // An operand already in fragments was held to the instruction as it loaded
                // (`PlanePartition::operand`), and a fragment no longer states its storage.
                let (lhs_in_memory, rhs_in_memory) = (lhs.is_memory(), rhs.is_memory());
                if comptime!(block_scaled && lhs_in_memory) {
                    assert_block_scaled::<EL>(lhs, form.unwrap(), MatrixIdent::A, m, n, k);
                }
                if comptime!(block_scaled && rhs_in_memory) {
                    assert_block_scaled::<ER>(rhs, form.unwrap(), MatrixIdent::B, m, n, k);
                }
                let steps = lane_run_steps::<EL>(m, n, k);
                if comptime!(!block_scaled && steps == 1) {
                    lhs.refuse_factor("PlaneTile::Mma");
                    rhs.refuse_factor("PlaneTile::Mma");
                }
                flattened_k(lhs, rhs, out);
                d.mma::<E, EL, ER>(lhs, rhs, k)
            }
            PlaneTile::Wgmma(d) => {
                lhs.refuse_factor("PlaneTile::Wgmma");
                rhs.refuse_factor("PlaneTile::Wgmma");
                d.mma::<E, EL, ER>(lhs, rhs, out)
            }
            PlaneTile::Registers(d) => match &lhs.kind() {
                TileKind::PlaneTile(block) => match block {
                    PlaneTile::Registers(block) => d.mma_block::<E, EL, ER>(block, rhs),
                    PlaneTile::Cmma(_) | PlaneTile::Mma(_) | PlaneTile::Wgmma(_) => panic!(
                        "mma: a register block contracts a register block it holds, or memory"
                    ),
                },
                TileKind::PlanePartition(block) => match block.fragment() {
                    PlaneTile::Registers(block) => d.mma_block::<E, EL, ER>(&block, rhs),
                    PlaneTile::Cmma(_) | PlaneTile::Mma(_) | PlaneTile::Wgmma(_) => panic!(
                        "mma: a register block contracts a register block it holds, or memory"
                    ),
                },
                TileKind::Memory(_)
                | TileKind::TmaGmem(_)
                | TileKind::Procedural(_)
                | TileKind::Lines(_) => {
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
            },
        }
    }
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
        let kc =
            Space::merge(&[&lhs.placement().space, &rhs.placement().space]).contracted_extent(out);
        let dimensions = MatrixDimensions::accumulator(out, &lhs.placement().space);
        let cols = dimensions.cols(out);
        let rhs_matrix = if rhs_along_k {
            MatrixDimensions::new(&rhs.placement().space, cols, kc)
        } else {
            MatrixDimensions::new(&rhs.placement().space, kc, cols)
        };
        let rows = dimensions.rows(out);
        let lhs_matrix = if lhs_along_m {
            MatrixDimensions::new(&lhs.placement().space, kc, rows)
        } else {
            MatrixDimensions::new(&lhs.placement().space, rows, kc)
        };
        lhs_matrix.is_ok() && rhs_matrix.is_ok()
    });
    comptime!(assert!(
        !lhs_gathered && !rhs_gathered && flat,
        "mma: a cmma or plane-register fragment reads one `k` edge off a directly addressed \
         operand; a gather, or a contraction these dimensions give no edge for, needs the manual-mma \
         leaf, or an unpromoted Gmem/Smem accumulator, whose software instruction is the \
         `memory` arm of `Descent::contract`: {:?} · {:?} into {out:?}",
        lhs.placement().space,
        rhs.placement().space
    ));
}

/// Whether `factor` is read col-major: a col-major cmma fragment, or a staged window laid out as
/// `window` says (the lhs along its rows, the rhs along `k`). Only a shared stage can answer
/// column-major; a gmem factor never does.
#[cube]
fn read_col_major(factor: &Tile, #[comptime] window: MatrixLayout) -> comptime_type!(bool) {
    match &factor.kind() {
        TileKind::PlaneTile(t) => match t {
            PlaneTile::Cmma(d) => comptime!(d.layout == MatrixLayout::ColMajor),
            PlaneTile::Mma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => comptime!(false),
        },
        TileKind::Memory(m) => {
            comptime!(m.address == AddressSpace::Shared && window == MatrixLayout::ColMajor)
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
        Space::contraction_agrees(&lhs.placement().space, &rhs.placement().space, out),
        "mma: the operands list their contracted dimensions in different orders ({:?} against {:?}), \
         so their `k` edges do not line up",
        lhs.placement().space.difference(out),
        rhs.placement().space.difference(out)
    ));
}
