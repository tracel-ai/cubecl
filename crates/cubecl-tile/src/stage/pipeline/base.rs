//! The buffered walk ([`Stages`]): `depth` [`Slot`]s driven as a circular software pipeline,
//! `depth - 1` regions in flight while one computes; built, filled and consumed here, driven by
//! the [`schedule`](super::schedule).

use cubecl::ir::Scope;
use cubecl::prelude::*;
use cubecl::unexpanded;

use super::payload::base::{Payload, PayloadExpand, StageRequest, StageSpec};
use super::payload::pair::OperandPair;
use super::plan::StagePlan;
use super::schedule::{Prefetch, StagesFill};
use crate::stage::pipeline::async_stage;
use crate::stage::pipeline::schedule;
use crate::stage::transport::transposed::RunBlocks;
use crate::*;

/// What a plane does with the stages' slots.
#[derive(CubeType, CubeTypeMut, IntoRuntime)]
#[cube(runtime_variants)]
pub enum Role {
    /// Fills the slots and takes no tile.
    Fill,
    /// Reads the slots and computes.
    Compute,
}

/// The `depth` slots of one buffered walk and the operands they are filled from.
#[derive(CubeType)]
pub struct Stages<T: CubeType> {
    slots: Sequence<Slot<T>>,
    sources: T,
    #[allow(dead_code)]
    #[cube(comptime)]
    depth: usize,
    /// Planes that only fill these slots.
    #[cube(comptime)]
    fillers: usize,
}

#[cube]
impl<T: CubeType> Stages<T> {
    /// What this plane does with the stages' slots; filler planes sit at the end of the cube.
    pub fn role(&self) -> Role {
        if comptime!(self.fillers == 0) {
            Role::new_Compute()
        } else {
            self.role_beside_fillers()
        }
    }

    /// Slot `index`, known at comptime.
    ///
    /// # Assumptions
    ///
    /// `index` is below the ring's depth.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where `index` breaks that Assumption.
    pub fn slot_mut(&mut self, #[comptime] index: usize) -> &mut Slot<T> {
        self.slots.index_mut(index)
    }
}

#[cube]
impl<P: Payload<P> + Clone + CubeType<ExpandType: Clone>> Stages<P> {
    /// Free the shared memory every slot holds, for what the kernel declares after it to take:
    /// once the walk is over, nothing reads a stage again. Every unit of the cube reaches it, and
    /// a cube barrier comes before any unit touches what is declared in its place, as
    /// [`Tile::smem_accumulation`] and [`Tile::smem_cyclic_accumulation`] open with. The slots'
    /// rendezvous end with them, so a ring built again in their place, in a loop, meets on new
    /// barriers.
    pub fn free(&self) {
        #[unroll]
        for slot in 0..comptime!(self.depth) {
            self.slots.index(slot).meeting().end();
            self.slots.index(slot).data().free();
        }
    }

    /// Fill slot `slot` from `region`'s window: one step of a [`Fill`](Role::Fill) plane's walk.
    ///
    /// # Assumptions
    ///
    /// `slot` is below the ring's depth.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where `slot` breaks that Assumption.
    pub fn fill(&mut self, #[comptime] slot: usize, region: &Region) {
        let sources = self.sources.clone();
        self.slot_mut(slot)
            .refill(&sources, region, comptime!(Refill::EveryRegion));
    }
}

#[cube]
impl Stages<OperandPair> {
    /// The `depth` slots staging both operands of a contraction into shared memory laid out as
    /// `storage`, stating no Dimension it sums them along.
    ///
    /// A stage whose fill decodes its operand, from scales, a codebook or fields as wide as their
    /// word, holds the values at `decoded`, or at `f32` where `None`. An operand staged as it lies
    /// keeps its own element.
    pub fn smem(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] storage: StageStorage,
        #[comptime] depth: usize,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<OperandPair> {
        let staged = comptime!(StagedOperands::Both);
        Stages::smem_staging(walk, lhs, rhs, staged, storage, depth, decoded)
    }

    /// [`smem`](Stages::smem) staging the operands `staged` names, the other read where it lies.
    pub fn smem_staging(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] staged: StagedOperands,
        #[comptime] storage: StageStorage,
        #[comptime] depth: usize,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<OperandPair> {
        let request = comptime!(StageRequest {
            storage,
            width: None,
            contracted: None,
            decoded,
        });
        Stages::pair(walk, lhs, rhs, staged, request, depth)
    }

    /// [`smem_staging`](Stages::smem_staging) for the factors of a contraction summed along
    /// `contracted`, whose stages are laid out in the order the fragments reading them take
    /// ([`StageStorage::ordered_for_fragments`]).
    ///
    /// # Assumptions
    ///
    /// - Both operands span `contracted`.
    ///
    /// # Guarantees
    ///
    /// - Each operand `staged` names is staged as [`smem_staging`](Stages::smem_staging) stages
    ///   it, but for the order its stage is laid out in.
    #[allow(clippy::too_many_arguments)]
    pub fn smem_factors(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] staged: StagedOperands,
        #[comptime] contracted: Dimension,
        #[comptime] storage: StageStorage,
        #[comptime] depth: usize,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<OperandPair> {
        let request = comptime!(StageRequest {
            storage,
            width: None,
            contracted: Some(contracted),
            decoded,
        });
        Stages::pair(walk, lhs, rhs, staged, request, depth)
    }
}

#[cube]
impl Stages<Tile> {
    /// [`smem`](Stages::smem) for the sole operand `input`.
    pub fn smem_single(
        walk: &Walk,
        input: &Tile,
        #[comptime] storage: StageStorage,
        #[comptime] depth: usize,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<Tile> {
        let request = comptime!(StageRequest {
            storage,
            width: None,
            contracted: None,
            decoded,
        });
        Stages::new(walk, input, request, depth)
    }

    /// [`smem_single`](Stages::smem_single) with the stage served in `width`-wide lines.
    pub fn smem_single_at(
        walk: &Walk,
        input: &Tile,
        #[comptime] storage: StageStorage,
        #[comptime] width: Option<usize>,
        #[comptime] depth: usize,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<Tile> {
        let request = comptime!(StageRequest {
            storage,
            width,
            contracted: None,
            decoded,
        });
        Stages::new(walk, input, request, depth)
    }
}

#[cube]
impl Stages<OperandPair> {
    /// Whether `prefetched` holds the next stage in registers; false in the
    /// cases [`Prefetch::InRegisters`] lists.
    pub fn prefetches_in_registers(&self) -> comptime_type!(bool) {
        let fills = self.fills_through_registers();
        comptime!(fills && self.depth <= 2)
    }
}

// `consume` is spelled per payload shape, as [`Slot::consume`] is.
impl Stages<OperandPair> {
    /// Consume slot `slot`, filled for `region`: one step of a [`Compute`](Role::Compute) plane's
    /// walk.
    pub fn consume(&mut self, _slot: usize, _region: &Region, _compute: impl FnOnce(&Tile, &Tile)) {
        unexpanded!()
    }
}

impl Stages<Tile> {
    /// [`consume`](Stages::consume) for the sole operand.
    pub fn consume(&mut self, _slot: usize, _region: &Region, _compute: impl FnOnce(&Tile)) {
        unexpanded!()
    }
}

#[cube]
impl Stages<OperandPair> {
    /// A compute plane's side of `walk`, whose stages the filling planes fill by TMA: each stage
    /// issued through `stage`, and its slot freed only once what it issued completes. That is a
    /// stage later, so the reads of the previous stage run on beside the ones just issued, where
    /// the ring holds more than one slot; a ring of one waits for them at once.
    pub fn consume_async<S: AsyncStage>(&mut self, walk: &Walk, stage: &S) {
        async_stage::consume_async::<S>(self, walk, stage)
    }
}

impl<T: CubeType> Stages<T> {
    /// Walk `walk`'s regions, filling slots from the stages' sources and `compute` consuming each
    /// through [`consume`](Slot::consume).
    pub fn pipelined<F>(&mut self, _walk: Walk, _compute: F)
    where
        F: FnMut(&mut Slot<T>, &Region),
    {
        unexpanded!()
    }
}

impl Stages<OperandPair> {
    /// Walk `walk`'s stages with the schedule `prefetch` selects, `compute` contracting each
    /// stage whole. [`Prefetch::StepAhead`] takes [`InSlots`](Prefetch::InSlots) here: only a
    /// walk contracting step by step ([`walk_steps`](Stages::walk_steps)) leads the steps.
    pub fn walk<F>(&mut self, _walk: Walk, _prefetch: Prefetch, _compute: F)
    where
        F: FnMut(&mut Slot<OperandPair>, &Region),
    {
        unexpanded!()
    }

    /// Walk `walk`'s stages with the schedule `prefetch` selects, `contractor` contracting each
    /// stage step by step where the schedule leads the steps ([`Prefetch::StepAhead`]), and whole
    /// elsewhere.
    pub fn walk_steps<C>(&mut self, _walk: Walk, _prefetch: Prefetch, _contractor: C) {
        unexpanded!()
    }
}

#[cube]
impl<T: CubeType> Stages<T> {
    /// [`role`](Stages::role) in a cube that sets planes aside to fill: theirs past the units
    /// that read the slots.
    fn role_beside_fillers(&self) -> Role {
        if UNIT_POS >= Meeting::consumers(comptime!(self.fillers)) {
            Role::new_Fill()
        } else {
            Role::new_Compute()
        }
    }

    /// Wrap already-built slots over the operands they stage.
    fn wrap(
        slots: Sequence<Slot<T>>,
        sources: T,
        #[comptime] depth: usize,
        #[comptime] fillers: usize,
    ) -> Stages<T> {
        comptime!(assert!(
            depth > 0,
            "Stages: a pipeline needs at least one slot"
        ));
        Stages::<T> {
            slots,
            sources,
            depth,
            fillers,
        }
    }
}

#[cube]
impl<P: Payload<P> + Clone + CubeType<ExpandType: Clone>> Stages<P> {
    /// Build the `depth` slots staging `sources` into shared memory as `request` asks.
    ///
    /// `request.width` overrides the stage's line width; the operand must then be scalar and
    /// unpacked.
    #[allow(dead_code)]
    fn new(
        walk: &Walk,
        sources: &P,
        #[comptime] request: StageRequest,
        #[comptime] depth: usize,
    ) -> Stages<P> {
        let operands = sources.operands();
        let owner = walk.stage_owner();
        let plan = comptime!(StagePlan::new(
            &operands,
            &walk.space(),
            &walk.level(),
            owner
        ));
        let spec = comptime!(StageSpec {
            level: walk.level().clone(),
            depth: walk.depth(),
            request,
            owner: plan.owner(),
        });

        // Every slot's barriers are declared before any slot's data: the barriers stay in use to
        // the end, while the data is what `free` hands to what the kernel declares after the walk,
        // which takes it only as one run.
        let mut meetings = Sequence::<Meeting>::new();
        #[unroll]
        for _ in 0..depth {
            meetings.push(Meeting::new(
                plan.sync(),
                plan.collective_full(),
                plan.commits(),
                plan.fences(),
                plan.fillers(),
            ));
        }
        // Later slots share buffers the first slot owns, so it is built first.
        let first = sources.staged(sources, spec.clone(), comptime!(plan.refills(FIRST_SLOT)));
        let mut slots = Sequence::<Slot<P>>::new();
        #[unroll]
        for slot in 0..depth {
            let data = if comptime!(slot == FIRST_SLOT) {
                first.clone()
            } else {
                sources.staged(&first, spec.clone(), plan.refills(slot))
            };
            slots.push(Slot::wrap(
                data,
                meetings.index(slot).clone(),
                plan.refills(slot),
            ));
        }
        Stages::wrap(slots, sources.clone(), depth, plan.fillers())
    }
}

#[cube]
impl Stages<OperandPair> {
    /// The `depth` slots staging the operands `staged` names as `request` asks.
    fn pair(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] staged: StagedOperands,
        #[comptime] request: StageRequest,
        #[comptime] depth: usize,
    ) -> Stages<OperandPair> {
        let sources = OperandPair {
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            staged,
        };
        Stages::new(walk, &sources, request, depth)
    }
}

// Line widths of a register-staged fill, bound by `fetch_buffers`.
define_size!(pub FL);
define_size!(pub FR);

/// Registers holding one unit's register-staged fill of both operands: each operand's lines, and
/// the scales of the lines a decoded operand lands (one unused scale for a straight one).
pub type FetchBuffers<Lhs, Rhs> = (
    Array<Vector<Lhs, FL>>,
    Array<Vector<Rhs, FR>>,
    Array<u32>,
    Array<u32>,
);

/// How a register fetch holds one operand's fill between the fetch and the store.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FetchedFill {
    /// The source's lines as they lie, stored as they were read.
    Straight,
    /// The packed source's loads as stored and the scale of every line they land, decoded at the
    /// store ([`Tile::fetch_decoded_from`]).
    Decoded,
    /// The source's lines as they lie, in blocks along the run of a stage laid along one,
    /// transposed at the store ([`Memory::store_blocks`]).
    Transposed,
}

/// Bind the fetched line widths `FL` and `FR` for the rest of the kernel's scope.
#[cube]
fn register_fetched_widths(#[comptime] lhs: usize, #[comptime] rhs: usize) {
    intrinsic!(|scope| {
        scope.register_size::<FL>(lhs);
        scope.register_size::<FR>(rhs);
    });
}

#[cube]
pub fn register_fetch(this: &Tile, src: &Tile) -> comptime_type!(Option<FetchedFill>) {
    let straight = this.fetches_straight_from(src);
    let transposed = fetches_transposed_from(this, src);
    let staged = this.packing();
    let decodes = src.decodes_into(staged);
    let turns = this.decoded_fetch_turns(src);
    // The first fill that applies, in order of preference.
    comptime!(
        [
            (straight, FetchedFill::Straight),
            (transposed, FetchedFill::Transposed),
            (decodes && turns.is_some(), FetchedFill::Decoded),
        ]
        .into_iter()
        .find(|(fills, _)| *fills)
        .map(|(_, fill)| fill)
    )
}

/// Whether this stage, laid along a run, is filled from `src` by blocks of its lines as they
/// lie, which a register fetch can hold ([`Memory::fetches_transposed`]).
#[cube]
fn fetches_transposed_from(this: &Tile, src: &Tile) -> comptime_type!(bool) {
    let space = comptime!(this.placement().space.clone());
    let bits = comptime!(this.element().size_bits());
    let same = comptime!(this.element() == src.element());
    let decodes = src.decodes();
    let blocks = match &this.kind() {
        TileKind::Memory(stage) => stage_fetches_blocks_from(stage, src, &space, bits),
        TileKind::TmaGmem(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    };
    comptime!(same && !decodes && blocks)
}

/// Whether the stage `stage` over `space`, of `bits`-bit values, is filled from `src` by blocks
/// of its lines as they lie ([`Memory::fetches_transposed`]): only from memory.
#[cube]
fn stage_fetches_blocks_from(
    stage: &Memory,
    src: &Tile,
    #[comptime] space: &Space,
    #[comptime] bits: usize,
) -> comptime_type!(bool) {
    match &src.kind() {
        TileKind::Memory(source) => stage.fetches_transposed(source, space, bits),
        TileKind::TmaGmem(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// The source lines one unit holds of this stage's fill from `src` by blocks, and their
/// width, where this stage is laid along a run and each unit's share is known.
#[cube]
fn transposed_fetched_lines(this: &Tile, src: &Tile) -> comptime_type!(Option<(usize, usize)>) {
    let space = comptime!(this.placement().space.clone());
    let bits = comptime!(this.element().size_bits());
    let width = src.vector_size();
    match &this.kind() {
        TileKind::Memory(stage) => stage_fetched_lines(stage, &space, bits, width),
        TileKind::TmaGmem(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(None),
    }
}

/// [`transposed_fetched_lines`] of the stage `stage` over `space`, of `bits`-bit values, filled
/// from `width`-wide source lines.
#[cube]
fn stage_fetched_lines(
    stage: &Memory,
    #[comptime] space: &Space,
    #[comptime] bits: usize,
    #[comptime] width: usize,
) -> comptime_type!(Option<(usize, usize)>) {
    let order = comptime!(stage.layout().order);
    let fill = comptime!(stage.access().copy.clone());
    comptime!(match order {
        StageOrder::AsSource => None,
        order => RunBlocks::new(space, order, width, bits, &fill)
            .fetched_lines(&fill)
            .map(|lines| (lines, width)),
    })
}

#[cube]
pub fn register_fetched_registers(this: &Tile, src: &Tile) -> comptime_type!(Option<usize>) {
    let fill = this.register_fetch(src);
    let straight = this.fetched_scalars();
    let width = this.vector_size();
    let decoded = this.decoded_fetched_registers(src);
    let transposed = transposed_fetched_lines(this, src);
    comptime!(match fill {
        Some(FetchedFill::Straight) => straight.map(|scalars| {
            Prefetch::straight_registers(scalars / width, width, src.element().size_bits())
        }),
        Some(FetchedFill::Transposed) => transposed.map(|(lines, width)| {
            Prefetch::straight_registers(lines, width, src.element().size_bits())
        }),
        Some(FetchedFill::Decoded) => decoded,
        None => None,
    })
}

#[cube]
pub fn register_fetched_element(this: &Tile, src: &Tile) -> comptime_type!(ElemType) {
    let fill = this.register_fetch(src);
    comptime!(match fill {
        Some(FetchedFill::Decoded) => ElemType::UInt(cubecl::ir::UIntKind::U32),
        Some(FetchedFill::Straight) | Some(FetchedFill::Transposed) | None => src.element(),
    })
}

/// The width of a register fetch's lines, and its count of lines and of scales, for this
/// stage's fill from `src`.
#[cube]
fn register_fetched_shape(this: &Tile, src: &Tile) -> comptime_type!((usize, usize, usize)) {
    let fill = this.register_fetch(src);
    let straight = this.fetched_scalars();
    let straight_width = this.vector_size();
    let turns = this.decoded_fetch_turns(src);
    let decoded_width = this.decoded_fetch_width(src);
    let per_load = this.decoded_scales_per_load(src);
    let transposed = transposed_fetched_lines(this, src);
    comptime!(match fill {
        Some(FetchedFill::Straight) => straight_fetched_shape(straight, straight_width),
        Some(FetchedFill::Transposed) => transposed_fetched_shape(transposed),
        Some(FetchedFill::Decoded) => decoded_fetched_shape(turns, decoded_width, per_load),
        None => panic!("Stages: a register-staged fill on a stage that cannot fetch"),
    })
}

/// [`register_fetched_shape`] of a straight fetch of `scalars` values in `width`-wide lines.
fn straight_fetched_shape(scalars: Option<usize>, width: usize) -> (usize, usize, usize) {
    let scalars = scalars.expect("Stages: a register-staged fill should have a known share");
    (width, scalars / width, 1)
}

/// [`register_fetched_shape`] of a fetch by blocks of `lines` lines `width` wide.
fn transposed_fetched_shape(lines: Option<(usize, usize)>) -> (usize, usize, usize) {
    let (lines, width) = lines.expect("Stages: a register-staged fill should have a known share");
    (width, lines, 1)
}

/// [`register_fetched_shape`] of a decoded fetch of `turns` loads `width` wide, each landing
/// `per_load` scales.
fn decoded_fetched_shape(
    turns: Option<usize>,
    width: usize,
    per_load: usize,
) -> (usize, usize, usize) {
    let turns = turns.expect("Stages: a register-staged fill should have a known share");
    (width, turns, turns * per_load)
}

/// [`register_fetched_shape`] of an operand the stages hold (`staged`); a line, a turn and a scale
/// for one they read where it lies, whose buffers no fetch writes.
#[cube]
fn fetched_shape(
    this: &Tile,
    src: &Tile,
    #[comptime] staged: bool,
) -> comptime_type!((usize, usize, usize)) {
    if staged {
        register_fetched_shape(this, src)
    } else {
        comptime!((1usize, 1usize, 1usize))
    }
}

/// Read this unit's share of this stage's fill from `src` into `lines` and `scales`.
#[cube]
fn register_fetch_from<T: Numeric, W: Size>(
    this: &Tile,
    src: &Tile,
    lines: &mut Array<Vector<T, W>>,
    scales: &mut Array<u32>,
) {
    let fill = this.register_fetch(src);
    match comptime!(fill) {
        Some(FetchedFill::Decoded) => this.fetch_decoded_from(src, lines, scales),
        Some(FetchedFill::Transposed) => register_fetch_blocks_from(this, src, lines),
        Some(FetchedFill::Straight) | None => this.fetch_from(src, lines),
    }
}

/// [`register_fetch_from`] of `source` at `region` into `stage`, where the slot stages the
/// operand.
#[cube]
fn register_fetch_staged<T: Numeric, W: Size>(
    #[comptime] staged: bool,
    stage: &Tile,
    source: &Tile,
    region: &Region,
    lines: &mut Array<Vector<T, W>>,
    scales: &mut Array<u32>,
) {
    if staged {
        register_fetch_from(stage, &source.at(region), lines, scales);
    }
}

/// [`register_store()`] of what [`register_fetch_staged()`] read of `source` at `region` into
/// `stage`, where the slot stages the operand.
#[cube]
fn register_store_staged<T: Numeric, W: Size>(
    #[comptime] staged: bool,
    stage: &mut Tile,
    source: &Tile,
    region: &Region,
    lines: &Array<Vector<T, W>>,
    scales: &Array<u32>,
) {
    if staged {
        register_store(stage, &source.at(region), lines, scales);
    }
}

/// [`register_fetch_from`] by blocks of `src`'s lines as they lie, for a stage laid along a run.
#[cube]
fn register_fetch_blocks_from<T: Numeric, W: Size>(
    this: &Tile,
    src: &Tile,
    lines: &mut Array<Vector<T, W>>,
) {
    let space = comptime!(this.placement().space.clone());
    this.mem("fetch_from")
        .fetch_blocks(src.mem("fetch_from"), &space, lines)
}

/// Write what [`register_fetch_from`](Tile::register_fetch_from) read of `src` into this stage.
#[cube]
fn register_store<T: Numeric, W: Size>(
    this: &mut Tile,
    src: &Tile,
    lines: &Array<Vector<T, W>>,
    scales: &Array<u32>,
) {
    let fill = this.register_fetch(src);
    match comptime!(fill) {
        Some(FetchedFill::Decoded) => this.store_decoded(src, lines, scales),
        Some(FetchedFill::Transposed) => register_store_blocks(this, lines),
        Some(FetchedFill::Straight) | None => this.store_fetched(lines),
    }
}

/// [`register_store`] of blocks fetched as they lie, transposed into a stage laid along a run.
#[cube]
fn register_store_blocks<T: Numeric, W: Size>(this: &mut Tile, lines: &Array<Vector<T, W>>) {
    let space = comptime!(this.placement().space.clone());
    this.mem_mut("store_fetched").store_blocks(&space, lines)
}

/// The 32-bit registers a unit holds of `stage`'s fill from `src` between its loads and its
/// stores, `None` where they cannot hold it: scales kept beside the values, a delivery that lands
/// without the units, or a fill a register fetch does not hold.
#[cube]
fn registers_holding_fill(stage: &Tile, src: &Tile) -> comptime_type!(Option<usize>) {
    let beside = src.scales_beside();
    let delivery = src.delivery();
    let registers = stage.register_fetched_registers(src);
    comptime!(registers.filter(|_| !beside && delivery.holds(Prefetch::InRegisters).is_ok()))
}

#[cube]
impl Stages<OperandPair> {
    /// Whether every unit can hold its share of both operands' fill of a slot in registers
    /// between the fill's loads and its stores: the cases [`Prefetch::InRegisters`] lists, but
    /// for the depth.
    pub(crate) fn fills_through_registers(&self) -> comptime_type!(bool) {
        let staged = self.slots.index(FIRST_SLOT);
        let operands = comptime!(staged.data().staged);
        let fixed = staged.has_fixed();
        let lhs = registers_holding_fill(&staged.data().lhs, &self.sources.lhs);
        let rhs = registers_holding_fill(&staged.data().rhs, &self.sources.rhs);
        comptime!(
            operands == StagedOperands::Both
                && !fixed
                && self.fillers == 0
                && matches!((lhs, rhs), (Some(l), Some(r)) if Prefetch::fits_registers(l + r))
        )
    }

    /// Whether a walk can load the operand these stages read where it lies a step ahead of the
    /// contraction reading it, the staged operand's fill held in registers meanwhile: the cases
    /// [`Prefetch::StepAhead`] lists.
    #[allow(dead_code)] // Reached through its expand, from the step-ahead schedule.
    pub(crate) fn leads_steps(&self) -> comptime_type!(bool) {
        let staged = self.slots.index(FIRST_SLOT);
        let operands = comptime!(staged.data().staged);
        let fixed = staged.has_fixed();
        let lhs = registers_holding_fill(&staged.data().lhs, &self.sources.lhs);
        let rhs = registers_holding_fill(&staged.data().rhs, &self.sources.rhs);
        let registers = comptime!(match operands {
            StagedOperands::Lhs => lhs,
            StagedOperands::Rhs => rhs,
            StagedOperands::Both => None,
        });
        comptime!(
            self.depth == 1
                && !fixed
                && self.fillers == 0
                && registers.is_some_and(Prefetch::fits_registers)
        )
    }

    /// The elements the registers of a register-staged fill hold each operand at.
    #[allow(dead_code)] // Reached through its expand, from `prefetched`.
    pub(crate) fn fetched_elements(&self) -> comptime_type!((ElemType, ElemType)) {
        let staged = self.slots.index(FIRST_SLOT);
        let lhs = staged
            .data()
            .lhs
            .register_fetched_element(&self.sources.lhs);
        let rhs = staged
            .data()
            .rhs
            .register_fetched_element(&self.sources.rhs);
        comptime!((lhs, rhs))
    }

    /// Registers holding one unit's fill of both operands across a contraction; only where
    /// [`prefetches_in_registers`](Stages::prefetches_in_registers) holds.
    #[allow(dead_code)] // Reached through its expand, from `prefetched`.
    pub(crate) fn fetch_buffers<Lhs: Numeric, Rhs: Numeric>(&self) -> FetchBuffers<Lhs, Rhs> {
        let staged = self.slots.index(FIRST_SLOT);
        let operands = comptime!(staged.data().staged);
        let lhs_shape = fetched_shape(&staged.data().lhs, &self.sources.lhs, operands.lhs());
        let rhs_shape = fetched_shape(&staged.data().rhs, &self.sources.rhs, operands.rhs());
        register_fetched_widths(comptime!(lhs_shape.0), comptime!(rhs_shape.0));
        (
            Array::<Vector<Lhs, FL>>::new(comptime!(lhs_shape.1)),
            Array::<Vector<Rhs, FR>>::new(comptime!(rhs_shape.1)),
            Array::<u32>::new(comptime!(lhs_shape.2)),
            Array::<u32>::new(comptime!(rhs_shape.2)),
        )
    }

    /// Read this unit's share of filling slot `slot` with `sources` at `region` into the buffers.
    #[allow(dead_code)] // Reached through its expand, from `prefetched`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fetch<Lhs: Numeric, Rhs: Numeric>(
        &self,
        #[comptime] slot: usize,
        sources: &OperandPair,
        region: &Region,
        lhs: &mut Array<Vector<Lhs, FL>>,
        rhs: &mut Array<Vector<Rhs, FR>>,
        lhs_scales: &mut Array<u32>,
        rhs_scales: &mut Array<u32>,
    ) {
        let staged = self.slots.index(slot);
        let operands = comptime!(staged.data().staged);
        let (lhs_staged, rhs_staged) = comptime!((operands.lhs(), operands.rhs()));
        register_fetch_staged(
            lhs_staged,
            &staged.data().lhs,
            &sources.lhs,
            region,
            lhs,
            lhs_scales,
        );
        register_fetch_staged(
            rhs_staged,
            &staged.data().rhs,
            &sources.rhs,
            region,
            rhs,
            rhs_scales,
        );
    }

    /// Write what [`fetch`](Stages::fetch) read of `sources` at `region` into slot `slot`; the
    /// caller owns the rendezvous.
    #[allow(dead_code)] // Reached through its expand, from `prefetched`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn store<Lhs: Numeric, Rhs: Numeric>(
        &mut self,
        #[comptime] slot: usize,
        sources: &OperandPair,
        region: &Region,
        lhs: &Array<Vector<Lhs, FL>>,
        rhs: &Array<Vector<Rhs, FR>>,
        lhs_scales: &Array<u32>,
        rhs_scales: &Array<u32>,
    ) {
        let slot = self.slot_mut(slot);
        let operands = comptime!(slot.data().staged);
        let (lhs_staged, rhs_staged) = comptime!((operands.lhs(), operands.rhs()));
        register_store_staged(
            lhs_staged,
            &mut slot.data_mut().lhs,
            &sources.lhs,
            region,
            lhs,
            lhs_scales,
        );
        register_store_staged(
            rhs_staged,
            &mut slot.data_mut().rhs,
            &sources.rhs,
            region,
            rhs,
            rhs_scales,
        );
    }

    /// Fill slot `slot` from `sources` at `region` through registers: every unit issues its
    /// loads of both operands, waits for the slot to be free, then stores them, so the loads'
    /// round trips overlap one another and the wait rather than following each other. Only
    /// where [`fills_through_registers`](Stages::fills_through_registers) holds.
    #[allow(dead_code)] // Reached through its expand, from the slot schedule.
    pub(crate) fn fill_through_registers<Lhs: Numeric, Rhs: Numeric>(
        &mut self,
        #[comptime] slot: usize,
        sources: &OperandPair,
        region: &Region,
    ) {
        let (mut lhs, mut rhs, mut lhs_scales, mut rhs_scales) = self.fetch_buffers::<Lhs, Rhs>();
        self.fetch::<Lhs, Rhs>(
            slot,
            sources,
            region,
            &mut lhs,
            &mut rhs,
            &mut lhs_scales,
            &mut rhs_scales,
        );
        // The loads stay ahead of the wait for the slot, and that wait ahead of the stores and
        // the work between loads and stores (a transpose): a scheduler would otherwise sink the
        // later loads past the first ones' stores, and the wait past the loads' arrival.
        schedule_barrier();
        self.slot_mut(slot).meeting().acquire_write();
        schedule_barrier();
        self.store::<Lhs, Rhs>(slot, sources, region, &lhs, &rhs, &lhs_scales, &rhs_scales);
        self.slot_mut(slot).meeting_mut().release_write();
    }
}

impl<T: CubeType> StagesExpand<T>
where
    StagesExpand<T>: StagesFill,
{
    pub fn __expand_pipelined_method<F>(&mut self, scope: &Scope, walk: WalkExpand, compute: F)
    where
        F: FnMut(&Scope, &mut SlotExpand<T>, &RegionExpand),
    {
        schedule::expand_pipelined::<T, F>(self, scope, walk, compute)
    }
}

impl StagesExpand<OperandPair> {
    pub fn __expand_consume_method<F>(
        &mut self,
        scope: &Scope,
        slot: usize,
        region: &RegionExpand,
        compute: F,
    ) where
        F: FnOnce(&Scope, &TileExpand, &TileExpand),
    {
        self.placed_slot(scope, slot, region)
            .__expand_consume_method(scope, compute);
    }
}

impl StagesExpand<OperandPair> {
    pub fn __expand_walk_method<F>(
        &mut self,
        scope: &Scope,
        walk: WalkExpand,
        prefetch: Prefetch,
        compute: F,
    ) where
        F: FnMut(&Scope, &mut SlotExpand<OperandPair>, &RegionExpand),
    {
        schedule::expand_walk(self, scope, walk, prefetch, compute)
    }

    pub fn __expand_walk_steps_method(
        &mut self,
        scope: &Scope,
        walk: WalkExpand,
        prefetch: Prefetch,
        contractor: BoxedStepContractor<'_>,
    ) {
        schedule::expand_walk_steps(self, scope, walk, prefetch, contractor)
    }
}

impl StagesExpand<Tile> {
    pub fn __expand_consume_method<F>(
        &mut self,
        scope: &Scope,
        slot: usize,
        region: &RegionExpand,
        compute: F,
    ) where
        F: FnOnce(&Scope, &TileExpand),
    {
        self.placed_slot(scope, slot, region)
            .__expand_consume_method(scope, compute);
    }
}

impl<T: CubeType> StagesExpand<T>
where
    StagesExpand<T>: StagesFill,
{
    /// Slot `slot` as it is read for `region`.
    pub(crate) fn placed_slot(
        &mut self,
        scope: &Scope,
        slot: usize,
        region: &RegionExpand,
    ) -> &mut SlotExpand<T> {
        schedule::placed_slot::<T>(self, scope, slot, region)
    }
}

impl StagesExpand<OperandPair> {
    /// [`pipelined`](Stages::pipelined) with the next region's loads held in registers across the
    /// current contraction: [`Prefetch::InRegisters`].
    ///
    /// Falls back to [`pipelined`](Stages::pipelined) in the cases
    /// [`Prefetch::InRegisters`] lists.
    pub(crate) fn __expand_prefetched_method<F>(
        &mut self,
        scope: &Scope,
        walk: WalkExpand,
        compute: F,
    ) where
        F: FnMut(&Scope, &mut SlotExpand<OperandPair>, &RegionExpand),
    {
        schedule::expand_prefetched::<F>(self, scope, walk, compute)
    }
}

#[cube]
impl<T: CubeType> Stages<T> {
    pub(crate) fn depth(&self) -> comptime_type!(usize) {
        comptime!(self.depth)
    }

    pub(crate) fn fillers(&self) -> comptime_type!(usize) {
        comptime!(self.fillers)
    }

    pub(crate) fn slots_mut(&mut self) -> &mut Sequence<Slot<T>> {
        &mut self.slots
    }

    pub(crate) fn sources(&self) -> &T {
        &self.sources
    }
}

impl<T: CubeType> StagesExpand<T> {
    pub(crate) fn depth(&self) -> usize {
        self.depth
    }

    pub(crate) fn fillers(&self) -> usize {
        self.fillers
    }

    pub(crate) fn slots(&self) -> &<Sequence<Slot<T>> as CubeType>::ExpandType {
        &self.slots
    }

    pub(crate) fn sources(&self) -> &<T as CubeType>::ExpandType {
        &self.sources
    }
}
