//! The buffered walk ([`Stages`]): as many stages in flight as its [`Pipelining`] says, each
//! waiting in a [`Slot`] or in the units' registers, as the Lowering chooses; built, filled and
//! consumed here, driven by the [`schedule`](super::schedule).

use crate::stage::transport::prefetch::{fits_registers, register_budget, straight_registers};
use crate::tile::kind::base::TileKindExpand;
use cubecl::prelude::*;

use super::payload::base::{Payload, PayloadExpand, StageRequest, StageSpec};
use super::payload::pair::{OperandPair, share_page_table};
use super::plan::StagePlan;
use crate::layout::row_arrangement::stage_order::StageOrder;
use crate::operand::copy_engine::CopyEngine;
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::region::Region;
use crate::space::walk::base::Walk;
use crate::stage::base::StageStorage;
use crate::stage::pipeline::async_stage;
use crate::stage::pipeline::async_stage::AsyncStage;
use crate::stage::pipeline::payload::pair::StagedOperands;
use crate::stage::pipeline::pipelining::Pipelining;
use crate::stage::pipeline::plan::Refill;
use crate::stage::pipeline::room::{RingFill, RingRoom};
use crate::stage::pipeline::schedule;
use crate::stage::pipeline::slot::{FIRST_SLOT, Slot};
use crate::stage::pipeline::step_contractor::StepContractor;
use crate::stage::rendezvous::base::{Meeting, Rendezvous};
use crate::stage::transport::transposed::RunBlocks;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::stage::StageOwner;

/// What a plane does with the stages' slots.
#[derive(CubeType, CubeTypeMut, IntoRuntime)]
#[cube(runtime_variants)]
pub enum Role {
    /// Fills the slots and takes no tile.
    Fill,
    /// Reads the slots and computes.
    Compute,
}

/// The slots of one buffered walk and the operands they are filled from.
#[derive(CubeType)]
pub struct Stages<T: CubeType> {
    slots: Sequence<Slot<T>>,
    sources: T,
    /// The slots the stages take in shared memory.
    #[allow(dead_code)]
    #[cube(comptime)]
    depth: usize,
    /// Planes that only fill these slots.
    #[cube(comptime)]
    fillers: usize,
    /// The pipelining setting these stages were built for ([`Pipelining`]).
    #[cube(comptime)]
    pipelining: Pipelining,
    /// Whether the stages waiting behind the one contracted are held in the units' registers,
    /// one register buffer each, rather than in slots.
    #[cube(comptime)]
    held: bool,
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

    /// Where these stages wait and the slots they take in shared memory, as the Lowering laid
    /// the ring out for the stages' [`Pipelining`] on the device the kernel expands for.
    pub fn ring(&self) -> comptime_type!(RingShape) {
        comptime!(RingShape {
            in_flight: self.pipelining.stage_count(),
            slot_count: self.depth,
            held: self.held,
        })
    }

    /// Slot `index`, known at comptime.
    ///
    /// # Assumptions
    ///
    /// `index` is below the ring's slot count.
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
    /// [`Tile::smem_accumulation`] and [`Tile::planes_output`] open with. The slots'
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
    /// `slot` is below the ring's slot count.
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
    /// The stages of both operands of a contraction, `pipelining` of them in flight, in shared
    /// memory laid out as `storage`, stating no Dimension it sums them along.
    ///
    /// A stage whose fill decodes its operand, from scales, a codebook or fields as wide as their
    /// word, holds the values at `decoded`, or at `f32` where `None`. An operand staged as it lies
    /// keeps its own element.
    pub fn smem(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] storage: StageStorage,
        #[comptime] pipelining: Pipelining,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<OperandPair> {
        let staged = comptime!(StagedOperands::Both);
        Stages::smem_staging(walk, lhs, rhs, staged, storage, pipelining, decoded)
    }

    /// [`smem`](Stages::smem), its ring laid out in `room` ([`RingRoom`]).
    ///
    /// # Assumptions
    ///
    /// - `room` counts each slot at no fewer bytes than its stages declare, and gives the ring no
    ///   more shared memory than the cube holds.
    ///
    /// # Guarantees
    ///
    /// - The ring is [`RingRoom::layout`] of `room` at `pipelining` for the fill the Lowering
    ///   finds.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where `room` breaks its Assumption.
    pub fn smem_in(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] storage: StageStorage,
        #[comptime] pipelining: Pipelining,
        #[comptime] room: RingRoom,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<OperandPair> {
        let request = comptime!(StageRequest {
            storage,
            width: None,
            contracted: None,
            rhs_contracted: None,
            decoded,
        });
        Stages::pair(
            walk,
            lhs,
            rhs,
            comptime!(StagedOperands::Both),
            request,
            pipelining,
            comptime!(Some(room)),
        )
    }

    /// [`smem`](Stages::smem) staging the operands `staged` names, the other read where it lies.
    pub fn smem_staging(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] staged: StagedOperands,
        #[comptime] storage: StageStorage,
        #[comptime] pipelining: Pipelining,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<OperandPair> {
        let request = comptime!(StageRequest {
            storage,
            width: None,
            contracted: None,
            rhs_contracted: None,
            decoded,
        });
        Stages::pair(walk, lhs, rhs, staged, request, pipelining, None)
    }

    /// [`smem_staging`](Stages::smem_staging) for the factors of a contraction summed along
    /// `contracted`, whose stages are laid out in the order the fragments reading them take
    /// ([`StageStorage::ordered_for_fragments`]), their ring laid out in `room` where the caller
    /// counted one ([`RingRoom`]): the room a Kernel Selection counted the launch's shared memory
    /// in, knowing the operands' widths only at their most. Where `room` is `None`, the ring is
    /// laid out in the room of the stages built and the cube's whole shared memory.
    ///
    /// # Assumptions
    ///
    /// - Both operands span `contracted`.
    /// - A stated `room` counts each slot at no fewer bytes than its stages declare, and gives
    ///   the ring no more shared memory than the kernel leaves it beside what it holds while the
    ///   stages are live.
    ///
    /// # Guarantees
    ///
    /// - Each operand `staged` names is staged as [`smem_staging`](Stages::smem_staging) stages
    ///   it, but for the order its stage is laid out in.
    /// - Where `room` is stated, the ring is [`RingRoom::layout`] of `room` at `pipelining` for
    ///   the fill the Lowering finds.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where a stated `room` breaks its Assumption.
    #[allow(clippy::too_many_arguments)]
    pub fn smem_factors(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] staged: StagedOperands,
        #[comptime] contracted: Dimension,
        #[comptime] storage: StageStorage,
        #[comptime] pipelining: Pipelining,
        #[comptime] room: Option<RingRoom>,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<OperandPair> {
        let request = comptime!(StageRequest {
            storage,
            width: None,
            contracted: Some(contracted),
            rhs_contracted: Some(contracted),
            decoded,
        });
        Stages::pair(walk, lhs, rhs, staged, request, pipelining, room)
    }

    /// [`smem`](Stages::smem) with each operand of the pair contracted along its own Dimension,
    /// laying each stage out in the order its fragments read it in
    /// ([`StageStorage::ordered_for_fragments`]).
    ///
    /// # Assumptions
    ///
    /// - `walk` is owned by the cube or by each plane, and by the cube whenever either operand is
    ///   gathered, delivered by an async or bulk copy, or staged in its stored packed form, or
    ///   whenever the walk sets filler planes aside.
    /// - Each operand is a stageable source (memory, tensor map, or procedural tile) whose stage
    ///   space (`walk.level().child(&operand.space)`) has static extents and spans its contracted
    ///   Dimension when stated (`lhs_contracted` for `lhs`, `rhs_contracted` for `rhs`).
    /// - `storage` is a shared-memory [`StageStorage`] (`Strided` or `Tiled`) in
    ///   [`StageOrder::AsSource`]; when `Tiled`, `block` states an edge for every dimension of
    ///   each operand's stage space that divides its extent.
    ///
    /// # Guarantees
    ///
    /// - Both operands are staged in shared memory, each ordered via
    ///   [`StageStorage::ordered_for_fragments`] using its own contracted Dimension (staying in
    ///   [`StageOrder::AsSource`] where its contracted Dimension is `None`).
    ///
    /// # Panics
    ///
    /// As the kernel expands, when any Assumption is violated:
    /// - `walk` is owned by a unit or plane group, or a plane-owned walk stages a gathered,
    ///   async/bulk-delivered, or stored packed operand, or sets filler planes aside.
    /// - Either operand is a resident fragment, or its stage space
    ///   (`walk.level().child(&operand.space)`) has a dynamic extent.
    /// - `storage` is [`StageStorage::Lines`] (for both plane-owned and cube-owned walks), uses an
    ///   order other than [`StageOrder::AsSource`], or is `Tiled` with a `block` missing a
    ///   dimension of an operand's stage space or holding an edge that does not divide its extent.
    #[allow(clippy::too_many_arguments)]
    pub fn smem_contracted_pair(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] lhs_contracted: Option<Dimension>,
        #[comptime] rhs_contracted: Option<Dimension>,
        #[comptime] storage: StageStorage,
        #[comptime] pipelining: Pipelining,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<OperandPair> {
        let request = comptime!(StageRequest {
            storage,
            width: None,
            contracted: lhs_contracted,
            rhs_contracted,
            decoded,
        });
        Stages::pair(
            walk,
            lhs,
            rhs,
            comptime!(StagedOperands::Both),
            request,
            pipelining,
            None,
        )
    }
}

#[cube]
impl Stages<Tile> {
    /// [`smem`](Stages::smem) for the sole operand `input`.
    pub fn smem_single(
        walk: &Walk,
        input: &Tile,
        #[comptime] storage: StageStorage,
        #[comptime] pipelining: Pipelining,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<Tile> {
        let request = comptime!(StageRequest {
            storage,
            width: None,
            contracted: None,
            rhs_contracted: None,
            decoded,
        });
        Stages::new(walk, input, request, pipelining, None)
    }

    /// [`smem_single`](Stages::smem_single) with the stage served in `width`-wide lines.
    pub fn smem_single_at(
        walk: &Walk,
        input: &Tile,
        #[comptime] storage: StageStorage,
        #[comptime] width: Option<usize>,
        #[comptime] pipelining: Pipelining,
        #[comptime] decoded: Option<ElemType>,
    ) -> Stages<Tile> {
        let request = comptime!(StageRequest {
            storage,
            width,
            contracted: None,
            rhs_contracted: None,
            decoded,
        });
        Stages::new(walk, input, request, pipelining, None)
    }
}

// `consume` and `walk` are spelled per payload shape, as [`Slot::consume`] is.
#[cube]
impl Stages<OperandPair> {
    /// Consume slot `slot`, filled for `region`: one step of a [`Compute`](Role::Compute) plane's
    /// walk.
    ///
    /// # Assumptions
    ///
    /// - Slot `slot` was filled for `region`.
    ///
    /// # Guarantees
    ///
    /// - `compute` runs once, after the slot's fill lands, on its tiles placed at `region`; the
    ///   slot is free to fill again once it returns.
    pub fn consume(
        &mut self,
        #[comptime] slot: usize,
        region: &Region,
        compute: impl FnOnce(&Tile, &Tile),
    ) {
        self.placed_slot(slot, region).consume(compute);
    }

    /// Walk `walk`'s regions, each stage's loads issued as early as the stages' [`Pipelining`]
    /// allows and waited on just before `compute` consumes it through [`consume`](Slot::consume).
    ///
    /// # Assumptions
    ///
    /// - `walk` walks the regions these stages were built for.
    ///
    /// # Guarantees
    ///
    /// - `compute` runs once for each region of `walk`, in its order, with the slot holding the
    ///   sources at that region.
    pub fn walk(&mut self, walk: Walk, compute: impl FnMut(&mut Slot<OperandPair>, &Region)) {
        schedule::walk_pair(self, walk, compute);
    }

    /// [`walk`](Stages::walk), `contractor` contracting each stage: step by step where more than
    /// one stage is in flight and the stages hold one operand alone, the other, read where it
    /// lies, loaded a step ahead of the contraction reading it; whole where one stage is in
    /// flight or both operands are staged, as no step then has a load to issue ahead.
    ///
    /// # Assumptions
    ///
    /// - `walk` walks the regions these stages were built for.
    ///
    /// # Guarantees
    ///
    /// - `contractor` contracts each region of `walk` once, in its order, whole or every step of
    ///   it.
    pub fn walk_steps<C: StepContractor>(&mut self, walk: Walk, contractor: C) {
        schedule::StepWalker::walk::<C>(self, walk, &contractor);
    }
}

#[cube]
impl Stages<Tile> {
    /// [`consume`](Stages::consume) for the sole operand.
    ///
    /// # Assumptions
    ///
    /// - Slot `slot` was filled for `region`.
    ///
    /// # Guarantees
    ///
    /// - `compute` runs once, after the slot's fill lands, on its tile placed at `region`; the
    ///   slot is free to fill again once it returns.
    pub fn consume(
        &mut self,
        #[comptime] slot: usize,
        region: &Region,
        compute: impl FnOnce(&Tile),
    ) {
        self.placed_slot(slot, region).consume(compute);
    }

    /// [`walk`](Stages::walk) for the sole operand.
    ///
    /// # Assumptions
    ///
    /// - `walk` walks the regions these stages were built for.
    ///
    /// # Guarantees
    ///
    /// - `compute` runs once for each region of `walk`, in its order, with the slot holding the
    ///   source at that region.
    pub fn walk(&mut self, walk: Walk, compute: impl FnMut(&mut Slot<Tile>, &Region)) {
        schedule::walk_one(self, walk, compute);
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

#[cube]
impl<T: CubeType> Stages<T> {
    /// The pipelining setting these stages were built for.
    pub(crate) fn pipelining(&self) -> comptime_type!(Pipelining) {
        comptime!(self.pipelining)
    }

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
        #[comptime] pipelining: Pipelining,
        #[comptime] ring: RingShape,
        #[comptime] fillers: usize,
    ) -> Stages<T> {
        comptime!(assert!(
            ring.slot_count > 0,
            "Stages: a pipeline needs at least one slot"
        ));
        Stages::<T> {
            slots,
            sources,
            depth: ring.slot_count,
            fillers,
            pipelining,
            held: ring.held,
        }
    }
}

/// Where a walk's stages wait and how many slots they take, as the Lowering lays the ring out
/// ([`Stages::ring`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RingShape {
    /// The stages in flight at once.
    pub in_flight: usize,
    /// The slots the stages take in shared memory.
    pub slot_count: usize,
    /// Whether the stages waiting behind the one contracted are held in the units' registers.
    pub held: bool,
}

impl RingShape {
    /// The register buffers the waiting stages are held in: none where they wait in slots.
    pub fn register_buffer_count(&self) -> usize {
        if self.held { self.in_flight - 1 } else { 0 }
    }
}

impl RingShape {
    /// The ring of `in_flight` stages whose every waiting stage takes a slot of its own.
    pub(crate) fn in_slots(in_flight: usize) -> Self {
        RingShape {
            in_flight,
            slot_count: in_flight,
            held: false,
        }
    }
}

/// The shared memory a cube of the device the kernel expands for holds, where it states one.
#[cube]
fn shared_memory_bytes() -> comptime_type!(Option<usize>) {
    intrinsic!(|scope| scope
        .state()
        .device_properties
        .as_ref()
        .map(|device| device.hardware.max_shared_memory_size))
}

/// How the ring of `pipelining`'s stages whose first slot holds `first`, filled from `sources` as
/// `plan` says, is laid out in `room` where the caller counted one, else in the room of `first`'s
/// stages and the shared memory of a cube of the device the kernel expands for.
#[cube]
fn ring_of<P: Payload<P>>(
    first: &P,
    sources: &P,
    #[comptime] plan: StagePlan,
    #[comptime] pipelining: Pipelining,
    #[comptime] room: Option<RingRoom>,
) -> comptime_type!(RingShape) {
    let bytes = first.stage_bytes();
    let shared = shared_memory_bytes();
    let by_units = comptime!(
        pipelining.stage_count() > 1
            && plan.sync() != Rendezvous::Barrier
            && plan.fillers() == 0
            && !plan.refills(FIRST_SLOT).contains(&Refill::Once)
    );
    let fill = if by_units {
        first.ring_fill(sources)
    } else {
        comptime!(RingFill::Unheld)
    };
    comptime!(layout_ring(bytes, shared, pipelining, fill, room))
}

/// Lay out the ring of `pipelining`'s stages filled as `fill` says in `room` where stated, else in
/// `stage_bytes` against `shared_bytes`.
fn layout_ring(
    stage_bytes: usize,
    shared_bytes: Option<usize>,
    pipelining: Pipelining,
    fill: RingFill,
    room: Option<RingRoom>,
) -> RingShape {
    if let Some(stated) = room {
        assert!(
            stage_bytes <= stated.stage_bytes,
            "Stages: a stated RingRoom should count each slot at least at the {stage_bytes} bytes its stages declare, got {}",
            stated.stage_bytes,
        );
        assert!(
            shared_bytes.is_none_or(|most| stated.budget_bytes <= most),
            "Stages: a stated RingRoom's budget ({}) should not exceed the cube's {} bytes of shared memory",
            stated.budget_bytes,
            shared_bytes.unwrap_or(0),
        );
        return stated.layout(pipelining, fill);
    }
    RingRoom {
        stage_bytes,
        budget_bytes: shared_bytes.unwrap_or(usize::MAX),
    }
    .layout(pipelining, fill)
}

#[cube]
impl<P: Payload<P> + Clone + CubeType<ExpandType: Clone>> Stages<P> {
    /// Build the slots staging `sources` into shared memory as `request` asks, `pipelining` of
    /// the walk's stages in flight: each staged operand moved by the engine the Lowering chooses
    /// for it, and the ring laid out by it.
    ///
    /// `request.width` overrides the stage's line width; the operand must then be scalar and
    /// unpacked. The ring is laid out in `room` where the caller counted one.
    #[allow(dead_code)]
    fn new(
        walk: &Walk,
        sources: &P,
        #[comptime] request: StageRequest,
        #[comptime] pipelining: Pipelining,
        #[comptime] room: Option<RingRoom>,
    ) -> Stages<P> {
        let level = walk.level();
        let walk_scope = walk.walk_scope();
        let owner = comptime!(StageOwner::of_walk(walk_scope));
        let sources = sources.moved_by_lowering(comptime!(level.clone()), request.clone(), owner);
        let operands = sources.operands();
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
        let in_flight = pipelining.stage_count();
        // Every slot's barriers are declared before any slot's data: the barriers stay in use to
        // the end, while the data is what `free` hands to what the kernel declares after the walk,
        // which takes it only as one run. A ring the units fill takes no more slots than it has
        // stages in flight, so it meets on the first of these.
        let meetings = Stages::<P>::meetings(plan.clone(), in_flight);
        // Later slots share buffers the first slot owns, so it is built first, and the ring is
        // sized by what it holds.
        let first = sources.staged(&sources, spec.clone(), comptime!(plan.refills(FIRST_SLOT)));
        let ring = ring_of::<P>(&first, &sources, plan.clone(), pipelining, room);
        let slots = Stages::<P>::slots_over(
            &sources,
            &first,
            &meetings,
            plan.clone(),
            spec.clone(),
            ring.slot_count,
        );
        Stages::wrap(slots, sources.clone(), pipelining, ring, plan.fillers())
    }

    /// The rendezvous of `count` slots as `plan` says.
    fn meetings(#[comptime] plan: StagePlan, #[comptime] count: usize) -> Sequence<Meeting> {
        let mut meetings = Sequence::<Meeting>::new();
        #[unroll]
        for _ in 0..count {
            meetings.push(Meeting::new(
                plan.sync(),
                plan.collective_full(),
                plan.commits(),
                plan.fences(),
                plan.fillers(),
            ));
        }
        meetings
    }

    /// `count` slots staging `sources` as `spec` asks, the first holding `first`, which later
    /// slots share buffers with where `plan` says, each meeting on its own of `meetings`.
    fn slots_over(
        sources: &P,
        first: &P,
        meetings: &Sequence<Meeting>,
        #[comptime] plan: StagePlan,
        #[comptime] spec: StageSpec,
        #[comptime] count: usize,
    ) -> Sequence<Slot<P>> {
        let mut slots = Sequence::<Slot<P>>::new();
        #[unroll]
        for slot in 0..count {
            let data = if comptime!(slot == FIRST_SLOT) {
                first.clone()
            } else {
                sources.staged(first, spec.clone(), plan.refills(slot))
            };
            slots.push(Slot::wrap(
                data,
                meetings.index(slot).clone(),
                plan.refills(slot),
            ));
        }
        slots
    }
}

#[cube]
impl Stages<OperandPair> {
    /// The stages of the operands `staged` names as `request` asks, `pipelining` of them in
    /// flight, their ring laid out in `room` where the caller counted one.
    fn pair(
        walk: &Walk,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] staged: StagedOperands,
        #[comptime] request: StageRequest,
        #[comptime] pipelining: Pipelining,
        #[comptime] room: Option<RingRoom>,
    ) -> Stages<OperandPair> {
        let sources = OperandPair {
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            staged,
        };
        Stages::new(walk, &sources, request, pipelining, room)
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
            straight_registers(scalars / width, width, src.element().size_bits())
        }),
        Some(FetchedFill::Transposed) => transposed
            .map(|(lines, width)| { straight_registers(lines, width, src.element().size_bits()) }),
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
/// stores, `None` where they cannot hold it: scales kept beside the values, an engine that lands
/// the fill without the units, or a fill a register fetch does not hold (one that converts,
/// rewidens, gathers or packs its source or masks its stage, a decoding fill whose scales are not
/// held as words, a stage whose per-unit share is unknown).
#[cube]
pub fn registers_holding_fill(stage: &Tile, src: &Tile) -> comptime_type!(Option<usize>) {
    let beside = src.scales_beside();
    let engine = src.delivery();
    let registers = stage.register_fetched_registers(src);
    comptime!(registers.filter(|_| !beside && engine == CopyEngine::Units))
}

/// What the units hold of `stage`'s fill from `src` between its loads and its stores: nothing
/// where they cannot hold it ([`registers_holding_fill`]), the packed words and scales of a fetch
/// that decodes them as it stores them, the lines they loaded otherwise.
#[cube]
pub fn ring_fill_of(stage: &Tile, src: &Tile) -> comptime_type!(RingFill) {
    let registers = registers_holding_fill(stage, src);
    let fetch = stage.register_fetch(src);
    comptime!(match (registers, fetch) {
        (None, _) => RingFill::Unheld,
        (Some(_), Some(FetchedFill::Decoded)) => RingFill::Decoded,
        (Some(_), _) => RingFill::Copied,
    })
}

#[cube]
impl Stages<OperandPair> {
    /// Whether every unit can hold its share of both operands' fill of a slot in registers
    /// between the fill's loads and its stores, within the device's prefetch register budget: what
    /// one stage in flight batches its fill's loads ahead of its stores under.
    #[allow(dead_code)] // Reached through its expand, from the walk.
    pub(crate) fn fills_through_registers(&self) -> comptime_type!(bool) {
        let staged = self.slots.index(FIRST_SLOT);
        let operands = comptime!(staged.data().staged);
        let fixed = staged.has_fixed();
        let lhs = registers_holding_fill(&staged.data().lhs, &self.sources.lhs);
        let rhs = registers_holding_fill(&staged.data().rhs, &self.sources.rhs);
        let budget = register_budget();
        comptime!(
            operands == StagedOperands::Both
                && !fixed
                && self.fillers == 0
                && matches!((lhs, rhs), (Some(l), Some(r)) if fits_registers(l + r, budget))
        )
    }

    /// Whether the stages hold one operand alone, the other read where it lies: what a walk's
    /// steps load a step ahead ([`walk_steps`](Stages::walk_steps)).
    #[allow(dead_code)] // Reached through its expand, from the walk.
    pub(crate) fn reads_one_where_it_lies(&self) -> comptime_type!(bool) {
        let staged = self.slots.index(FIRST_SLOT);
        comptime!(staged.data().staged != StagedOperands::Both)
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

    /// Registers holding one unit's fill of both operands across a contraction; only where the
    /// ring holds its waiting stages in registers, or batches a fill's loads.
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
        let shared = share_page_table(&sources.lhs, &sources.rhs);
        if comptime!(lhs_staged && rhs_staged && shared) {
            register_fetch_shared_pair(
                &staged.data().lhs,
                &staged.data().rhs,
                &sources.lhs,
                &sources.rhs,
                region,
                lhs,
                rhs,
                lhs_scales,
                rhs_scales,
            );
        } else {
            register_fetch_separate_pair(
                lhs_staged,
                rhs_staged,
                &staged.data().lhs,
                &staged.data().rhs,
                &sources.lhs,
                &sources.rhs,
                region,
                lhs,
                rhs,
                lhs_scales,
                rhs_scales,
            );
        }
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
        // later loads past the first ones' stores, and the wait past the loads' arrival. One
        // stage is in flight, so this orders one fill and pipelines nothing.
        schedule_barrier();
        self.slot_mut(slot).meeting().acquire_write();
        schedule_barrier();
        self.store::<Lhs, Rhs>(slot, sources, region, &lhs, &rhs, &lhs_scales, &rhs_scales);
        self.slot_mut(slot).meeting_mut().release_write();
    }
}

#[cube]
impl<P: Payload<P> + Clone + CubeType<ExpandType: Clone>> Stages<P> {
    /// Whether any operand's window is fixed across the walk.
    pub(crate) fn has_fixed(&self) -> comptime_type!(bool) {
        self.slots.index(FIRST_SLOT).has_fixed()
    }

    /// Fill slot `slot`'s fixed operands from `region`'s window.
    pub(crate) fn fill_fixed(&mut self, #[comptime] slot: usize, region: &Region) {
        self.slots
            .index_mut(slot)
            .refill(&self.sources, region, Refill::Once);
    }

    /// Fill slot `slot`'s streamed operands from `region`'s window.
    pub(crate) fn fill_streamed(&mut self, #[comptime] slot: usize, region: &Region) {
        self.slots
            .index_mut(slot)
            .refill(&self.sources, region, Refill::EveryRegion);
    }

    /// [`fill_streamed`](Stages::fill_streamed) for a region the walk proves inside the runs its
    /// operands hold ([`Payload::inside_runs`]).
    pub(crate) fn fill_inside_run(&mut self, #[comptime] slot: usize, region: &Region) {
        let sources = self.sources.inside_runs();
        self.refill_slot(slot, &sources, region, Refill::EveryRegion);
    }

    /// Publish slot `slot`'s last fill where no later fill will (see [`Slot::publish`]).
    pub(crate) fn publish_slot(&mut self, #[comptime] slot: usize) {
        self.slots.index_mut(slot).publish();
    }

    /// Slot `slot`, what it reads where it lies placed at `region`, which it is about to be read
    /// for.
    pub(crate) fn placed_slot(&mut self, #[comptime] slot: usize, region: &Region) -> &mut Slot<P> {
        let held = self.slots.index_mut(slot);
        held.place(&self.sources, region);
        held
    }
}

#[cube]
impl<P: Payload<P> + Clone + CubeType<ExpandType: Clone>> Stages<P> {
    /// Refill slot `slot` from `sources` at `region`, the operands whose refill is `refill`.
    fn refill_slot(
        &mut self,
        #[comptime] slot: usize,
        sources: &P,
        region: &Region,
        #[comptime] refill: Refill,
    ) {
        self.slots.index_mut(slot).refill(sources, region, refill);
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

    pub(crate) fn sources(&self) -> &<T as CubeType>::ExpandType {
        &self.sources
    }
}

/// Fetch both operands of a pair sharing one global page table into register buffers, reusing
/// `lhs`'s pinned entry on `rhs`.
#[cube]
fn register_fetch_shared_pair<Lhs: Numeric, Rhs: Numeric>(
    dst_lhs: &Tile,
    dst_rhs: &Tile,
    src_lhs: &Tile,
    src_rhs: &Tile,
    region: &Region,
    lhs: &mut Array<Vector<Lhs, FL>>,
    rhs: &mut Array<Vector<Rhs, FR>>,
    lhs_scales: &mut Array<u32>,
    rhs_scales: &mut Array<u32>,
) {
    let lhs_cut = src_lhs.at(region);
    let entry = lhs_cut.pinned_page_entry();
    register_fetch_from(dst_lhs, &lhs_cut, lhs, lhs_scales);
    register_fetch_from(
        dst_rhs,
        &src_rhs.with_page_entry(&entry).at(region),
        rhs,
        rhs_scales,
    );
}

/// Fetch each staged operand of a pair into its register buffers independently.
#[cube]
fn register_fetch_separate_pair<Lhs: Numeric, Rhs: Numeric>(
    #[comptime] lhs_staged: bool,
    #[comptime] rhs_staged: bool,
    dst_lhs: &Tile,
    dst_rhs: &Tile,
    src_lhs: &Tile,
    src_rhs: &Tile,
    region: &Region,
    lhs: &mut Array<Vector<Lhs, FL>>,
    rhs: &mut Array<Vector<Rhs, FR>>,
    lhs_scales: &mut Array<u32>,
    rhs_scales: &mut Array<u32>,
) {
    register_fetch_staged(lhs_staged, dst_lhs, src_lhs, region, lhs, lhs_scales);
    register_fetch_staged(rhs_staged, dst_rhs, src_rhs, region, rhs, rhs_scales);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stated room overrides the built stage size and device shared memory when laying out a
    /// ring.
    #[test]
    fn layout_ring_uses_stated_room_over_built_stage() {
        let stated = RingRoom {
            stage_bytes: 36864,
            budget_bytes: 64 * 1024 - 4,
        };
        let ring = layout_ring(
            32768,
            Some(64 * 1024),
            Pipelining::DOUBLE,
            RingFill::Decoded,
            Some(stated),
        );
        assert_eq!((ring.slot_count, ring.held), (1, true));
    }

    /// Without a stated room, the ring is laid out in the built stage size and the cube's shared
    /// memory (unbounded when the device states none).
    #[test]
    fn layout_ring_falls_back_to_built_stage_and_device_shared_memory() {
        let bounded = layout_ring(
            32768,
            Some(64 * 1024),
            Pipelining::DOUBLE,
            RingFill::Decoded,
            None,
        );
        assert_eq!(bounded, RingShape::in_slots(2));
        let unbounded = layout_ring(32768, None, Pipelining::DOUBLE, RingFill::Decoded, None);
        assert_eq!(unbounded, RingShape::in_slots(2));
    }

    /// A stated room whose `stage_bytes` undercounts the built stage panics at expansion time.
    #[test]
    #[should_panic(expected = "should count each slot at least at the 36864 bytes")]
    fn layout_ring_panics_when_stated_stage_bytes_undercounts_built_stage() {
        let undercounted = RingRoom {
            stage_bytes: 32768,
            budget_bytes: 64 * 1024,
        };
        layout_ring(
            36864,
            Some(64 * 1024),
            Pipelining::DOUBLE,
            RingFill::Decoded,
            Some(undercounted),
        );
    }

    /// A stated room whose `budget_bytes` exceeds the device's shared memory panics at expansion
    /// time.
    #[test]
    #[should_panic(expected = "should not exceed the cube's 65536 bytes")]
    fn layout_ring_panics_when_stated_budget_exceeds_device_shared_memory() {
        let over_budget = RingRoom {
            stage_bytes: 16 * 1024,
            budget_bytes: 64 * 1024 + 4,
        };
        layout_ring(
            16 * 1024,
            Some(64 * 1024),
            Pipelining::DOUBLE,
            RingFill::Decoded,
            Some(over_budget),
        );
    }
}
