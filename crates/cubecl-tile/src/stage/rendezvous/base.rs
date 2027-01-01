//! [`Meeting`], the fill-vs-read rendezvous of one staging slot, and its [`Rendezvous`] strategy.

use crate::stage::transport::base::fill_from;
use crate::tile::kind::base::TileKindExpand;
use cubecl::prelude::barrier::Barrier;
use cubecl::prelude::*;

use crate::layout::row_arrangement::StageOrder;
use crate::operand::copy_engine::{CopyEngine, Issuer, Landing};
use crate::space::base::Space;
use crate::stage::engine::tma::issue_box;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::stage::StageOwner;

/// How a slot rendezvouses its fill against its read, fixed at construction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rendezvous {
    /// Cooperative copy, synchronized by one `sync_cube` per phase.
    Cube,
    /// Cooperative copy into a stage one plane owns, synchronized by one `sync_plane` per phase.
    ///
    /// Every plane of the cube still has to reach the same count of them: a backend with no
    /// plane-wide barrier (WGSL) lowers `sync_plane` to the workgroup's.
    Plane,
    /// A `full`/`empty` mbarrier pair: an async copy (TMA, `cp.async`), or planes that only fill.
    Barrier,
}

impl Rendezvous {
    /// Join the rendezvous of a slot's sources over a walk `fillers` planes fill, for stages
    /// `owner` holds; `Barrier` wins, and a plane's own stages meet on `sync_plane`.
    ///
    /// Panics on a plane's own stages filled by a bulk copy or by planes set aside to fill: both
    /// meet on barriers the whole cube arms.
    pub fn for_deliveries(
        deliveries: &[CopyEngine],
        fillers: usize,
        owner: StageOwner,
    ) -> Rendezvous {
        assert!(
            !deliveries.is_empty(),
            "Slot: a slot must have at least one delivery"
        );
        match owner {
            StageOwner::Plane { .. } => Self::for_plane_stages(deliveries, fillers),
            StageOwner::Cube { .. } => Self::for_cube_stage(deliveries, fillers),
        }
    }

    /// Whether a barrier slot needs every unit to publish its writes.
    pub fn collective_full(deliveries: &[CopyEngine]) -> bool {
        deliveries
            .iter()
            .any(|delivery| delivery.issuer() == Issuer::Unit)
    }

    /// Whether a barrier slot's units copy asynchronously, which `full` must track before it flips.
    pub fn commits(deliveries: &[CopyEngine]) -> bool {
        deliveries
            .iter()
            .any(|delivery| delivery.landing() == Landing::Arrivals)
    }

    /// Whether a barrier slot's barriers must be fenced into the async proxy once initialized:
    /// only a delivery counted in bytes completes on them from there. The fence is sm90+, so a
    /// slot without one must not emit it.
    pub fn fences(deliveries: &[CopyEngine]) -> bool {
        deliveries
            .iter()
            .any(|delivery| delivery.landing() == Landing::Bytes)
    }
}

impl Rendezvous {
    /// The synchronization required to materialize a source delivered by `engine` in a staging
    /// slot: the cube's for a stage the units wrote themselves, an mbarrier for any other.
    pub fn for_engine(engine: CopyEngine) -> Rendezvous {
        match engine.landing() {
            Landing::OnReturn => Rendezvous::Cube,
            Landing::Arrivals | Landing::Bytes => Rendezvous::Barrier,
        }
    }

    /// [`for_deliveries`](Self::for_deliveries) of a plane's own stages: they meet on
    /// `sync_plane`.
    fn for_plane_stages(deliveries: &[CopyEngine], fillers: usize) -> Rendezvous {
        assert!(
            fillers == 0
                && deliveries
                    .iter()
                    .all(|&delivery| Self::for_engine(delivery) == Rendezvous::Cube),
            "Slot: a stage one plane owns is filled by that plane's units alone, so neither an \
             async copy nor planes set aside to fill can deliver it"
        );
        Rendezvous::Plane
    }

    /// [`for_deliveries`](Self::for_deliveries) of the cube's stage: `Barrier` wins.
    fn for_cube_stage(deliveries: &[CopyEngine], fillers: usize) -> Rendezvous {
        let floor = if fillers > 0 {
            Rendezvous::Barrier
        } else {
            Rendezvous::Cube
        };
        deliveries.iter().fold(floor, |sync, &delivery| {
            match (sync, Self::for_engine(delivery)) {
                (Rendezvous::Barrier, _) | (_, Rendezvous::Barrier) => Rendezvous::Barrier,
                (Rendezvous::Cube, Rendezvous::Cube) => Rendezvous::Cube,
                (Rendezvous::Plane, _) | (_, Rendezvous::Plane) => {
                    unreachable!("a delivery asks for the cube or a barrier, never a plane")
                }
            }
        })
    }
}

/// The rendezvous for one slot and the barriers it owns.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub enum Meeting {
    /// Synchronous cooperative copy, synchronized by one `sync_cube` per phase.
    Cube,
    /// Synchronous cooperative copy into a stage one plane owns, synchronized by one `sync_plane`
    /// per phase ([`Rendezvous::Plane`]).
    Plane,
    /// Async producer/consumer over a `full`/`empty` mbarrier pair, one parity each.
    Barrier {
        /// Producer to consumer: flips once declared arrivals and TMA bytes land.
        full: Shared<Barrier>,
        /// Consumer to producer: flips once every reader has freed the slot.
        empty: Shared<Barrier>,
        /// Whether `full` counts every producer's arrival or only the elected issuer's.
        all_publish: bool,
        /// Whether each producer hands `full` its async copies before it arrives, so the phase
        /// waits for their bytes too ([`CopyEngine::AsyncCopy`]).
        commits: bool,
        /// The unit that issues this slot's bulk copies and declares their bytes.
        elected: u32,
        /// `full`'s parity, flipped by the producer's release.
        writes: u32,
        /// `empty`'s parity, flipped by the consumer's release.
        reads: u32,
    },
}

#[cube]
impl Meeting {
    /// Allocate the pipeline for `sync`; for [`Barrier`](Rendezvous::Barrier), arm and fence the
    /// mbarrier pair. Must run while every unit of the cube is present.
    pub fn new(
        #[comptime] sync: Rendezvous,
        #[comptime] collective_full: bool,
        #[comptime] commits: bool,
        #[comptime] fences: bool,
        #[comptime] fillers: usize,
    ) -> Meeting {
        match sync {
            Rendezvous::Cube => Meeting::new_Cube(),
            Rendezvous::Plane => Meeting::new_Plane(),
            Rendezvous::Barrier => {
                Meeting::new_barrier_pair(collective_full, commits, fences, fillers)
            }
        }
    }

    /// Units that arrive on `full`: the filling planes' where the cube sets planes aside, since
    /// they alone fill, whatever share of the fill is cooperative.
    pub fn producers(#[comptime] collective_full: bool, #[comptime] fillers: usize) -> u32 {
        if fillers > 0 {
            comptime!(fillers as u32) * CUBE_DIM_X
        } else {
            Meeting::cube_producers_given_collective_full(collective_full)
        }
    }

    /// Units that arrive on `empty`: the ones that read the slot.
    pub fn consumers(#[comptime] fillers: usize) -> u32 {
        if fillers == 0 {
            CUBE_DIM
        } else {
            CUBE_DIM - comptime!(fillers as u32) * CUBE_DIM_X
        }
    }

    /// The unit that issues a bulk copy and declares its bytes.
    pub fn elected(#[comptime] fillers: usize) -> u32 {
        if fillers == 0 {
            0u32.runtime()
        } else {
            Meeting::consumers(fillers)
        }
    }

    /// Producer acquire: wait until the slot is free; a `Plane` slot waits on `sync_plane`.
    pub fn acquire_write(&self) {
        match self {
            Meeting::Barrier { empty, writes, .. } => empty.wait_parity(*writes ^ 1),
            Meeting::Cube => sync_cube(),
            Meeting::Plane => sync_plane(),
        }
    }

    /// Producer release: publish the fill, async copies included ([`Meeting::producers`] say
    /// who arrives).
    pub fn release_write(&mut self) {
        match self {
            Meeting::Barrier {
                full,
                all_publish,
                commits,
                elected,
                writes,
                ..
            } => Meeting::release_barrier_write(full, *all_publish, *commits, *elected, writes),
            Meeting::Cube | Meeting::Plane => {}
        }
    }

    /// Consumer acquire: wait for the slot's fill.
    pub fn acquire_read(&self) {
        match self {
            Meeting::Barrier { full, reads, .. } => full.wait_parity(*reads),
            Meeting::Cube | Meeting::Plane => {}
        }
    }

    /// Read behind this meeting: wait for the slot's fill, run `read`, then free the slot.
    pub fn read_with(&mut self, read: impl FnOnce()) {
        self.acquire_read();
        read();
        self.release_read();
    }

    /// Consumer release: free the slot.
    pub fn release_read(&mut self) {
        match self {
            Meeting::Barrier { empty, reads, .. } => Meeting::release_barrier_read(empty, reads),
            Meeting::Cube | Meeting::Plane => {}
        }
    }

    /// End the rendezvous once its walk is over: a barrier pair is invalidated, so a ring built in
    /// the same shared memory afterwards, as a ring built in a loop is, initializes new barriers
    /// rather than reinitializing ones whose phases have moved, whose waits may then never
    /// complete. Every unit of the cube meets first, so none still waits on them.
    pub fn end(&self) {
        match self {
            Meeting::Barrier { full, empty, .. } => Meeting::end_barrier_pair(full, empty),
            Meeting::Cube | Meeting::Plane => {}
        }
    }

    /// Publish the slot's last fill where no later fill will ([`Slot::publish`]).
    pub fn publish(&self) {
        match self {
            Meeting::Cube => sync_cube(),
            Meeting::Plane => sync_plane(),
            Meeting::Barrier { .. } => {}
        }
    }

    /// Fill staged `dst` from `src`, spread over the units `dst`'s copy level names
    /// ([`Level::copied_by`]).
    pub fn fill(&self, dst: &mut Tile, src: &Tile) {
        // Bound before the match, which borrows the kind.
        let space = comptime!(dst.placement().space.clone());
        let staged = dst.packing();
        let order = dst.stage_order();
        let quantized = src.quantized();
        let placed = src.is_placed();
        let src_packing = src.packing();
        let transposed_packed = comptime!(
            order != StageOrder::AsSource
                && !quantized
                && !placed
                && src_packing.is_transposable_packed()
        );
        if src.decodes_into(staged) && comptime!(!transposed_packed) {
            dst.dequantize_from(src);
        } else {
            self.fill_with_scales(dst, src, &space);
        }
    }
}

#[cube]
impl Meeting {
    /// [`new`](Meeting::new) for [`Barrier`](Rendezvous::Barrier): arm the mbarrier pair, fence
    /// it into the async proxy where `fences`, and meet the cube.
    fn new_barrier_pair(
        #[comptime] collective_full: bool,
        #[comptime] commits: bool,
        #[comptime] fences: bool,
        #[comptime] fillers: usize,
    ) -> Meeting {
        let full = Barrier::shared(Meeting::producers(collective_full, fillers), UNIT_POS == 0);
        let empty = Barrier::shared(Meeting::consumers(fillers), UNIT_POS == 0);
        if fences {
            sync_async_proxy_shared();
        }
        sync_cube();
        let elected = Meeting::elected(fillers);
        let all_publish = collective_full || fillers > 0;
        Meeting::new_Barrier(full, empty, all_publish, commits, elected, 0, 0)
    }

    /// [`producers`](Meeting::producers) where no planes are set aside: every unit of the cube
    /// where each publishes its writes, else the elected one alone.
    fn cube_producers_given_collective_full(#[comptime] collective_full: bool) -> u32 {
        if collective_full {
            CUBE_DIM
        } else {
            1u32.runtime()
        }
    }

    /// [`release_write`](Meeting::release_write) of a barrier pair: publish on `full` where this
    /// unit arrives, then flip the write parity.
    fn release_barrier_write(
        full: &mut Shared<Barrier>,
        all_publish: bool,
        commits: bool,
        elected: u32,
        writes: &mut u32,
    ) {
        if all_publish || UNIT_POS == elected {
            Meeting::arrive_on_full(full, commits);
        }
        *writes ^= 1;
    }

    /// Arrive on `full`, handing it this unit's async copies first where it `commits`.
    fn arrive_on_full(full: &mut Shared<Barrier>, commits: bool) {
        // Handed over before the arrival, so the phase cannot flip on the arrivals
        // with this unit's copies still in flight.
        if commits {
            full.commit_copy_async();
        }
        full.arrive();
    }

    /// [`release_read`](Meeting::release_read) of a barrier pair: free the slot on `empty`, then
    /// flip the read parity.
    fn release_barrier_read(empty: &mut Shared<Barrier>, reads: &mut u32) {
        empty.arrive();
        *reads ^= 1;
    }

    /// [`end`](Meeting::end) of a barrier pair: once the cube meets, one unit invalidates both.
    /// No second meeting is needed: the unit that invalidates is the one that initializes a pair
    /// built again in their place, and [`Barrier::shared`] meets the cube before any other unit
    /// touches it; the pair's memory is never freed to anything else.
    fn end_barrier_pair(full: &Shared<Barrier>, empty: &Shared<Barrier>) {
        sync_cube();
        if UNIT_POS == 0 {
            Meeting::invalidate_barrier_pair(full, empty);
        }
    }

    /// Invalidate `full` and `empty`.
    fn invalidate_barrier_pair(full: &Shared<Barrier>, empty: &Shared<Barrier>) {
        full.invalidate();
        empty.invalidate();
    }

    /// [`fill`](Meeting::fill) a source filled through its transport (copying as it lies or
    /// unpacking an unscaled non-index packed source along a run), and any scales staged beside
    /// it.
    fn fill_with_scales(&self, dst: &mut Tile, src: &Tile, #[comptime] space: &Space) {
        self.fill_as_it_lies(dst, src, space);
        dst.fill_scales_from(src, self);
    }

    /// [`fill`](Meeting::fill) a source's values through its transport (copying as it lies or
    /// unpacking an unscaled non-index packed source along a run).
    fn fill_as_it_lies(&self, dst: &mut Tile, src: &Tile, #[comptime] space: &Space) {
        match self {
            Meeting::Barrier { full, elected, .. } => {
                Meeting::fill_on_barrier(dst, src, full, *elected, space)
            }
            Meeting::Cube | Meeting::Plane => dst.copy_from(src),
        }
    }

    /// [`fill_as_it_lies`](Meeting::fill_as_it_lies) on a barrier pair whose `full` barrier the
    /// `elected` unit announces a box's bytes on.
    fn fill_on_barrier(
        dst: &mut Tile,
        src: &Tile,
        full: &Shared<Barrier>,
        elected: u32,
        #[comptime] space: &Space,
    ) {
        let define!(Served) = dst.element();
        match (dst.kind_mut(), &src.kind()) {
            (TileKind::Memory(d), TileKind::TmaGmem(s)) => issue_box::<Served>(d, s, full, elected),
            (TileKind::Memory(d), TileKind::Memory(s)) => fill_from::<Served>(d, s, space),
            (TileKind::Memory(d), TileKind::Procedural(s)) => d.fill_procedural::<Served>(s, space),
            _ => panic!("Meeting::fill: unsupported kind pairing"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_units_own_writes_share_a_cube_pipeline() {
        assert_eq!(
            Rendezvous::for_deliveries(&[CopyEngine::Units], 0, StageOwner::CUBE),
            Rendezvous::Cube
        );
    }

    #[test]
    fn the_units_writes_and_tma_share_a_barrier_pipeline() {
        assert_eq!(
            Rendezvous::for_deliveries(&[CopyEngine::Units, CopyEngine::Tma], 0, StageOwner::CUBE),
            Rendezvous::Barrier
        );
        assert!(Rendezvous::collective_full(&[
            CopyEngine::Units,
            CopyEngine::Tma
        ]));
    }

    /// An async copy lands after the fill returns, so only the barrier publishes it, and every
    /// unit issued a share it has to hand over.
    #[test]
    fn an_async_copy_rendezvouses_on_a_barrier_every_unit_commits_to() {
        let deliveries = [CopyEngine::AsyncCopy];
        assert_eq!(
            Rendezvous::for_deliveries(&deliveries, 0, StageOwner::CUBE),
            Rendezvous::Barrier
        );
        assert!(Rendezvous::collective_full(&deliveries));
        assert!(Rendezvous::commits(&deliveries));
        assert!(!Rendezvous::commits(&[CopyEngine::Tma, CopyEngine::Units]));
    }

    /// Only a delivery counted in bytes completes on the barrier from the async proxy. `cp.async`
    /// stays in the generic proxy, and the fence it would otherwise emit does not exist before
    /// sm90.
    #[test]
    fn only_a_box_fences_the_barrier_into_the_async_proxy() {
        assert!(Rendezvous::fences(&[CopyEngine::Tma]));
        assert!(Rendezvous::fences(&[CopyEngine::Units, CopyEngine::Tma]));
        assert!(!Rendezvous::fences(&[CopyEngine::AsyncCopy]));
        assert!(!Rendezvous::fences(&[CopyEngine::Units]));
    }

    #[test]
    fn pure_tma_keeps_its_single_producer_arrival() {
        assert!(!Rendezvous::collective_full(&[CopyEngine::Tma]));
    }

    #[test]
    fn a_filled_slot_rendezvouses_on_a_barrier_whatever_delivered_it() {
        assert_eq!(
            Rendezvous::for_deliveries(&[CopyEngine::Units], 1, StageOwner::CUBE),
            Rendezvous::Barrier
        );
    }

    /// A plane's own stages meet on its own barrier, whatever copy fills them.
    #[test]
    fn a_planes_own_stage_rendezvouses_on_the_plane() {
        let owner = StageOwner::Plane { planes: 4 };
        assert_eq!(
            Rendezvous::for_deliveries(&[CopyEngine::Units], 0, owner),
            Rendezvous::Plane
        );
    }

    /// A bulk copy's barrier is armed by the whole cube, which a plane walking its own stages
    /// never meets.
    #[test]
    #[should_panic(expected = "filled by that plane's units alone")]
    fn a_planes_own_stage_takes_no_bulk_copy() {
        Rendezvous::for_deliveries(&[CopyEngine::Tma], 0, StageOwner::Plane { planes: 4 });
    }

    /// Planes set aside to fill are planes the owning plane's units are not.
    #[test]
    #[should_panic(expected = "filled by that plane's units alone")]
    fn a_planes_own_stage_takes_no_filling_planes() {
        Rendezvous::for_deliveries(&[CopyEngine::Units], 1, StageOwner::Plane { planes: 4 });
    }

    #[test]
    fn for_engine_maps_landing_to_cube_or_barrier() {
        assert_eq!(Rendezvous::for_engine(CopyEngine::Units), Rendezvous::Cube);
        assert_eq!(
            Rendezvous::for_engine(CopyEngine::LoadMatrix),
            Rendezvous::Cube
        );
        assert_eq!(
            Rendezvous::for_engine(CopyEngine::AsyncCopy),
            Rendezvous::Barrier
        );
        assert_eq!(Rendezvous::for_engine(CopyEngine::Tma), Rendezvous::Barrier);
    }

    fn fill_packed_fp8_into_stage(
        dst_order: StageOrder,
        placed: bool,
    ) -> (
        Scope,
        Vec<pliron::context::Ptr<pliron::operation::Operation>>,
    ) {
        use crate::layout::row_arrangement::base::RowChunks;
        use crate::operand::packing::{Field, Packing};
        use crate::space::dimension::Dimension;
        use crate::stage::base::StageStorage;
        use crate::test_scope::test_scope;
        use crate::tile::kind::memory::base::Memory;
        use crate::tile::kind::memory::stage::SmemStage;
        use cubecl::ir::types::Fp8Format;
        use pliron::linked_list::ContainsLinkedList;

        const K: Dimension = Dimension(0);
        const N: Dimension = Dimension(1);

        let scope = test_scope();
        let space = Space::new(&[(K, 16), (N, 16)]);
        let dst_storage = StageStorage::Tiled {
            block: vec![(K, 16), (N, 16)],
            chunks: RowChunks::Padded,
            order: dst_order,
        };
        let mut dst = Memory::__expand_smem::<half::f16>(&scope, &space, 1, dst_storage, 64);
        let src_stage = SmemStage {
            space,
            vector_size: 8,
            storage: StageStorage::STRIDED,
            units: Some(64),
            alignment: None,
            owner: StageOwner::CUBE,
        };
        let src = Memory::__expand_smem_packed::<u32>(
            &scope,
            &src_stage,
            Packing::Packed {
                field: Field::Fp8(Fp8Format::E4M3),
            },
        );
        let src = if placed {
            src.__expand_placed_method(&scope)
        } else {
            src
        };
        MeetingExpand::Cube.__expand_fill_method(&scope, &mut dst, &src);
        let block = scope.state().entry_func.get_entry_block(scope.ctx());
        let ops = block.deref(scope.ctx()).iter(scope.ctx()).collect();
        (scope, ops)
    }

    #[test]
    fn meeting_fill_transposes_unscaled_packed_source_into_along_run_stage() {
        use crate::dialect::{CopyOp, DequantizeOp};
        use crate::space::dimension::Dimension;
        use cubecl_ir::dialect::base::OperationPtrExt;

        let (scope, ops) = fill_packed_fp8_into_stage(
            StageOrder::AlongRun {
                dimension: Dimension(0),
                run: 8,
            },
            false,
        );
        let ctx = scope.ctx();
        assert!(ops.iter().any(|&op| op.is_op::<CopyOp>(ctx)));
        assert!(!ops.iter().any(|&op| op.is_op::<DequantizeOp>(ctx)));
    }

    #[test]
    fn meeting_fill_dequantizes_unscaled_packed_source_into_as_source_stage() {
        use crate::dialect::{CopyOp, DequantizeOp};
        use cubecl_ir::dialect::base::OperationPtrExt;

        let (scope, ops) = fill_packed_fp8_into_stage(StageOrder::AsSource, false);
        let ctx = scope.ctx();
        assert!(ops.iter().any(|&op| op.is_op::<DequantizeOp>(ctx)));
        assert!(!ops.iter().any(|&op| op.is_op::<CopyOp>(ctx)));
    }

    #[test]
    fn meeting_fill_dequantizes_placed_packed_source_into_along_run_stage() {
        use crate::dialect::{CopyOp, DequantizeOp};
        use crate::space::dimension::Dimension;
        use cubecl_ir::dialect::base::OperationPtrExt;

        let (scope, ops) = fill_packed_fp8_into_stage(
            StageOrder::AlongRun {
                dimension: Dimension(0),
                run: 8,
            },
            true,
        );
        let ctx = scope.ctx();
        assert!(ops.iter().any(|&op| op.is_op::<DequantizeOp>(ctx)));
        assert!(!ops.iter().any(|&op| op.is_op::<CopyOp>(ctx)));
    }
}
