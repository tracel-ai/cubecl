//! What a walk's slots hold ([`Payload`]).

use cubecl::prelude::*;

use crate::operand::copy_engine::CopyEngine;
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::partition::level::Level;
use crate::space::region::Region;
use crate::stage::base::StageStorage;
use crate::stage::pipeline::plan::Refill;
use crate::stage::pipeline::room::RingFill;
use crate::stage::rendezvous::base::Meeting;
use crate::tile::base::Tile;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::stage::StageOwner;
use crate::tile::placement::Placement;

/// One operand as a slot plans it.
#[derive(Clone, PartialEq, Debug)]
pub struct StageOperand {
    /// The engine that moves this operand's bytes into its stage.
    pub delivery: CopyEngine,
    /// The dimensions the operand spans.
    pub space: Space,
    /// The keys of a table the operand has yet to read ([`Indexing`]): its window moves along
    /// them too, though it spans none of them.
    pub keys: Vec<Dimension>,
}

/// What a caller asks of an operand's stage, whatever level it stages.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct StageRequest {
    /// The storage the stage is laid out as.
    pub storage: StageStorage,
    /// The line width the stage is served at, in cells; `None` for the stage's own.
    pub width: Option<usize>,
    /// The Dimension a contraction sums the operand along (or the first operand of a pair),
    /// where the caller states one.
    pub contracted: Option<Dimension>,
    /// The Dimension a contraction sums the second operand of a pair along (`None` means the
    /// second operand states no contraction).
    pub rhs_contracted: Option<Dimension>,
    /// The element a stage that decodes its operand holds; `f32` where `None`.
    pub decoded: Option<ElemType>,
}

impl StageRequest {
    /// This request narrowed for the second operand of an [`OperandPair`](super::pair::OperandPair).
    pub fn for_rhs(&self) -> Self {
        Self {
            contracted: self.rhs_contracted,
            rhs_contracted: None,
            ..self.clone()
        }
    }
}

/// What shapes a slot's buffers: the level and depth it stages at, what its caller asks of it,
/// and who holds them.
#[derive(Clone, PartialEq, Debug)]
pub struct StageSpec {
    pub level: Level,
    pub depth: usize,
    pub request: StageRequest,
    pub owner: StageOwner,
}

/// One operand or two, staged and filled as one.
#[cube]
pub trait Payload<Me: CubeType>: CubeType {
    /// These operands as a slot plans them, in the order this payload holds them: `None` for one
    /// read where it lies.
    fn operands(&self) -> comptime_type!(Vec<Option<StageOperand>>);

    /// A staged copy of these operands, reusing `first`'s buffer where `refills` marks it
    /// [`Shared`](Refill::Shared).
    fn staged(
        &self,
        first: &Me,
        #[comptime] spec: StageSpec,
        #[comptime] refills: Vec<Refill>,
    ) -> Me;

    /// Free the shared memory this payload's stages hold, for what is declared after it to take.
    fn free(&self);

    /// These operands, each one staged moved by the engine the Lowering chooses for its stage of
    /// `level` as `request` asks and `owner` owns ([`CopyEngine::for_move`]).
    fn moved_by_lowering(
        &self,
        #[comptime] level: Level,
        #[comptime] request: StageRequest,
        #[comptime] owner: StageOwner,
    ) -> Me;

    /// What every unit holds of its share of this slot's fill from `src` between the fill's loads
    /// and its stores, over every operand it stages ([`RingFill::beside`]): what the ring's
    /// waiting stages can wait in.
    ///
    /// # Assumptions
    ///
    /// - `self` is a slot staged from `src`.
    ///
    /// # Guarantees
    ///
    /// - Returns [`RingFill::Copied`] or [`RingFill::Decoded`] only where the payload supports the
    ///   register-held schedule and every staged operand can be fetched into registers; otherwise
    ///   returns [`RingFill::Unheld`].
    fn ring_fill(&self, src: &Me) -> comptime_type!(RingFill);

    /// The bytes of shared memory this slot's stages take.
    fn stage_bytes(&self) -> comptime_type!(usize);

    /// This payload as its reader takes it at `region`: what it stages, and `src`'s window of each
    /// operand `refills` reads in place ([`InPlace`](Refill::InPlace)).
    #[allow(dead_code)] // Reached through its expand, from the schedules.
    fn placed_at(&self, src: &Me, region: &Region, #[comptime] refills: Vec<Refill>) -> Me;

    /// These operands read where a walk proved its region inside their runs
    /// ([`Tile::inside_run`]).
    #[allow(dead_code)] // Reached through its expand, from the schedules' steady laps.
    fn inside_runs(&self) -> Me;

    /// Bring `src`'s window at `region` into this payload, for each operand whose refill is `only`.
    fn bring(
        &mut self,
        src: &Me,
        meeting: &Meeting,
        region: &Region,
        #[comptime] refills: Vec<Refill>,
        #[comptime] only: Refill,
    );
}

/// One operand's stage, placed in the operand's nest at the depth the walk's regions sit below.
/// The nest's levels come with it: a plane's window of the stage is the plane's, and a landing
/// out of it takes a window for every plane the levels lay out.
#[cube]
pub fn stage_one(operand: &Tile, #[comptime] spec: StageSpec) -> Tile {
    // An operand whose table this level reads stages one region of it: one slab, not the stack.
    let shaped = operand.shaped_for(spec.level.clone());
    let operand = &shaped;
    let define!(Staged) = operand.staged_element(spec.request.decoded);
    let stage = Memory::stage::<Staged>(operand, &spec.level, spec.request.clone(), spec.owner);
    let stage = Tile::new::<Staged>(
        stage.kind().clone(),
        comptime!(Placement::new(
            stage.placement().space.clone(),
            spec.depth,
            operand.placement().levels.clone()
        )),
    );
    stage.with_scales_staged(operand, comptime!(spec))
}

/// Fill `operand` with `src`'s window at `region` behind `meeting`, where it is `refilled`.
#[cube]
pub fn bring_if_refilled(
    operand: &mut Tile,
    src: &Tile,
    meeting: &Meeting,
    region: &Region,
    #[comptime] refilled: bool,
) {
    if refilled {
        meeting.fill(operand, &src.at(region));
    }
}

/// `operand` moved into its stage of `level`, asked as `request` and owned by `owner`, by the
/// engine the Lowering chooses for it ([`CopyEngine::for_move`]).
#[cube]
pub fn moved_by_lowering(
    operand: &Tile,
    #[comptime] level: &Level,
    #[comptime] request: &StageRequest,
    #[comptime] owner: StageOwner,
) -> Tile {
    intrinsic!(|scope| crate::stage::pipeline::engines::moved_by_lowering(
        scope, operand, level, request, owner
    ))
}

/// The bytes of shared memory `stage` takes, as its buffers are declared: its cells at the width
/// each is stored, with the padding its storage lays between rows and blocks, plus any scales
/// staged beside them, which the ring's slots take whole.
#[cube]
pub fn stage_bytes_of(stage: &Tile) -> comptime_type!(usize) {
    let values = stage.mem("stage_bytes_of").store().declared_bytes();
    let scales = stage.staged_scales_bytes();
    comptime!(values + scales)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    #[test]
    fn for_rhs_selects_rhs_contracted_and_preserves_other_fields() {
        let request = StageRequest {
            storage: StageStorage::STRIDED,
            width: Some(4),
            contracted: Some(M),
            rhs_contracted: Some(K),
            decoded: Some(ElemType::Float(FloatKind::F16)),
        };
        assert_eq!(
            request.for_rhs(),
            StageRequest {
                storage: StageStorage::STRIDED,
                width: Some(4),
                contracted: Some(K),
                rhs_contracted: None,
                decoded: Some(ElemType::Float(FloatKind::F16)),
            }
        );
    }
}
