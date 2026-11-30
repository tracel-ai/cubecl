//! What a walk's slots hold ([`Payload`]).

use cubecl::prelude::*;

use crate::*;

/// One operand as a slot plans it.
#[derive(Clone, PartialEq, Debug)]
pub struct StageOperand {
    /// Who moves this operand's bytes into its stage.
    pub delivery: Delivery,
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
    pub width_cells: Option<usize>,
    /// The Dimension a contraction sums the staged operands along, where the caller states one.
    pub contracted: Option<Dimension>,
    /// The element a stage that decodes its operand holds; `f32` where `None`.
    pub decoded: Option<ElemType>,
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
