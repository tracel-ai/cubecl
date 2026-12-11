//! What a walk that contracts its stages step by step asks of the kernel at each step.

use cubecl::prelude::*;

use crate::space::region::Region;
use crate::tile::base::Tile;

/// How a kernel contracts each stage step by step ([`Stages::walk_steps`](crate::Stages::walk_steps)), so the walk can load
/// the operand its stages do not hold a step ahead of the contraction that reads it, wherever
/// more than one stage is in flight ([`Pipelining`](crate::stage::Pipelining)). With one stage in flight, the walk
/// contracts each stage whole ([`contract_stage`](StepContractor::contract_stage)).
///
/// # Assumptions
///
/// - [`steps`](StepContractor::steps) is the same for every region of one walk.
/// - [`load`](StepContractor::load) reads only the operand the stages do not hold, never a stage.
///
/// # Guarantees
///
/// - [`contract_stage`](StepContractor::contract_stage), and [`contract`](StepContractor::contract) of every step
///   with the tile [`load`](StepContractor::load) of that step returned, each add the region's product
///   once, in whatever order the steps' loads and contractions interleave, each contraction
///   after its load.
#[cube]
pub trait StepContractor: CubeType {
    /// Contract the stage `lhs` and `rhs` hold for `region`, reading it whole.
    fn contract_stage(&self, region: &Region, lhs: &Tile, rhs: &Tile);

    /// The steps it contracts `region` in, one at a time.
    fn steps(&self, region: &Region) -> comptime_type!(usize);

    /// Load step `step` of the operand the stages do not hold, out of `lhs` and `rhs` placed at
    /// `region`.
    fn load(&self, region: &Region, lhs: &Tile, rhs: &Tile, #[comptime] step: usize) -> Tile;

    /// Contract step `step` of `region` with `held`, what [`load`](StepContractor::load) returned for it,
    /// out of `lhs` and `rhs` placed at `region`.
    fn contract(
        &self,
        region: &Region,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] step: usize,
        held: &Tile,
    );
}
