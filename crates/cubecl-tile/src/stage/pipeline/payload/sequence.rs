//! An arbitrary-arity operand sequence payload: `0..N` operands staged or read in place together.

use cubecl::prelude::*;

use crate::space::partition::level::Level;
use crate::space::region::Region;
use crate::stage::pipeline::base::ring_fill_of;
use crate::stage::pipeline::plan::Refill;
use crate::stage::pipeline::room::RingFill;
use crate::stage::rendezvous::base::Meeting;
use crate::tile::base::Tile;
use crate::tile::kind::memory::stage::StageOwner;

use super::base::{
    Payload, PayloadExpand, StageOperand, StageRequest, StageSpec, bring_if_refilled,
    moved_by_lowering, stage_bytes_of, stage_one,
};

/// A comptime-length sequence of operands a walk takes together, each individually staged or read
/// in place.
///
/// # Assumptions
///
/// `staged.len() == operands.len()` at expansion time.
///
/// # Guarantees
///
/// Each operand keeps its index in the payload; staged operands select their `CopyEngine`
/// independently via Lowering, while unstaged operands are read at each walk region in place.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct OperandSequence {
    pub operands: Sequence<Tile>,
    #[cube(comptime)]
    pub staged: Vec<bool>,
}

#[cube]
impl OperandSequence {
    /// Build a sequence payload from `operands` and per-operand `staged` flags.
    pub fn new(operands: Sequence<Tile>, #[comptime] staged: Vec<bool>) -> OperandSequence {
        comptime!(assert_eq!(
            operands.len(),
            staged.len(),
            "OperandSequence::new: staged flags length should match operands length"
        ));
        OperandSequence { operands, staged }
    }

    /// Number of operands in this sequence.
    pub fn len(&self) -> comptime_type!(usize) {
        comptime!(self.staged.len())
    }

    /// Whether this sequence holds zero operands.
    pub fn is_empty(&self) -> comptime_type!(bool) {
        comptime!(self.staged.is_empty())
    }

    /// Borrow operand `index` of this sequence.
    pub fn at(&self, #[comptime] index: usize) -> &Tile {
        self.operands.index(index)
    }
}

#[cube]
fn staged_entry(
    operand: &Tile,
    first: &Tile,
    #[comptime] spec: StageSpec,
    #[comptime] refill: Refill,
) -> Tile {
    match refill {
        Refill::EveryRegion | Refill::Once => stage_one(operand, spec),
        Refill::Shared => first.clone(),
        Refill::InPlace => operand.clone(),
    }
}

#[cube]
fn entry_at(held: &Tile, src: &Tile, region: &Region, #[comptime] refill: Refill) -> Tile {
    match refill {
        Refill::EveryRegion | Refill::Once | Refill::Shared => held.clone(),
        Refill::InPlace => src.at(region),
    }
}

#[cube]
impl Payload<OperandSequence> for OperandSequence {
    fn operands(&self) -> comptime_type!(Vec<Option<StageOperand>>) {
        intrinsic!(|scope| {
            let mut values = Vec::with_capacity(self.staged.len());
            let mut scales = Vec::new();
            for (i, &staged) in self.staged.iter().enumerate() {
                let op = self.operands.__expand_index_method(scope, i.into());
                if staged {
                    values.push(Some(op.__expand_stage_operand_method(scope)));
                    scales.extend(
                        op.__expand_scale_operands_method(scope)
                            .into_iter()
                            .map(Some),
                    );
                } else {
                    values.push(None);
                }
            }
            values.extend(scales);
            values
        })
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "cube #[unroll] loop indexes both Sequence and comptime Vec"
    )]
    fn staged(
        &self,
        first: &OperandSequence,
        #[comptime] spec: StageSpec,
        #[comptime] refills: Vec<Refill>,
    ) -> OperandSequence {
        let count = comptime!(self.staged.len());
        let mut staged_ops = Sequence::<Tile>::new();
        #[unroll]
        for i in 0..count {
            let entry = staged_entry(
                self.operands.index(i),
                first.operands.index(i),
                comptime!(spec.clone()),
                comptime!(refills[i]),
            );
            staged_ops.push(entry);
        }
        OperandSequence {
            operands: staged_ops,
            staged: comptime!(self.staged.clone()),
        }
    }

    fn free(&self) {
        let count = comptime!(self.staged.len());
        #[unroll]
        for i in 0..count {
            if comptime!(self.staged[i]) {
                self.operands.index(i).free_stage();
            }
        }
    }

    fn moved_by_lowering(
        &self,
        #[comptime] level: Level,
        #[comptime] request: StageRequest,
        #[comptime] owner: StageOwner,
    ) -> OperandSequence {
        let count = comptime!(self.staged.len());
        let mut moved = Sequence::<Tile>::new();
        #[unroll]
        for i in 0..count {
            let op = self.operands.index(i);
            let next = if comptime!(self.staged[i]) {
                moved_by_lowering(op, &level, &request, owner)
            } else {
                op.clone()
            };
            moved.push(next);
        }
        OperandSequence {
            operands: moved,
            staged: comptime!(self.staged.clone()),
        }
    }

    fn ring_fill(&self, src: &OperandSequence) -> comptime_type!(RingFill) {
        intrinsic!(|scope| {
            let mut fill = RingFill::Copied;
            for (i, &staged) in self.staged.iter().enumerate() {
                if staged {
                    let s = self.operands.__expand_index_method(scope, i.into());
                    let o = src.operands.__expand_index_method(scope, i.into());
                    let entry_fill = ring_fill_of::expand(scope, s, o);
                    fill = fill.beside(entry_fill);
                }
            }
            fill
        })
    }

    fn stage_bytes(&self) -> comptime_type!(usize) {
        intrinsic!(|scope| {
            let mut total = 0usize;
            for (i, &staged) in self.staged.iter().enumerate() {
                if staged {
                    let s = self.operands.__expand_index_method(scope, i.into());
                    total += stage_bytes_of::expand(scope, s);
                }
            }
            total
        })
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "cube #[unroll] loop indexes both Sequence and comptime Vec"
    )]
    fn placed_at(
        &self,
        src: &OperandSequence,
        region: &Region,
        #[comptime] refills: Vec<Refill>,
    ) -> OperandSequence {
        let count = comptime!(self.staged.len());
        let mut placed = Sequence::<Tile>::new();
        #[unroll]
        for i in 0..count {
            placed.push(entry_at(
                self.operands.index(i),
                src.operands.index(i),
                region,
                comptime!(refills[i]),
            ));
        }
        OperandSequence {
            operands: placed,
            staged: comptime!(self.staged.clone()),
        }
    }

    fn inside_runs(&self) -> OperandSequence {
        let count = comptime!(self.staged.len());
        let mut inside = Sequence::<Tile>::new();
        #[unroll]
        for i in 0..count {
            inside.push(self.operands.index(i).inside_run());
        }
        OperandSequence {
            operands: inside,
            staged: comptime!(self.staged.clone()),
        }
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "cube #[unroll] loop indexes both Sequence and comptime Vec"
    )]
    fn bring(
        &mut self,
        src: &OperandSequence,
        meeting: &Meeting,
        region: &Region,
        #[comptime] refills: Vec<Refill>,
        #[comptime] only: Refill,
    ) {
        let count = comptime!(self.staged.len());
        #[unroll]
        for i in 0..count {
            bring_if_refilled(
                self.operands.index_mut(i),
                src.operands.index(i),
                meeting,
                region,
                comptime!(refills[i] == only),
            );
        }
    }
}
