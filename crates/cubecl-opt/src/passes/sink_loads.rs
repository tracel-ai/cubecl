//! Moves each load of a matrix fragment that several ops read right before the first of them.
//!
//! A kernel that loads a grid of fragments ahead of the products over them holds every fragment in
//! registers at once. A compiler that keeps those loads where they are written gains from having
//! each of them next to its first product instead. A fragment that a single product reads is held
//! across none, so its load stays with the others.

use alloc::vec::Vec;
use core::iter::successors;

use cubecl_ir::{
    dialect::{
        OperationPtrExt,
        matrix::LoadOp,
        synchronization::{ScheduleBarrierOp, SyncScope},
    },
    interfaces::{
        Synchronizes,
        side_effects::{MemoryEffect, MemoryEffectsOp, ModRefResult},
    },
    prelude::*,
    rewrite::WALKCONFIG_ANY,
};
use pliron::{
    graph::walkers::{IRNode, uninterruptible::immutable::walk_op},
    irbuild::IRStatus,
    linked_list::LinkedList,
    opts::mem2reg::PromotableAllocationInterface,
    pass::Pass,
};

use crate::analyses::alias_analysis::{self, AliasAnalysisStack};

/// Moves each matrix [`LoadOp`] whose matrix several ops of its block read down that block, right
/// before the first of them.
///
/// # Guarantees
///
/// - A load moves past no op that may write the memory it reads or touch its matrix, past no
///   barrier or fence, past no call and past no op that holds a region.
/// - A load that meets one of those before a reader stays where it was.
/// - Loads with one first reader keep their order.
pub struct SinkMatrixLoadsPass;

#[pass_name]
impl Pass for SinkMatrixLoadsPass {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let aliases = alias_analysis::default_stack();
        let mut result = PassResult::default();
        for load in matrix_loads(ctx, op) {
            if let Some(reader) = reader_to_join(ctx, &aliases, load) {
                load.unlink(ctx);
                load.insert_before(ctx, reader);
                result.ir_changed |= IRStatus::Changed;
            }
        }
        Ok(result)
    }
}

fn matrix_loads(ctx: &Context, root: Ptr<Operation>) -> Vec<Ptr<Operation>> {
    let mut loads = Vec::new();
    walk_op(
        ctx,
        &mut loads,
        &WALKCONFIG_ANY,
        root,
        |ctx, loads: &mut Vec<Ptr<Operation>>, node| {
            if let IRNode::Operation(op) = node
                && op.is_op::<LoadOp>(ctx)
            {
                loads.push(op);
            }
        },
    );
    loads
}

/// The op to move `load` right before: the first one below it that it cannot pass, where that op
/// reads its matrix and is neither already the next one nor the only one to read it.
fn reader_to_join(
    ctx: &Context,
    aliases: &AliasAnalysisStack,
    load: Ptr<Operation>,
) -> Option<Ptr<Operation>> {
    let (reads, writes): (Vec<_>, Vec<_>) = memory_effects(ctx, load)
        .into_iter()
        .partition(|effect| matches!(effect, MemoryEffect::Read(_)));
    let below = |op| successors(next_op(ctx, op), |&op| next_op(ctx, op));
    let reads_matrix = |op| reads_any(ctx, aliases, &writes, op);

    let reader = below(load).find(|&op| !can_pass(ctx, aliases, (&reads, &writes), op))?;
    let elsewhere = Some(reader) != next_op(ctx, load);
    let moves = elsewhere && reads_matrix(reader) && below(reader).any(reads_matrix);
    moves.then_some(reader)
}

fn next_op(ctx: &Context, op: Ptr<Operation>) -> Option<Ptr<Operation>> {
    op.deref(ctx).get_next()
}

/// What `op` does to memory an op above it can touch: nothing, for the declaration of a variable,
/// and everything, for an op that does not say.
fn memory_effects(ctx: &Context, op: Ptr<Operation>) -> Vec<MemoryEffect> {
    if op.impls::<dyn PromotableAllocationInterface>(ctx) {
        return Vec::new();
    }
    match op.cast::<dyn MemoryEffectsOp>(ctx) {
        Some(op) => op.memory_effects(ctx),
        None => alloc::vec![MemoryEffect::Opaque],
    }
}

/// Whether a load that `reads` and `writes` gives the same matrix below `op` as above it.
fn can_pass(
    ctx: &Context,
    aliases: &AliasAnalysisStack,
    (reads, writes): (&[MemoryEffect], &[MemoryEffect]),
    op: Ptr<Operation>,
) -> bool {
    let effects = memory_effects(ctx, op);
    !holds_loads(ctx, op, &effects)
        && !aliases.mod_ref(ctx, reads, &effects).contains_mod()
        && aliases.mod_ref(ctx, writes, &effects) == ModRefResult::NoModRef
}

/// Whether no load moves past `op` whatever memory each of them touches.
fn holds_loads(ctx: &Context, op: Ptr<Operation>, effects: &[MemoryEffect]) -> bool {
    op.deref(ctx).num_regions() > 0
        || op.is_op::<ScheduleBarrierOp>(ctx)
        || op
            .cast::<dyn Synchronizes>(ctx)
            .is_some_and(|op| op.maximum_scope(ctx) > SyncScope::Plane)
        || effects.iter().any(|effect| {
            matches!(
                effect,
                MemoryEffect::Opaque
                    | MemoryEffect::MakeAvailable(_)
                    | MemoryEffect::MakeVisible(_)
            )
        })
}

fn reads_any(
    ctx: &Context,
    aliases: &AliasAnalysisStack,
    writes: &[MemoryEffect],
    op: Ptr<Operation>,
) -> bool {
    let reads: Vec<_> = memory_effects(ctx, op)
        .into_iter()
        .filter(|effect| matches!(effect, MemoryEffect::Read(_)))
        .collect();
    aliases.mod_ref(ctx, writes, &reads) != ModRefResult::NoModRef
}
