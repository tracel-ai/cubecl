//! The walker a ring of stages takes: its waiting stages in registers or in slots, each slot
//! filled streamed or through registers.

use cubecl::prelude::*;

use super::held::HeldWalker;
use super::register::RegisterSlotFiller;
use super::slots::SlotWalker;
use super::streamed::StreamedSlotFiller;
use crate::space::region::Region;
use crate::space::walk::base::Walk;
use crate::stage::pipeline::base::Stages;
use crate::stage::pipeline::payload::pair::OperandPair;
use crate::stage::pipeline::slot::Slot;
use crate::tile::base::Tile;

/// The walk of stages of one operand: every waiting stage in a slot of its own.
#[cube]
pub fn walk_one(
    stages: &mut Stages<Tile>,
    walk: Walk,
    compute: impl FnMut(&mut Slot<Tile>, &Region),
) {
    SlotWalker::walk::<Tile, StreamedSlotFiller>(stages, StreamedSlotFiller, walk, compute);
}

/// The walk of stages of two operands: the waiting stages held in registers where the ring
/// holds them there, else in slots ([`walk_in_slots`]).
#[cube]
pub fn walk_pair(
    stages: &mut Stages<OperandPair>,
    walk: Walk,
    compute: impl FnMut(&mut Slot<OperandPair>, &Region),
) {
    let ring = stages.ring();
    if comptime!(ring.held) {
        HeldWalker::walk(stages, walk, compute);
    } else {
        walk_in_slots(stages, walk, compute);
    }
}

/// [`walk_pair`] where every waiting stage waits in a slot of its own: one slot may fill through
/// registers ([`walk_one_slot`]); more each fill streamed.
#[cube]
fn walk_in_slots(
    stages: &mut Stages<OperandPair>,
    walk: Walk,
    compute: impl FnMut(&mut Slot<OperandPair>, &Region),
) {
    let ring = stages.ring();
    if comptime!(ring.in_flight == 1) {
        walk_one_slot(stages, walk, compute);
    } else {
        SlotWalker::walk::<OperandPair, StreamedSlotFiller>(
            stages,
            StreamedSlotFiller,
            walk,
            compute,
        );
    }
}

/// [`walk_in_slots`] over one slot: filled through registers where every unit can hold its share
/// of both operands' fill ([`Stages::fills_through_registers`]), else streamed. Only here is that
/// asked, the asking emitting the fill's shape.
#[cube]
fn walk_one_slot(
    stages: &mut Stages<OperandPair>,
    walk: Walk,
    compute: impl FnMut(&mut Slot<OperandPair>, &Region),
) {
    let through_registers = stages.fills_through_registers();
    if comptime!(through_registers) {
        SlotWalker::walk::<OperandPair, RegisterSlotFiller>(
            stages,
            RegisterSlotFiller,
            walk,
            compute,
        );
    } else {
        SlotWalker::walk::<OperandPair, StreamedSlotFiller>(
            stages,
            StreamedSlotFiller,
            walk,
            compute,
        );
    }
}
