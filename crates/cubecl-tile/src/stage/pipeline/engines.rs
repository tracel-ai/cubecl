//! The copy engine the Lowering moves each staged operand with, chosen as the stage is built
//! ([`moved_by_lowering`]): the move out of the operand's memory into the stage's, shared memory
//! or the units' registers.

use cubecl::ir::Scope;

use cubecl::prelude::*;

use super::payload::base::StageRequest;
use crate::launch::{MemoryKind, MoveDestination, MoveFill, MoveSource};
use crate::*;

/// `operand` moved into its stage of `level`, asked as `request`, by the engine
/// [`CopyEngine::for_move`] chooses for it on the device the kernel expands for. A source the
/// units do not fill (a tensor map's box), one that is not a memory window, and a kernel expanded
/// with no device keep the engine they carry.
pub(crate) fn moved_by_lowering(
    scope: &Scope,
    operand: &TileExpand,
    level: &Level,
    request: &StageRequest,
) -> TileExpand {
    let TileKindExpand::Memory(memory) = operand.kind() else {
        return operand.clone();
    };
    let Some(device) = scope.state().device_properties.clone() else {
        return operand.clone();
    };
    if memory.access().delivery != CopyEngine::Units {
        return operand.clone();
    }
    let (source, destination) = staged_move(scope, operand, memory, level, request);
    let engine = CopyEngine::for_move(&device, &source, &destination);
    let mut moved = operand.clone();
    if let TileKindExpand::Memory(memory) = moved.kind_mut() {
        memory.access_mut().delivery = engine;
    }
    moved
}

/// What the Lowering reads of `operand`, the window `memory`, and of its stage of `level` as
/// `request` asks, to choose the engine that fills that stage.
fn staged_move(
    scope: &Scope,
    operand: &TileExpand,
    memory: &MemoryExpand,
    level: &Level,
    request: &StageRequest,
) -> (MoveSource, MoveDestination) {
    let element = operand.__expand_stage_element_for_method(scope, request.decoded);
    let plain = operand.__expand_packing_method(scope) == Packing::Plain
        && !operand.__expand_quantized_method(scope);
    let served = element == StageElement::Served;
    let decodes = !plain || operand.__expand_decodes_method(scope);
    let staged = operand.__expand_staged_element_method(scope, request.decoded);
    let fill = match (served && plain, decodes) {
        (true, _) => MoveFill::AsStored,
        (false, true) => MoveFill::Decoded {
            value_bits: staged.size_bits(),
        },
        (false, false) => MoveFill::Converted,
    };
    let width = operand.__expand_vector_size_method(scope);
    let line_bits = width * operand.element().size_bits();
    let boundaries = &memory.window().boundaries;
    let edge = boundaries
        .iter()
        .flatten()
        .find(|boundary| matches!(boundary, Boundary::Identity(_)))
        .or_else(|| boundaries.iter().flatten().next())
        .copied();
    let source = MoveSource {
        memory: match memory.address() {
            AddressSpace::Global => MemoryKind::Global,
            AddressSpace::Shared => MemoryKind::Shared,
        },
        fill,
        line_bits,
        edge,
        lies_in_order: memory.projection().is_direct()
            && matches!(memory.index(), ComptimeOptionExpand::None),
        tensor_map: None,
    };
    let destination = MoveDestination {
        memory: match request.storage {
            StageStorage::Lines { .. } => MemoryKind::Registers,
            StageStorage::Tiled { .. } | StageStorage::Strided { .. } => MemoryKind::Shared,
        },
        space: level.child(&operand.placement().space),
        line_bits: request
            .width
            .map_or(line_bits, |width| width * operand.element().size_bits()),
        element: staged,
    };
    (source, destination)
}
