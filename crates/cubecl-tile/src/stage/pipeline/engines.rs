//! The copy engine the Lowering moves each staged operand with, chosen as the stage is built
//! ([`moved_by_lowering`]).

use cubecl::ir::Scope;

use cubecl::prelude::*;

use super::payload::base::StageRequest;
use crate::launch::{StageFill, StagedSource};
use crate::*;

/// `operand` moved into its stage of `level`, asked as `request`, by the engine
/// [`CopyEngine::for_stage`] chooses for it on the device the kernel expands for. A source the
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
    let source = staged_source(scope, operand, memory, level, request);
    let engine = CopyEngine::for_stage(&device, &source);
    let mut moved = operand.clone();
    if let TileKindExpand::Memory(memory) = moved.kind_mut() {
        memory.access_mut().delivery = engine;
    }
    moved
}

/// What the Lowering reads of `operand`, the window `memory`, to choose the engine that fills
/// its stage of `level` as `request` asks.
fn staged_source(
    scope: &Scope,
    operand: &TileExpand,
    memory: &MemoryExpand,
    level: &Level,
    request: &StageRequest,
) -> StagedSource {
    let element = operand.__expand_stage_element_for_method(scope, request.decoded);
    let plain = operand.__expand_packing_method(scope) == Packing::Plain
        && !operand.__expand_quantized_method(scope);
    let served = element == StageElement::Served;
    let decodes = !plain || operand.__expand_decodes_method(scope);
    let fill = match (served && plain, decodes) {
        (true, _) => StageFill::AsStored,
        (false, true) => StageFill::Decoded {
            value_bits: operand
                .__expand_staged_element_method(scope, request.decoded)
                .size_bits(),
        },
        (false, false) => StageFill::Converted,
    };
    let width = operand.__expand_vector_size_method(scope);
    let boundaries = &memory.window().boundaries;
    let edge = boundaries
        .iter()
        .flatten()
        .find(|boundary| matches!(boundary, Boundary::Identity(_)))
        .or_else(|| boundaries.iter().flatten().next())
        .copied();
    let source = StageSource {
        served,
        plain,
        own_width: request.width.is_none(),
        memory: true,
        direct: memory.projection().is_direct(),
    };
    StagedSource {
        fill,
        line_bits: width * operand.element().size_bits(),
        edge,
        stage: level.child(&operand.placement().space),
        moves_whole_lines: source.copied_as_it_lies()
            && matches!(memory.index(), ComptimeOptionExpand::None),
        tensor_map: None,
    }
}
