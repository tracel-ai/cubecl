//! The copy engine the Lowering moves each staged operand with, chosen as the stage is built
//! ([`moved_by_lowering`]): the move out of the operand's memory into the stage's, shared memory
//! or the units' registers.

use cubecl::ir::Scope;

use cubecl::prelude::*;

use super::payload::base::StageRequest;
use crate::operand::boundary::Boundary;
use crate::operand::copy_engine::{CopyEngine, MemoryKind, MoveDestination, MoveFill, MoveSource};
use crate::space::partition::level::Level;
use crate::stage::base::StageStorage;
use crate::stage::staged::StageElement;
use crate::tile::base::TileExpand;
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::memory::base::{AddressSpace, MemoryExpand};
use crate::tile::kind::memory::stage::StageOwner;

/// `operand` moved into its stage of `level`, asked as `request` and owned by `owner`, by the
/// engine [`CopyEngine::for_move`] chooses for it on the device the kernel expands for. A stage
/// one plane owns stays on [`CopyEngine::Units`], since a plane's stage never meets on cube-wide
/// barriers. A source the units do not fill (a tensor map's box), one that is not a memory window,
/// and a kernel expanded with no device keep the engine they carry.
pub fn moved_by_lowering(
    scope: &Scope,
    operand: &TileExpand,
    level: &Level,
    request: &StageRequest,
    owner: StageOwner,
) -> TileExpand {
    if matches!(owner, StageOwner::Plane { .. }) {
        return operand.clone();
    }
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
    let plain = operand.__expand_packing_method(scope).as_stored()
        && !operand.__expand_quantized_method(scope);
    let decodes = !plain || operand.__expand_decodes_method(scope);
    let staged = operand.__expand_staged_element_method(scope, request.decoded);
    let fill = match element {
        StageElement::Served | StageElement::Stored => MoveFill::AsStored,
        StageElement::Decoded if decodes => MoveFill::Decoded {
            value_bits: staged.size_bits(),
        },
        StageElement::Decoded => MoveFill::Converted,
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cubecl::ir::{DeviceProperties, OpaqueType};
    use cubecl::quant::scheme::QuantValue;

    use super::*;
    use crate::operand::packing::{Field, Packing};
    use crate::space::base::Space;
    use crate::space::dimension::Dimension;
    use crate::space::partition::levels::Levels;
    use crate::test_scope::test_scope;
    use crate::tile::kind::memory::base::Memory;
    use crate::tile::kind::memory::stage::SmemStage;

    /// [`bare_device`](crate::test_scope::bare_device) with `cp.async` and the barrier its copies
    /// land on.
    fn async_copy_device() -> DeviceProperties {
        let mut device = crate::test_scope::bare_device();
        device.features.copy_async = true;
        device.features.types.opaque.insert(OpaqueType::Barrier);
        device
    }

    fn global_memory_tile(
        scope: &Scope,
        space: &Space,
        vector_size: usize,
        packing: Packing,
    ) -> TileExpand {
        let stage = SmemStage {
            space: space.clone(),
            vector_size,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: None,
            owner: StageOwner::CUBE,
        };
        let mut tile = match packing {
            Packing::Plain | Packing::Words { .. } => {
                Memory::__expand_smem_owned::<f32>(scope, &stage)
            }
            packing => Memory::__expand_smem_packed::<u32>(scope, &stage, packing),
        };
        if let TileKindExpand::Memory(memory) = tile.kind_mut() {
            memory.set_address(AddressSpace::Global);
        }
        tile
    }

    #[test]
    fn plane_owned_stage_keeps_units_delivery_on_async_copy_device() {
        const M: Dimension = Dimension(0);
        const K: Dimension = Dimension(1);
        let scope = test_scope();
        scope.device_properties(Arc::new(async_copy_device()));
        let space = Space::new(&[(M, 16), (K, 16)]);
        let level = Levels::leaf(&[(M, 16), (K, 16)]).walk_every(&[K]).level();
        let request = StageRequest {
            storage: StageStorage::STRIDED,
            width: None,
            contracted: None,
            rhs_contracted: None,
            decoded: None,
        };
        let operand = global_memory_tile(&scope, &space, 4, Packing::Plain);

        let cube_moved = moved_by_lowering(&scope, &operand, &level, &request, StageOwner::CUBE);
        let TileKindExpand::Memory(cube_mem) = cube_moved.kind() else {
            panic!("moved operand should stay a memory tile");
        };
        assert_eq!(cube_mem.access().delivery, CopyEngine::AsyncCopy);

        let plane_moved = moved_by_lowering(
            &scope,
            &operand,
            &level,
            &request,
            StageOwner::Plane { planes: 4 },
        );
        let TileKindExpand::Memory(plane_mem) = plane_moved.kind() else {
            panic!("moved operand should stay a memory tile");
        };
        assert_eq!(plane_mem.access().delivery, CopyEngine::Units);
    }

    #[test]
    fn stored_packed_stage_classifies_as_stored_for_async_copy() {
        const M: Dimension = Dimension(0);
        const K: Dimension = Dimension(1);
        let scope = test_scope();
        scope.device_properties(Arc::new(async_copy_device()));
        let space = Space::new(&[(M, 16), (K, 32)]);
        let level = Levels::leaf(&[(M, 16), (K, 32)]).walk_every(&[K]).level();
        let request = StageRequest {
            storage: StageStorage::STRIDED,
            width: None,
            contracted: None,
            rhs_contracted: None,
            decoded: None,
        };
        let packing = Packing::Packed {
            field: Field::Quant(QuantValue::E2M1),
        };
        let operand = global_memory_tile(&scope, &space, 32, packing);
        let TileKindExpand::Memory(memory) = operand.kind() else {
            panic!("operand should be a memory tile");
        };
        let (source, _) = staged_move(&scope, &operand, memory, &level, &request);
        assert_eq!(source.fill, MoveFill::AsStored);
    }
}
