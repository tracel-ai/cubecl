//! The stores a [`Tile`] opens: stages, scratch and shared memory.

use cubecl::prelude::*;

use crate::stage::pipeline::payload::base::{StageRequest, StageSpec, stage_one};
use crate::*;

#[cube]
pub fn stage(this: &Tile, #[comptime] level: Level, #[comptime] storage: StageStorage) -> Tile {
    let define!(Staged) = this.staged_element(comptime!(None));
    Memory::stage::<Staged>(
        &this.shaped_for(level.clone()),
        &level,
        comptime!(StageRequest {
            storage,
            width_cells: None,
            contracted: None,
            decoded: None,
        }),
        comptime!(StageOwner::CUBE),
    )
}

#[cube]
pub fn stage_for(
    this: &Tile,
    walk: &Walk,
    #[comptime] storage: StageStorage,
    #[comptime] decoded: Option<ElemType>,
) -> Tile {
    let owner = walk.stage_owner();
    stage_one(
        this,
        comptime!(StageSpec {
            level: walk.level().clone(),
            depth: walk.depth(),
            request: StageRequest {
                storage,
                width_cells: None,
                contracted: None,
                decoded,
            },
            owner,
        }),
    )
}

#[cube]
pub fn smem_box(this: &Tile) -> Tile {
    let define!(Served) = this.element();
    let units = this.units();
    let stage = comptime!(SmemStage {
        space: this.placement().space.clone(),
        vector_cells: 1,
        storage: StageStorage::STRIDED,
        unit_count: (units > 0).then_some(units),
        alignment_bytes: Some(Delivery::TMA_STAGE_ALIGNMENT),
        owner: StageOwner::CUBE,
    });
    Memory::smem_owned::<Served>(&stage).nested_like(this)
}
