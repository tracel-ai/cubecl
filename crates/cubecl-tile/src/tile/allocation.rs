//! The stores a [`Tile`] opens: stages, scratch and shared memory.

use cubecl::prelude::*;

use crate::stage::pipeline::payload::base::{StageSpec, stage_one};
use crate::*;

#[cube]
pub fn stage(this: &Tile, #[comptime] level: Level, #[comptime] storage: StageStorage) -> Tile {
    let define!(Staged) = this.staged_element(comptime!(None));
    Memory::stage::<Staged>(
        &this.shaped_for(level.clone()),
        &level,
        storage,
        comptime!(None),
        comptime!(StageOwner::CUBE),
        comptime!(None),
        comptime!(None),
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
            storage,
            width: None,
            contracted: None,
            decoded,
            owner,
        }),
    )
}

#[cube]
pub fn smem_box(this: &Tile) -> Tile {
    let define!(Served) = this.element();
    let units = this.units();
    Memory::smem_owned::<Served>(
        &this.placement().space,
        1usize,
        comptime!(StageStorage::STRIDED),
        units,
        comptime!(Delivery::TMA_STAGE_ALIGNMENT),
        comptime!(StageOwner::CUBE),
    )
    .nested_like(this)
}
