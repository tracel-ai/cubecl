//! The stores a [`Tile`] opens: stages, scratch and shared memory.

use cubecl::prelude::*;

use crate::operand::copy_engine::CopyEngine;
use crate::space::partition::level::Level;
use crate::space::walk::base::Walk;
use crate::stage::base::StageStorage;
use crate::stage::pipeline::payload::base::{StageRequest, StageSpec, stage_one};
use crate::tile::base::Tile;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::stage::{SmemStage, StageOwner};

#[cube]
pub fn stage(this: &Tile, #[comptime] level: Level, #[comptime] storage: StageStorage) -> Tile {
    let define!(Staged) = this.staged_element(comptime!(None));
    Memory::stage::<Staged>(
        &this.shaped_for(level.clone()),
        &level,
        comptime!(StageRequest {
            storage,
            width: None,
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
    let walk_scope = walk.walk_scope();
    let owner = comptime!(StageOwner::of_walk(walk_scope));
    stage_one(
        this,
        comptime!(StageSpec {
            level: walk.level().clone(),
            depth: walk.depth(),
            request: StageRequest {
                storage,
                width: None,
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
        vector_size: 1,
        storage: StageStorage::STRIDED,
        units: (units > 0).then_some(units),
        alignment: Some(CopyEngine::TMA_STAGE_ALIGNMENT),
        owner: StageOwner::CUBE,
    });
    Memory::smem_owned::<Served>(&stage).nested_like(this)
}

#[cube]
pub fn local_box(this: &Tile) -> Tile {
    let define!(Served) = this.element();
    Memory::local_owned::<Served>(&comptime!(this.placement().space.clone())).nested_like(this)
}
