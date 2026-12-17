//! The logical coordinate space a tile lives in, and how a level of it splits (`partition`).

pub(crate) mod base;
pub(crate) mod base_region;
pub(crate) mod coords;
pub(crate) mod dimension;
pub(crate) mod extent;
pub(crate) mod leaves;
pub(crate) mod matrix;
pub(crate) mod partition;
pub(crate) mod path;
pub(crate) mod planes;
pub(crate) mod region;
pub(crate) mod share;
pub(crate) mod step;
pub(crate) mod vector_region;
pub(crate) mod walk;
pub(crate) mod walk_bounds;

pub(crate) use base::*;
pub(crate) use partition::*;

pub use crate::algebra::unit_share::UnitShare;
pub use coords::{Coords, CoordsExpand};

pub use partition::compute_scope::ComputeScope;
pub use partition::coverage::Coverage;
pub use partition::cube_order::CubeOrder;
pub use partition::plane_order::{PlaneOrder, UnitCube};
pub use partition::table::LevelTable;
pub use walk::portion::Portion;
pub use walk_bounds::{WalkBounded, WalkBoundedExpand};
