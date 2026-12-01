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

pub(crate) use base::*;
pub(crate) use dimension::*;
pub(crate) use extent::*;
pub(crate) use matrix::*;
pub(crate) use partition::*;
pub(crate) use path::Path;
pub(crate) use region::*;
pub(crate) use share::*;
pub(crate) use step::*;
pub(crate) use walk::*;

pub use coords::{Coords, CoordsExpand};
pub use extent::Shape;
pub use partition::compute_scope::ComputeScope;
pub(crate) use partition::count::Count;
pub use partition::coverage::Coverage;
pub use partition::cube_order::CubeOrder;
pub use partition::plane_order::{PlaneOrder, UnitCube};
pub(crate) use partition::spread::Spread;
pub use partition::table::LevelTable;
pub use share::UnitShare;
pub use walk::portion::Portion;
