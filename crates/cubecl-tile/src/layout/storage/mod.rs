//! How an operand's values lie in memory: its extents and strides ([`Geometry`]) and the line
//! widths they admit ([`ElemAlignment`]), the nested tiles they are laid down in
//! ([`StoragePartitioning`]) and how far apart their coarsest pieces start ([`Stagger`]), and
//! what one vector load brings ([`VectorTile`]).

pub(crate) mod elem_alignment;
pub(crate) mod geometry;
pub(crate) mod partitioning;
pub(crate) mod runtime_geometry;
pub(crate) mod stagger;
pub(crate) mod storage_levels;
pub(crate) mod vector_tile;

pub(crate) use geometry::{names_of_pieces, pieces_named};

pub use elem_alignment::ElemAlignment;
pub use geometry::{Geometry, LineMisfit};
pub use partitioning::{StoragePartitioning, TileMisfit};
pub use runtime_geometry::RuntimeGeometry;
pub use stagger::Stagger;
pub use storage_levels::StorageLevels;
pub use vector_tile::{Run, VectorTile};
