//! Where an operand's dimensions live: [`Projection`](crate::Projection) maps dimensions onto buffer axes
//! (`projection`), `storage` says how the values lie in memory, `paging` reads a pool of pages as
//! sequences, a `compaction` boxes a gathered sub-tile, and a `row_arrangement` places a stage's
//! lines.

pub(crate) mod compaction;
pub(crate) mod paging;
pub(crate) mod projection;
pub(crate) mod reads;
pub(crate) mod row_arrangement;
pub(crate) mod storage;

pub use crate::operand::decline::{LineMisfit, TileMisfit};
pub use compaction::Compaction;
pub use paging::PageEntry;
pub use projection::{AxesBuilder, Divisor, Offset, PhysicalAxisMap, Scale};
pub use storage::{
    ElemAlignment, Run, RuntimeGeometry, Stagger, StorageLevels, StoragePartitioning, VectorTile,
};
