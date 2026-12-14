//! The dimension-agnostic tile DSL engine: a [`Space`] cut into [`Level`]s forms a
//! [`Partitioning`], whose loops hand out [`Region`]s; the [`Launcher`] reads the grid off the same
//! levels.
//!
//! The space and how it is cut: [`Space`], [`Levels`] stating [`Level`]s from the leaf up,
//! [`Partitioning`] and its [`LevelTable`](space::LevelTable), the
//! [`PlaneOrder`](space::PlaneOrder) a launch's planes take, the [`BaseRegion`] and
//! [`VectorRegion`] it counts in, and the [`Region`]s, [`Leaves`], [`Planes`], [`Walk`]s,
//! [`Portion`](space::Portion)s and [`Coords`](space::Coords) its loops hand out.
//!
//! A launch: the [`Launcher`], an [`Arg`](launch::Arg) building each operand into a
//! [`Bound`] under its [`TileSpec`] and [`Vectorization`],
//! the [`TileTensorLaunch`] it binds, and the [`TileTensor`] a kernel reads it through. A kernel
//! hands its sums to a [`Destination`](launch::Destination) launched as a
//! [`DestinationLaunch`](launch::DestinationLaunch), reads its operands as a
//! [`TileOperand`](launch::TileOperand) such as [`Buffered`](launch::Buffered),
//! [`TmaStored`](launch::TmaStored) or [`StoredTileOperand`](launch::StoredTileOperand), and meets
//! other cubes through [`LastArrival`](launch::LastArrival) and [`Relay`](launch::Relay).
//!
//! How an operand is laid out: its [`Projection`] and [`PhysicalAxisMap`](layout::PhysicalAxisMap)s,
//! built by an [`AxesBuilder`](layout::AxesBuilder); its buffer's [`Geometry`] and
//! [`RuntimeGeometry`](layout::RuntimeGeometry), [`ElemAlignment`],
//! [`StoragePartitioning`](layout::StoragePartitioning) and
//! [`StorageLevels`](layout::StorageLevels), [`Stagger`](layout::Stagger) and
//! [`Compaction`](layout::Compaction); the [`VectorTile`](layout::VectorTile) a unit moves, the
//! [`MicroTile`] it reads, and the [`PageEntry`](layout::PageEntry) a pool of pages is read at.
//!
//! In the kernel: the [`Tile`], viewed as [`Masked`](kind::Masked), [`MaskedMut`](kind::MaskedMut)
//! or [`Decoded`](kind::Decoded), served from a [`GlobalOperand`](kind::GlobalOperand), computed by
//! a [`Procedural`](procedural::Procedural) recipe from its
//! [`RecipeCoords`](procedural::RecipeCoords) or read as [`MemoryValues`](procedural::MemoryValues),
//! cut into [`DimensionSlices`], summed into a [`PlanesOutput`](kind::PlanesOutput),
//! [`SmemAccumulation`](kind::SmemAccumulation) or
//! [`SmemSlotsAccumulation`](kind::SmemSlotsAccumulation), its lanes placed by a [`LaneMap`],
//! or held in registers and drained through a [`CellMapper`]; the
//! [`Stages`] and [`Slot`](stage::Slot)s a walk fills; an
//! [`OnlineSoftmax`](ops::softmax::OnlineSoftmax) and its
//! [`OnlineSoftmaxState`](ops::softmax::OnlineSoftmaxState); and
//! the [`TopK`] and [`TopValues`] lists a reduction keeps.
//!
//! # Examples
//!
//! A space of 64 by 32 cut into leaves of 16 by 16, one cube for each:
//!
//! ```
//! use cubecl_tile::{Dimension, Levels, Partitioning, Space};
//!
//! const M: Dimension = Dimension(0);
//! const N: Dimension = Dimension(1);
//!
//! let space = Space::new(&[(M, 64), (N, 32)]);
//! let levels = Levels::leaf(&[(M, 16), (N, 16)]).cubes(&[M, N]).build();
//! let partitioning = Partitioning::new(space, levels);
//! let cubecl_core::prelude::CubeCount::Static(x, y, z) = partitioning.cube_count() else {
//!     unreachable!("a static space launches a static grid")
//! };
//! assert_eq!((x, y, z), (4, 2, 1));
//! ```

// `#[cube]` expands to `cubecl::` paths, which the language crate serves.
extern crate cubecl_core as cubecl;

pub(crate) mod algebra;
mod comptime_only;
pub(crate) mod dialect;
pub mod launch;
pub mod layout;
mod nested;
pub(crate) mod operand;
pub mod ops;
pub mod space;
pub(crate) mod spec;
pub mod stage;
#[cfg(test)]
mod test_scope;
pub(crate) mod tile;

/// What a [`Tile`] can be in the kernel.
pub mod kind {
    pub use crate::operand::boundary::Boundary;
    pub use crate::operand::packing::Field;
    pub use crate::operand::storage::{Schedule, Storage, Write};
    pub use crate::tile::accumulator::planes_output::PlanesOutput;
    pub use crate::tile::accumulator::smem_accumulation::SmemAccumulation;
    pub use crate::tile::accumulator::smem_slots::SmemSlotsAccumulation;
    pub use crate::tile::kind::memory::global::GlobalOperand;
    pub use crate::tile::kind::memory::view::decoded::Decoded;
    pub use crate::tile::kind::memory::view::masked::Masked;
    pub use crate::tile::kind::memory::view::masked_mut::MaskedMut;
}

/// Tiles whose values are computed from their coordinates.
pub mod procedural {
    pub use crate::tile::kind::procedural::affine::AffineCoordinate;
    pub use crate::tile::kind::procedural::base::{Reads, Recipe, RecipeCoords, RecipeExpand};
    pub use crate::tile::kind::procedural::constant::Constant;
    pub use crate::tile::kind::procedural::kind::Procedural;
    pub use crate::tile::kind::procedural::memory_values::{MemoryValues, MemoryValuesExpand};
    pub use crate::tile::kind::procedural::normalization::{DivGuard, TapSupport};
    pub use crate::tile::kind::procedural::phase::Phase;
    pub use crate::tile::kind::procedural::separable::Factors;
    pub use crate::tile::kind::procedural::sum::Sum;
}

pub(crate) use comptime_only::comptime_only;

pub use algebra::carrier::Carrier;
pub use algebra::indexed::Indexed;
pub use algebra::monoid::Monoid;
pub use algebra::semiring::Semiring;
pub use algebra::top_k::{TOP_K_UNROLL_BUDGET, TopK};
pub use algebra::top_values::TopValues;
pub use launch::arg::tensor::{TileTensor, TileTensorLaunch};
pub use launch::base::{Grid, Launcher};
pub use launch::binding::{Bound, Unbound};
pub use layout::projection::Projection;
pub use layout::reads::{MicroTile, OperandReads};
pub use layout::row_arrangement::StageOrder;
pub use layout::storage::{ElemAlignment, Geometry};
pub use operand::decline::Decline;
pub use ops::matmul::instruction::{
    BlockScaledOperands, FragmentSource, Instruction, MmaOperands, ShapedInstruction,
};
pub use ops::matmul::software_matmul::SoftwareMatmul;
pub use ops::matmul::step::{ProductStep, StepCost};
pub use space::base::Space;
pub use space::base_region::BaseRegion;
pub use space::dimension::Dimension;
pub use space::leaves::Leaves;
pub use space::partition::base::Partitioning;
pub use space::partition::level::Level;
pub use space::partition::levels::Levels;
pub use space::planes::Planes;
pub use space::region::Region;
pub use space::region::RegionExpand;
pub use space::vector_region::VectorRegion;
pub use space::walk::base::Walk;
pub use spec::base::TileSpec;
pub use spec::indexing::Indexing;
pub use spec::vectorization::{VectorRequirement, Vectorization};
pub use stage::base::{FactorStage, StageSource, StageStorage};
pub use stage::pipeline::base::Stages;
pub use tile::accumulator::base::Scratch;
pub use tile::accumulator::cell_mapper::{CellMapper, CellMapperExpand};
pub use tile::base::{Tile, TileExpand};
pub use tile::kind::memory::access::{Widening, WideningRefusal};
pub use tile::kind::plane::mma::lane_runs::LaneMap;
pub use tile::slices::{DimensionSlices, DimensionSlicesExpand};
