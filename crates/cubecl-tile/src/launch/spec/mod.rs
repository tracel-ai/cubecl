//! The comptime half of an operand ([`TileSpec`]) and the policies it carries: how its reads are
//! bounds-checked ([`BoundaryPolicy`]), and which engine the Lowering moves it with, out of where
//! it lies into where it is read ([`CopyEngine`]).

pub(crate) mod base;
pub(crate) mod boundary_policy;
pub(crate) mod copy_engine;
pub(crate) mod edges;

pub use base::TileSpec;
pub use boundary_policy::BoundaryPolicy;
pub use copy_engine::{
    CopyEngine, MemoryKind, MoveDestination, MoveFill, MoveSource, TensorMapFacts,
};
pub(crate) use copy_engine::{Engine, Issuer, Landing, Route};
