//! Pure operand descriptors, move engines and launch refusal reasons shared across layout, spec,
//! staging, lowering and launch.

pub(crate) mod boundary;
pub(crate) mod copy_engine;
pub(crate) mod decline;
pub(crate) mod packing;
pub(crate) mod storage;
