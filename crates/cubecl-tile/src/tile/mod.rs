//! One operand's data in the kernel: the [`Tile`], its kinds, packing and accumulators.

pub(crate) mod accumulator;
pub(crate) mod base;
pub(crate) mod cell_mapper;
pub(crate) mod cell_scales;
pub(crate) mod destination;
pub(crate) mod factor;
pub(crate) mod held;
pub(crate) mod index;
pub(crate) mod kind;
pub(crate) mod packing;
pub(crate) mod placement;
pub(crate) mod slices;

pub(crate) mod allocation;
pub(crate) mod cells;
pub(crate) mod copy;
pub(crate) mod init;
pub(crate) mod navigation;
pub(crate) mod queries;
pub(crate) mod scales;
