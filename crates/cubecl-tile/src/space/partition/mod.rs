//! How a level of the space splits ([`Level`]), and the space with all of its levels
//! ([`Partitioning`]).

pub(crate) mod base;
pub(crate) mod compute_scope;
pub(crate) mod count;
pub(crate) mod coverage;
pub(crate) mod cube_axis;
pub(crate) mod cube_order;
pub(crate) mod cutter;
pub(crate) mod level;
pub(crate) mod levels;
pub(crate) mod plane_order;
pub(crate) mod spread;
pub(crate) mod stated;
mod stated_levels;
pub(crate) mod table;

pub(crate) use base::*;
pub(crate) use compute_scope::*;
pub(crate) use count::*;
pub(crate) use coverage::*;
pub(crate) use cube_axis::*;
pub(crate) use cube_order::*;
pub(crate) use cutter::*;
pub(crate) use level::*;
pub(crate) use plane_order::*;
pub(crate) use spread::*;
pub(crate) use stated::*;
pub(crate) use stated_levels::*;
