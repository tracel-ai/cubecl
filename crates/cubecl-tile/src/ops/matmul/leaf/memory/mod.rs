//! The register nest for an accumulator in memory, seeded from and committed to the sink per
//! visit.

pub(crate) mod base;
pub(crate) mod direct;
pub(crate) mod gather;
pub(crate) mod shape;

pub(crate) use base::{can_read_raw_packed_rhs, contract, contracted_per_step, rhs_step_width};
