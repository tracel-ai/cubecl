//! The [`Arg`] builder, which binds a launched tensor to an operand: its labels and where its
//! bounds-check lands.

pub(crate) mod base;
mod bound;
pub(crate) mod boundaries;
pub(crate) mod derivation;
pub(crate) mod labels;

pub use base::{Arg, Labelled, Unbound, Unlabelled};
pub use bound::Bound;

#[cfg(test)]
mod declines;
#[cfg(test)]
mod derivations;
