//! The manual-mma encoding of a plane tile: the fragment and its transports ([`base`]),
//! accumulator drain and rereading ([`drain`]), row-wise slice operations ([`slices`]), the
//! block-scaled instruction's loads and execution ([`block_scaled`]), a fragment deeper than its
//! instruction loaded in lane runs ([`lane_runs`]) or a step at a time ([`steps`]), and the
//! registers' widths ([`widths`]).

pub(crate) mod base;
pub(crate) mod block_scaled;
mod drain;
pub(crate) mod lane_runs;
mod slices;
pub(crate) mod steps;
pub(crate) mod widths;

pub(crate) use base::*;
pub(crate) use drain::accumulators_as_a;
