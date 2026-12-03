//! Packed values in words: the statement ([`base`]) and the unpacking view ([`view`]).

pub(crate) mod base;
pub(crate) mod decode;
pub(crate) mod view;

#[cfg(test)]
mod round_trip;

pub(crate) use base::*;
pub(crate) use decode::*;
pub(crate) use view::*;
