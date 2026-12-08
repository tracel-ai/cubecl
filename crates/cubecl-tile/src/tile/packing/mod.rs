//! Packed values in words: the statement ([`base`]), the unpacking view ([`view`]) and the
//! decoding into registers ([`decoder`]).

pub(crate) mod base;
pub(crate) mod decoder;
pub(crate) mod view;

#[cfg(test)]
mod round_trip;

pub(crate) use base::*;
pub(crate) use decoder::*;
pub(crate) use view::*;
