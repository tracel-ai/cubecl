//! Packed values in words: the statement ([`base`]), how a device decodes a code ([`decode`],
//! [`code`]), the exact products of a code with a scale ([`range`]), the one place every decode
//! is decided and run ([`decoder`]), and the unpacking view ([`view`]).

pub(crate) mod base;
pub(crate) mod code;
pub(crate) mod decode;
pub(crate) mod decoder;
pub(crate) mod range;
pub(crate) mod view;

#[cfg(test)]
mod round_trip;

pub(crate) use base::*;
pub(crate) use code::*;
pub(crate) use decode::*;
pub(crate) use decoder::*;
pub(crate) use view::*;
