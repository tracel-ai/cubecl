//! Packed values in words: the unpacking view ([`view`]) and the decoding into registers
//! ([`decoder`]).

pub(crate) mod decoder;
pub(crate) mod view;

#[cfg(test)]
mod round_trip;
