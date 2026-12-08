//! Transports that move an operand's cells into the tile an instruction reads them from.

pub(crate) mod base;
pub(crate) mod padded;
pub(crate) mod prefetch;
pub(crate) mod quantize;
pub(crate) mod scaled;
pub(crate) mod scanned;
pub(crate) mod straight;
pub(crate) mod transposed;

pub(crate) use base::fill_from;
pub(crate) use padded::Padding;
pub(crate) use prefetch::{decoded_registers, fits_registers, straight_registers};
