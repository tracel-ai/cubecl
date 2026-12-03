//! The matmul reading of a [`Tile`](crate::Tile): `c.mma(a, b)` treats the trailing two dimensions
//! as the `row × col` matrix, leading dimensions as a batch, and contracts `K`.

pub(crate) mod base;
pub(crate) mod descent;
pub(crate) mod instruction;
pub(crate) mod leaf;
pub(crate) mod mma_io;
pub(crate) mod software_matmul;
pub(crate) mod step;

pub(crate) use descent::Descent;
pub(crate) use instruction::MmaShape;
pub(crate) use leaf::*;

pub use leaf::Side;
pub use leaf::memory::gather::base::LhsVectorDimension;
pub use mma_io::{KeyOrder, LoadMethod, MmaIo};
