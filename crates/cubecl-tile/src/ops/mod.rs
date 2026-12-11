//! The verbs a client runs over tiles: [`matmul`] (`mma`), `product`, `reduce` and [`softmax`].

pub(crate) mod contraction;
mod line_position;
pub mod matmul;
pub(crate) mod product;
pub(crate) mod reduce;
pub mod softmax;

// product adds `Tile` impls only; nothing to re-export.
