//! AMDGPU matrix operations.

mod base;
mod quantized;

pub use base::{
    MatrixElemUnsupported, MatrixRelayoutUnsupported, MatrixShapeUnsupported,
    MatrixTileMoveUnsupported,
};
pub(crate) use base::{
    cast, fill, fragment_ty, ld_matrix, load, mma_manual, multiply_accumulate, registers,
    set_matrix_core, st_matrix, store,
};
pub use quantized::QuantizedShapeUnsupported;
pub(crate) use quantized::mma_quantized;
