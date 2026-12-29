//! How the codes of a quantized MMA are summed.

use super::instruction::{F32, I32};
use crate::ElemType;

/// What the codes' product sums in before it is scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeSum {
    /// Integer codes, summed in `i32`.
    Integer,
    /// 8-bit float codes, summed in `f32`.
    Float,
}

impl CodeSum {
    /// What a product of `codes` sums in.
    pub fn of(codes: ElemType) -> Self {
        match codes {
            ElemType::Int(_) => CodeSum::Integer,
            _ => CodeSum::Float,
        }
    }

    /// The element the sum is held in.
    pub fn elem(self) -> ElemType {
        match self {
            CodeSum::Integer => I32,
            CodeSum::Float => F32,
        }
    }
}
