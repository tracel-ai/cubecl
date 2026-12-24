//! What every AMDGPU matrix instruction form is described with, WMMA and MFMA alike: the element
//! types it names, the 16x16 output it writes and the depths of the tiles offered.

use crate::{ElemType, FloatKind, IntKind, UIntKind};

pub const F16: ElemType = ElemType::Float(FloatKind::F16);
pub const BF16: ElemType = ElemType::Float(FloatKind::BF16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);
pub const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
pub const E5M2: ElemType = ElemType::Float(FloatKind::E5M2);
pub const I8: ElemType = ElemType::Int(IntKind::I8);
pub const U8: ElemType = ElemType::UInt(UIntKind::U8);
pub const I32: ElemType = ElemType::Int(IntKind::I32);

/// The output every form the LLVM backend emits writes.
pub const INSTRUCTION_M: usize = 16;
pub const INSTRUCTION_N: usize = 16;
/// The depth of every WMMA form the LLVM backend emits, on RDNA3 and RDNA4 alike.
pub const INSTRUCTION_K: usize = 16;

/// How many instructions deep the tiles the LLVM backend offers are: one, or two in a row.
pub const TILE_DEPTHS: [usize; 2] = [1, 2];
