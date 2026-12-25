//! CDNA's MFMA instructions, the matrix cores of MI200, MI300 and MI350.
//!
//! Every form this lowering emits writes a 16x16 tile over a 64-wide wavefront, laid out as
//! AMD's matrix instruction calculator gives it: lane `l` sits in row group `l / 16` at column
//! `l % 16`. Of A it holds row `l % 16` and of B column `l % 16`, each a run of
//! `instruction_k / 4` consecutive `k` starting at `(l / 16) * instruction_k / 4`. Of the
//! accumulator it holds column `l % 16`, rows `4 * (l / 16)` to `4 * (l / 16) + 3`.

use super::fragment::{BYTE_BITS, HALF_BITS, fp8_name, fragment_slice, instruction_steps};
use crate::{prelude::*, shared::plane::bitcast};
use cubecl_core::ir::{
    amd::{AmdMfma, MFMA_LANE_GROUP_COUNT},
    devices::llvm::{MfmaForm, instruction::BF16},
    types::MatrixShape,
};

/// Accumulator elements each lane holds: a 16x16 output over 64 lanes.
pub const ACCUMULATOR_REGISTERS: usize = 4;

/// The `cbsz`, `abid` and `blgp` modifiers, which broadcast and permute blocks of A and B. The
/// 16x16 single-block forms take none.
const NO_BROADCAST: i32 = 0;

/// How a fragment slice is handed to an MFMA intrinsic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OperandCarriage {
    /// In the vector it is held in.
    AsHeld,
    /// Its `bf16` lanes declared as `i16`.
    HalvesAsIntegers,
    /// Its 8-bit lanes packed into one integer.
    PackedBytes,
}

/// The intrinsic, which no type overloads.
fn mfma_intrinsic(form: MfmaForm, generation: AmdMfma) -> String {
    match (form, generation) {
        (MfmaForm::Half { ab: BF16 }, _) => "llvm.amdgcn.mfma.f32.16x16x16bf16.1k".into(),
        (MfmaForm::Half { .. }, _) => "llvm.amdgcn.mfma.f32.16x16x16f16".into(),
        (MfmaForm::Int8, AmdMfma::Cdna2) => "llvm.amdgcn.mfma.i32.16x16x16i8".into(),
        (MfmaForm::Int8, AmdMfma::Cdna3 | AmdMfma::Cdna4) => {
            "llvm.amdgcn.mfma.i32.16x16x32.i8".into()
        }
        (MfmaForm::Fp8 { a, b }, _) => format!(
            "llvm.amdgcn.mfma.f32.16x16x32.{}.{}",
            fp8_name(a),
            fp8_name(b)
        ),
    }
}

/// How the form takes its operands: the `bf16` form declares its lanes as `i16`, the 8-bit
/// forms pack a slice into one integer.
fn carriage(form: MfmaForm) -> OperandCarriage {
    match form {
        MfmaForm::Half { ab: BF16 } => OperandCarriage::HalvesAsIntegers,
        MfmaForm::Half { .. } => OperandCarriage::AsHeld,
        MfmaForm::Int8 | MfmaForm::Fp8 { .. } => OperandCarriage::PackedBytes,
    }
}

/// Emits the instructions for a tile, or `None` where no whole number of them makes its shape.
///
/// A deeper tile is cut into consecutive slices of each lane's fragment. A lane holds its
/// group's run of `k`, so a slice pairs `k` from all four groups the instruction would not, but
/// A and B are sliced alike and the products summed are the same.
pub fn emit_mfma(
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    (form, generation): (MfmaForm, AmdMfma),
    shape: MatrixShape,
    (a_val, b_val, c_val): (Value, Value, Value),
) -> Option<Value> {
    let instruction_k = form.instruction_k(generation);
    let steps = instruction_steps(shape, instruction_k)?;
    let slice_width = instruction_k / MFMA_LANE_GROUP_COUNT;
    let cd_ty = c_val.get_type(ctx);
    let carriage = carriage(form);

    let no_broadcast = insert_i32_const(ctx, rw, NO_BROADCAST);
    let mut acc = c_val;
    for step in 0..steps {
        let a_slice = fragment_slice(ctx, rw, a_val, step, slice_width);
        let b_slice = fragment_slice(ctx, rw, b_val, step, slice_width);
        let a_arg = mfma_operand(ctx, rw, a_slice, carriage);
        let b_arg = mfma_operand(ctx, rw, b_slice, carriage);
        let args = vec![a_arg, b_arg, acc, no_broadcast, no_broadcast, no_broadcast];
        acc = call_intrinsic(ctx, rw, &mfma_intrinsic(form, generation), cd_ty, args);
    }
    Some(acc)
}

/// A fragment slice as the MFMA intrinsics take it, carried as `carriage` says.
fn mfma_operand(
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    slice: Value,
    carriage: OperandCarriage,
) -> Value {
    let lanes = slice
        .get_type(ctx)
        .deref(ctx)
        .downcast_ref::<LlvmVectorType>()
        .expect("a fragment is held in a vector")
        .num_elements();
    let carried = match carriage {
        OperandCarriage::AsHeld => return slice,
        OperandCarriage::HalvesAsIntegers => {
            let halves = IntegerType::get(ctx, HALF_BITS, Signedness::Signless).into();
            LlvmVectorType::get(ctx, halves, lanes, VectorTypeKind::Fixed).into()
        }
        OperandCarriage::PackedBytes => {
            IntegerType::get(ctx, BYTE_BITS * lanes, Signedness::Signless).into()
        }
    };
    bitcast(ctx, rw, slice, carried)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_core::ir::devices::llvm::instruction::{E4M3, E5M2};

    #[test]
    fn each_form_names_its_intrinsic() {
        assert_eq!(
            mfma_intrinsic(MfmaForm::Int8, AmdMfma::Cdna3),
            "llvm.amdgcn.mfma.i32.16x16x32.i8"
        );
        assert_eq!(
            mfma_intrinsic(MfmaForm::Half { ab: BF16 }, AmdMfma::Cdna3),
            "llvm.amdgcn.mfma.f32.16x16x16bf16.1k"
        );
        let fp8 = MfmaForm::Fp8 { a: E5M2, b: E4M3 };
        assert_eq!(
            mfma_intrinsic(fp8, AmdMfma::Cdna3),
            "llvm.amdgcn.mfma.f32.16x16x32.bf8.fp8"
        );
    }
}
