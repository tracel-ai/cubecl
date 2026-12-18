//! Cube-scoped matrices as `MetalPerformancePrimitives`' `matmul2d`, run by every simdgroup of the
//! threadgroup. The accumulator is the op's destination `cooperative_tensor`, and the operands are
//! read where they lie ([`MultiplyAccumulateFromOp`]): an input `cooperative_tensor` is only
//! offered for a single simdgroup and 16 or 32 wide tiles.
//!
//! An MPP type is named after the whole operation, the descriptor and both operands, while an
//! accumulator is declared on its own, so its declaration reads the multiply it feeds.

use cubecl_core::{
    cmma::{MatrixIdent, MatrixLayout, MatrixShape},
    ir::{
        dialect::matrix::{LoadOp, MatrixLayoutAttr, MultiplyAccumulateFromOp},
        interfaces::{TypeExt, TypedExt},
        prelude::*,
        types::matrix::MatrixScope,
    },
};
use pliron::{operation::Operation, value::Value};

use crate::metal::ty::ptr_space;
use crate::shared::{
    CompilationOptions, CompilationState, CppValue,
    signature::RequiresIncludesOp,
    ty::TypeExtCPP,
    wmma_api_base::{as_scalar_ptr, matrix_ty},
};
use crate::target::Metal;

#[op_interface_impl]
impl RequiresIncludesOp<Metal> for MultiplyAccumulateFromOp {
    fn includes(&self, _ctx: &Context) -> Vec<String> {
        vec![
            "metal_tensor".into(),
            "MetalPerformancePrimitives/MetalPerformancePrimitives.h".into(),
        ]
    }
}

pub(crate) fn is_cube(ctx: &Context, matrix: Value) -> bool {
    matrix_ty(ctx, matrix).scope == MatrixScope::Cube
}

pub(crate) fn declare(ctx: &Context, matrix: Value) -> String {
    let ty = matrix_ty(ctx, matrix);
    assert_eq!(
        ty.ident,
        MatrixIdent::Accumulator,
        "Metal multiplies cube-scoped matrices from memory: pass `cmma::MatrixView`s to `cmma::execute`"
    );
    let mma = matrix
        .uses(ctx)
        .into_iter()
        .find_map(|it| Operation::get_op::<MultiplyAccumulateFromOp>(it.user_op(), ctx))
        .expect("A cube-scoped accumulator is written by `cmma::execute` from `cmma::MatrixView`s");
    let ty = format!(
        "{}::cooperative_tensor_destination_t<{}, {}, {}>",
        op_ty(ctx, &mma),
        view_ty(&writable_ptr(ctx, mma.lhs(ctx))),
        view_ty(&writable_ptr(ctx, mma.rhs(ctx))),
        ty.elem_ty.to_cpp(ctx),
    );
    let id = matrix.name(ctx);
    format!("{ty} {id}_store; thread {ty}* {id} = &{id}_store;\n")
}

pub(crate) fn load(ctx: &Context, op: &LoadOp) -> String {
    let matrix = op.matrix(ctx);
    let ty = matrix_ty(ctx, matrix);
    let view = view(
        &as_scalar_ptr(ctx, op.source(ctx)),
        dims(ty.shape, ty.ident),
        op.stride(ctx).name(ctx).as_ref(),
        op.layout(ctx).0,
    );
    format!("{}->load({view});\n", matrix.name(ctx))
}

pub(crate) fn fill(mat: &str, value: &str) -> String {
    format!(
        "#pragma clang loop unroll(full)
for (ushort i = 0; i < {mat}->get_capacity(); ++i) if ({mat}->is_valid_element(i)) (*{mat})[i] = {value};\n"
    )
}

pub(crate) fn multiply_accumulate_from(ctx: &Context, op: &MultiplyAccumulateFromOp) -> String {
    let shape = matrix_ty(ctx, op.acc(ctx)).shape;
    let operand = |ptr: Value, stride: Value, ident, layout| {
        let ptr = format!(
            "const_cast<{}>({})",
            writable_ptr(ctx, ptr),
            as_scalar_ptr(ctx, ptr)
        );
        view(&ptr, dims(shape, ident), stride.name(ctx).as_ref(), layout)
    };
    let a = operand(
        op.lhs(ctx),
        op.lhs_stride(ctx),
        MatrixIdent::A,
        op.lhs_layout(ctx).0,
    );
    let b = operand(
        op.rhs(ctx),
        op.rhs_stride(ctx),
        MatrixIdent::B,
        op.rhs_layout(ctx).0,
    );
    // `run` takes its operands by reference.
    format!(
        "{{\n{} op;\nauto a = {a};\nauto b = {b};\nop.run(a, b, *{});\n}}\n",
        op_ty(ctx, op),
        op.acc(ctx).name(ctx),
    )
}

pub(crate) fn store(
    ctx: &Context,
    matrix: Value,
    destination: Value,
    stride: Value,
    layout: MatrixLayout,
) -> String {
    let ty = matrix_ty(ctx, matrix);
    let view = view(
        &as_scalar_ptr(ctx, destination),
        dims(ty.shape, ty.ident),
        stride.name(ctx).as_ref(),
        layout,
    );
    format!("{}->store({view});\n", matrix.name(ctx))
}

/// The `matmul2d` an MMA runs: `acc += lhs · rhs` over the whole threadgroup, an operand
/// transposed where it is laid out column major.
fn op_ty(ctx: &Context, op: &MultiplyAccumulateFromOp) -> String {
    let MatrixShape { m, n, k } = matrix_ty(ctx, op.acc(ctx)).shape;
    let transposed = |layout: &MatrixLayoutAttr| layout.0 == MatrixLayout::ColMajor;
    let units = ctx.aux_ty::<CompilationState>().cube_dim.num_elems();
    let simdgroups = units / ctx.aux_ty::<CompilationOptions>().warp_size as u32;
    format!(
        "mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor({m}, {n}, {k}, {}, {}, false, \
         mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<{simdgroups}>>",
        transposed(&op.lhs_layout(ctx)),
        transposed(&op.rhs_layout(ctx)),
    )
}

/// The rows and columns of `ident`'s matrix in an MMA of `shape`.
fn dims(shape: MatrixShape, ident: MatrixIdent) -> (usize, usize) {
    match ident {
        MatrixIdent::A => (shape.m, shape.k),
        MatrixIdent::B => (shape.k, shape.n),
        MatrixIdent::Accumulator => (shape.m, shape.n),
    }
}

/// A `rows × cols` matrix in memory as an MPP tensor, whose first dimension is the contiguous one.
fn view(ptr: &str, (rows, cols): (usize, usize), stride: &str, layout: MatrixLayout) -> String {
    let (inner, outer) = match layout {
        MatrixLayout::ColMajor => (rows, cols),
        MatrixLayout::RowMajor | MatrixLayout::Undefined => (cols, rows),
    };
    format!(
        "tensor({ptr}, dextents<int, 2>{{{inner}, {outer}}}, array<int, 2>{{1, int({stride})}})"
    )
}

fn view_ty(ptr_ty: &str) -> String {
    format!("decltype(tensor(({ptr_ty})nullptr, dextents<int, 2>{{0, 0}}, array<int, 2>{{1, 0}}))")
}

/// `ptr`'s scalar pointer type, writable: `matmul2d` refuses a tensor of `const` elements, and only
/// reads its operands.
fn writable_ptr(ctx: &Context, ptr: Value) -> String {
    let ptr = ptr.get_type(ctx).as_ptr(ctx);
    let elem = ptr.inner.scalar_ty(ctx).to_cpp(ctx);
    format!("{} {elem}*", ptr_space(ctx, ptr.address_space))
}
