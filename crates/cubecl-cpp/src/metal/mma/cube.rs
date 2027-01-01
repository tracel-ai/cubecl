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

use crate::metal::ty::{is_coherent_device_ptr, ptr_space, scalar_ptr_ty};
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
    let source = op.source(ctx);
    let layout = op.layout(ctx).0;
    if needs_elementwise_transfer(ctx, source, layout) {
        return elementwise_transfer(ctx, matrix, source, op.stride(ctx), layout, true);
    }
    let ty = matrix_ty(ctx, matrix);
    let view = view(
        &as_scalar_ptr(ctx, source),
        dims(ty.shape, ty.ident),
        op.stride(ctx).name(ctx).as_ref(),
        layout,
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
    if needs_elementwise_transfer(ctx, destination, layout) {
        return elementwise_transfer(ctx, matrix, destination, stride, layout, false);
    }
    let ty = matrix_ty(ctx, matrix);
    let view = view(
        &as_scalar_ptr(ctx, destination),
        dims(ty.shape, ty.ident),
        stride.name(ctx).as_ref(),
        layout,
    );
    format!("{}->store({view});\n", matrix.name(ctx))
}

/// Whether `cooperative_tensor::load` / `store` can't move a matrix through `ptr` in `layout`.
///
/// They static-assert an unqualified element type on the tensor view, so they reject
/// `coherent(device) T`. They also have no transpose: the view's first dimension is always the
/// matrix's columns, and strides of `{stride, 1}` don't transpose it either, so a column major
/// matrix would come out as if it were row major.
fn needs_elementwise_transfer(ctx: &Context, ptr: Value, layout: MatrixLayout) -> bool {
    layout == MatrixLayout::ColMajor || is_coherent_device_ptr(ctx, ptr)
}

/// Element-wise `cooperative_tensor` load or store, where [`needs_elementwise_transfer`].
///
/// Iterating `get_multidimensional_index`, whose first index is the column, places every element
/// by `layout` and keeps `ptr`'s address space and `coherent(device)` on every memory access.
fn elementwise_transfer(
    ctx: &Context,
    matrix: Value,
    ptr: Value,
    stride: Value,
    layout: MatrixLayout,
    is_load: bool,
) -> String {
    let mat = matrix.name(ctx);
    let ptr_ty = scalar_ptr_ty(ctx, ptr);
    let ptr_expr = as_scalar_ptr(ctx, ptr);
    let stride = stride.name(ctx);
    let offset = match layout {
        MatrixLayout::ColMajor => {
            "ulong(_cubecl_ct_idx[0]) * _cubecl_ct_stride + ulong(_cubecl_ct_idx[1])"
        }
        MatrixLayout::RowMajor | MatrixLayout::Undefined => {
            "ulong(_cubecl_ct_idx[1]) * _cubecl_ct_stride + ulong(_cubecl_ct_idx[0])"
        }
    };
    let assign = if is_load {
        format!("(*{mat})[_cubecl_ct_i] = _cubecl_ct_ptr[{offset}];")
    } else {
        format!("_cubecl_ct_ptr[{offset}] = (*{mat})[_cubecl_ct_i];")
    };
    format!(
        "{{\n\
{ptr_ty} const _cubecl_ct_ptr = {ptr_expr};\n\
const ulong _cubecl_ct_stride = ulong({stride});\n\
#pragma clang loop unroll(full)\n\
for (ushort _cubecl_ct_i = 0; _cubecl_ct_i < {mat}->get_capacity(); ++_cubecl_ct_i) {{\n\
    if ({mat}->is_valid_element(_cubecl_ct_i)) {{\n\
        auto _cubecl_ct_idx = {mat}->get_multidimensional_index(_cubecl_ct_i);\n\
        {assign}\n\
    }}\n\
}}\n\
}}\n"
    )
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{
        metal::register_metal_features,
        shared::{CompilationOptions, CppCompiler},
        target::Metal,
    };
    use cubecl_core::{
        self as cubecl, Compiler,
        cmma::{self, Cube, Matrix, MatrixIdent, MatrixLayout, MatrixView},
        ir::{
            AddressType, TargetProperties,
            settings::{ExecutionMode, KernelSettings},
        },
        prelude::*,
        runtime_tests::offline::offline_device_properties,
    };
    use cubecl_runtime::kernel::CubeKernel;

    #[cube(launch)]
    fn device_sync_cube_mma_handoff(
        lhs: &[f32],
        rhs: &[f32],
        partials: &mut [f32],
        out: &mut [f32],
    ) {
        let a = MatrixView::new(lhs, 32u32, MatrixLayout::RowMajor);
        let b = MatrixView::new(rhs, 32u32, MatrixLayout::RowMajor);
        let len = partials.len();
        let mut acc = Matrix::<f32, Cube>::from_value(
            MatrixIdent::Accumulator,
            32usize,
            32usize,
            32usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        cmma::load_with_layout(&mut acc, &partials[0..len], 32u32, MatrixLayout::RowMajor);
        cmma::execute(&a, &b, &acc, &acc);
        cmma::store(partials, &acc, 32u32, MatrixLayout::RowMajor);
        sync_storage();
        if UNIT_POS == 0 {
            out[0] = partials[0];
        }
    }

    #[cube(launch)]
    fn cube_sync_only_cube_mma(lhs: &[f32], rhs: &[f32], out: &mut [f32]) {
        let a = MatrixView::new(lhs, 32u32, MatrixLayout::RowMajor);
        let b = MatrixView::new(rhs, 32u32, MatrixLayout::RowMajor);
        let acc = Matrix::<f32, Cube>::from_value(
            MatrixIdent::Accumulator,
            32usize,
            32usize,
            32usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        cmma::execute(&a, &b, &acc, &acc);
        cmma::store(out, &acc, 32u32, MatrixLayout::RowMajor);
        sync_cube();
    }

    #[cube(launch)]
    fn cube_sync_only_cube_mma_col_major(lhs: &[f32], rhs: &[f32], init: &[f32], out: &mut [f32]) {
        let a = MatrixView::new(lhs, 16u32, MatrixLayout::RowMajor);
        let b = MatrixView::new(rhs, 32u32, MatrixLayout::RowMajor);
        let mut acc = Matrix::<f32, Cube>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            32usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        cmma::load_with_layout(&mut acc, init, 40u32, MatrixLayout::ColMajor);
        cmma::execute(&a, &b, &acc, &acc);
        cmma::store(out, &acc, 40u32, MatrixLayout::ColMajor);
        sync_cube();
    }

    fn metal4_properties() -> Arc<DeviceProperties> {
        let mut props = offline_device_properties(32);
        register_metal_features(&mut props);
        props.features.matmul.cube_mma_in_place = true;
        Arc::new(props)
    }

    fn settings() -> KernelSettings {
        KernelSettings::new(
            *CubeDim::new_1d(128),
            ExecutionMode::Checked,
            AddressType::U32,
        )
    }

    #[test]
    fn device_sync_cube_mma_load_and_store_preserve_coherent_device() {
        let kernel = device_sync_cube_mma_handoff::DeviceSyncCubeMmaHandoff::new(
            settings(),
            metal4_properties(),
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
        );
        let source = CppCompiler::<Metal>::default()
            .compile(kernel.define(), &CompilationOptions::default())
            .unwrap()
            .to_string();

        assert!(
            source.contains("coherent(device) device float * const _cubecl_ct_ptr"),
            "coherent cube-MMA load/store must keep coherent(device):\n{source}"
        );
        assert!(
            source.contains("->get_multidimensional_index(_cubecl_ct_i)"),
            "coherent cube-MMA load/store must iterate multidimensional indices:\n{source}"
        );
        assert!(
            !source.contains("->load(tensor(") && !source.contains("->store(tensor("),
            "coherent cube-MMA must not pass coherent(device) tensor to cooperative_tensor::load/store:\n{source}"
        );
    }

    #[test]
    fn cube_sync_only_cube_mma_keeps_cooperative_tensor_store() {
        let kernel = cube_sync_only_cube_mma::CubeSyncOnlyCubeMma::new(
            settings(),
            metal4_properties(),
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
        );
        let source = CppCompiler::<Metal>::default()
            .compile(kernel.define(), &CompilationOptions::default())
            .unwrap()
            .to_string();

        assert!(
            !source.contains("coherent(device)"),
            "cube-sync-only kernel must not emit coherent(device):\n{source}"
        );
        assert!(
            source.contains("->store(tensor("),
            "non-coherent cube-MMA should keep cooperative_tensor::store:\n{source}"
        );
    }

    /// `cooperative_tensor::load` / `store` have no transpose, so column major goes element-wise
    /// through plain `device` pointers.
    #[test]
    fn cube_sync_only_cube_mma_transposes_col_major() {
        let kernel = cube_sync_only_cube_mma_col_major::CubeSyncOnlyCubeMmaColMajor::new(
            settings(),
            metal4_properties(),
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
        );
        let source = CppCompiler::<Metal>::default()
            .compile(kernel.define(), &CompilationOptions::default())
            .unwrap()
            .to_string();

        let offset = "ulong(_cubecl_ct_idx[0]) * _cubecl_ct_stride + ulong(_cubecl_ct_idx[1])";
        assert_eq!(
            source.matches(offset).count(),
            2,
            "column major load and store must both stride over columns:\n{source}"
        );
        assert!(
            !source.contains("->load(tensor(") && !source.contains("->store(tensor("),
            "column major must not go through cooperative_tensor::load/store:\n{source}"
        );
        assert!(
            !source.contains("coherent(device)"),
            "cube-sync-only kernel must not emit coherent(device):\n{source}"
        );
    }
}
