pub(crate) mod cube;
pub mod manual;

use core::cell::Ref;

use cubecl_core::{
    cmma::{MatrixLayout, MatrixShape, MatrixType},
    ir::{
        dialect::matrix::{
            CastOp, FillOp, LoadOp, MultiplyAccumulateFromOp, MultiplyAccumulateOp, StoreOp,
        },
        interfaces::TypedExt,
        prelude::*,
    },
};

use crate::{
    metal::{
        builtin::MslSimdgroupLane,
        metal_op,
        ty::{is_coherent_device_ptr, metal_ty, scalar_ptr_ty},
    },
    shared::{
        CompilationOptions, CppValue, DeclareMatrixOp,
        ty::{TypeExtCPP, TypeToCPP},
        wmma_api_base::{self, as_scalar_ptr},
    },
    target::Metal,
};

pub fn compile_cmma_includes_metal() -> String {
    "#include <metal_simdgroup_matrix>\n".into()
}

metal_ty!(MatrixType, |ty, ctx| {
    let MatrixShape { m, n, k } = ty.shape;
    let ty = ty.elem_ty.to_cpp(ctx);
    // currently as of Metal 3.2 only fragments of 8x8x8 are supported
    if m != 8 || n != 8 || k != 8 {
        panic!("{m}x{n}x{k} fragments not supported. Only 8x8x8 fragments are supported.");
    }
    format!("simdgroup_{ty}8x8")
});

metal_op!(DeclareMatrixOp, |op, ctx| {
    if cube::is_cube(ctx, op.get_result(ctx)) {
        return cube::declare(ctx, op.get_result(ctx));
    }
    wmma_api_base::compile_matrix_declaration(
        ctx,
        op.get_result(ctx),
        op.value_ty(ctx).get_type(ctx),
    )
});

metal_op!(FillOp, |op, ctx| {
    let mat = op.matrix(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    if cube::is_cube(ctx, op.matrix(ctx)) {
        return cube::fill(mat.as_ref(), value.as_ref());
    }
    let ty = op.value(ctx).get_type(ctx).to_cpp(ctx);

    format!("*{mat} = make_filled_simdgroup_matrix<{ty}, 8, 8>({value});\n",)
});

metal_op!(LoadOp, |op, ctx| {
    if cube::is_cube(ctx, op.matrix(ctx)) {
        return cube::load(ctx, op);
    }
    let frag = op.matrix(ctx).name(ctx);
    let source = op.source(ctx);
    let ptr = as_scalar_ptr(ctx, source);
    let stride = op.stride(ctx).name(ctx);
    let mat_ty = matrix_ty(ctx, op.matrix(ctx));
    let layout = match mat_ty.layout {
        MatrixLayout::Undefined => op.layout(ctx).0,
        other => other,
    };
    let transpose = matches!(layout, MatrixLayout::ColMajor);
    if is_coherent_device_ptr(ctx, source) {
        return coherent_simdgroup_transfer(
            ctx,
            &mat_ty.shape,
            frag.as_ref(),
            source,
            &ptr,
            stride.as_ref(),
            transpose,
            true,
        );
    }
    format!("simdgroup_load(*{frag}, {ptr}, {stride}, 0, {transpose});\n")
});

metal_op!(StoreOp, |op, ctx| {
    if cube::is_cube(ctx, op.matrix(ctx)) {
        return cube::store(
            ctx,
            op.matrix(ctx),
            op.destination(ctx),
            op.stride(ctx),
            op.layout(ctx).0,
        );
    }
    let mat = op.matrix(ctx).name(ctx);
    let dst = op.destination(ctx);
    let destination = as_scalar_ptr(ctx, dst);
    let stride = op.stride(ctx).name(ctx);
    let transpose = matches!(op.layout(ctx).0, MatrixLayout::ColMajor);
    if is_coherent_device_ptr(ctx, dst) {
        let mat_ty = matrix_ty(ctx, op.matrix(ctx));
        let mut out = coherent_simdgroup_transfer(
            ctx,
            &mat_ty.shape,
            mat.as_ref(),
            dst,
            &destination,
            stride.as_ref(),
            transpose,
            false,
        );
        out.push_str("simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n");
        return out;
    }
    format!(
        "
simdgroup_store(*{mat}, {destination}, {stride}, 0, {transpose});
simdgroup_barrier(mem_flags::mem_threadgroup);"
    )
});

/// Element-wise `simdgroup_matrix` load or store through a `coherent(device) device T *` pointer.
///
/// Apple's `<metal_simdgroup_matrix>` only overloads `simdgroup_load` and `simdgroup_store` for
/// plain `device T *` and `threadgroup T *`; passing `coherent(device) device T *` fails template
/// deduction (`'T'` vs. `'coherent(device) T'`). Casting the qualifier away would surrender device
/// coherence on cross-threadgroup buffers, so we transfer each lane's two `thread_elements()`
/// directly through the `coherent(device)` pointer using the 8x8 simdgroup lane layout
/// (see `manual.rs` and `cubecl_ir::MmaLanes::Simdgroup`). `MatrixType` already rejects non-8x8x8
/// shapes on Metal 3.2; we re-assert that invariant here.
#[allow(clippy::too_many_arguments)]
fn coherent_simdgroup_transfer(
    ctx: &Context,
    shape: &MatrixShape,
    mat: &str,
    ptr_val: Value,
    ptr_expr: &str,
    stride: &str,
    transpose: bool,
    is_load: bool,
) -> String {
    let MatrixShape { m, n, k } = *shape;
    assert!(
        m == 8 && n == 8 && k == 8,
        "{m}x{n}x{k} coherent simdgroup matrix not supported. Only 8x8x8 fragments are supported."
    );
    let ptr_ty = scalar_ptr_ty(ctx, ptr_val);
    let lane = ctx
        .try_aux_ty::<MslSimdgroupLane>()
        .and_then(|lane| lane.0)
        .expect("coherent simdgroup matrix op requires [[thread_index_in_simdgroup]]")
        .name(ctx);
    let (idx0, idx1) = if transpose {
        (
            "_cubecl_simd_col * _cubecl_simd_stride + _cubecl_simd_row",
            "(_cubecl_simd_col + 1ul) * _cubecl_simd_stride + _cubecl_simd_row",
        )
    } else {
        (
            "_cubecl_simd_row * _cubecl_simd_stride + _cubecl_simd_col",
            "_cubecl_simd_row * _cubecl_simd_stride + _cubecl_simd_col + 1ul",
        )
    };
    let (op0, op1) = if is_load {
        (
            format!("{mat}->thread_elements()[0] = _cubecl_simd_ptr[{idx0}];"),
            format!("{mat}->thread_elements()[1] = _cubecl_simd_ptr[{idx1}];"),
        )
    } else {
        (
            format!("_cubecl_simd_ptr[{idx0}] = {mat}->thread_elements()[0];"),
            format!("_cubecl_simd_ptr[{idx1}] = {mat}->thread_elements()[1];"),
        )
    };
    format!(
        "{{\n\
{ptr_ty} const _cubecl_simd_ptr = {ptr_expr};\n\
const ulong _cubecl_simd_lane = ulong({lane});\n\
const ulong _cubecl_simd_row = ((_cubecl_simd_lane >> 4) << 2) + ((_cubecl_simd_lane >> 1) & 3ul);\n\
const ulong _cubecl_simd_col = (((_cubecl_simd_lane >> 3) & 1ul) << 2) + ((_cubecl_simd_lane & 1ul) << 1);\n\
const ulong _cubecl_simd_stride = ulong({stride});\n\
{op0}\n\
{op1}\n\
}}\n"
    )
}

metal_op!(MultiplyAccumulateOp, |op, ctx| {
    let a = op.mat_a(ctx).name(ctx);
    let b = op.mat_b(ctx).name(ctx);
    let c = op.mat_c(ctx).name(ctx);
    let d = op.mat_d(ctx).name(ctx);
    format!("simdgroup_multiply_accumulate(*{d}, *{a}, *{b}, *{c});\n")
});

metal_op!(MultiplyAccumulateFromOp, |op, ctx| {
    cube::multiply_accumulate_from(ctx, op)
});

metal_op!(CastOp, |op, ctx| {
    let input = op.input(ctx).name(ctx);
    let output = op.output(ctx).name(ctx);
    let output_ty = matrix_ty(ctx, op.output(ctx));
    let ty = output_ty.elem_ty.to_cpp(ctx);
    let threads_per_simdgroup = ctx.aux_ty::<CompilationOptions>().warp_size;
    let elements_held_by_each_thread =
        elements_held_by_each_thread(&output_ty.shape, threads_per_simdgroup);
    format!(
        "
simdgroup_barrier(mem_flags::mem_none);
for(int e=0; e<{elements_held_by_each_thread}; e++) {{
    {output}->thread_elements()[e] = {ty}({input}->thread_elements()[e]);
}}"
    )
});

fn elements_held_by_each_thread(shape: &MatrixShape, threads_per_simdgroup: usize) -> usize {
    (shape.m * shape.n) / threads_per_simdgroup
}

fn matrix_ty(ctx: &Context, ty: impl Typed) -> Ref<'_, MatrixType> {
    let ty = ty.unwrap_ptr(ctx).deref(ctx);
    Ref::map(ty, |ty| {
        ty.downcast_ref::<MatrixType>().expect("Should be matrix")
    })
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
        cmma::{self, Matrix, MatrixIdent, MatrixLayout},
        ir::{
            AddressType, TargetProperties,
            settings::{ExecutionMode, KernelSettings},
        },
        prelude::*,
        runtime_tests::offline::offline_device_properties,
    };
    use cubecl_runtime::kernel::CubeKernel;

    #[cube(launch)]
    fn device_sync_cmma_store_handoff(
        a: &[f32],
        b: &[f32],
        partials: &mut [f32],
        counter: &[Atomic<u32>],
        out: &mut [f32],
    ) {
        let mut mat_a = unsafe {
            Matrix::<f32>::uninitialized(
                MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
            )
        };
        let mut mat_b = unsafe {
            Matrix::<f32>::uninitialized(
                MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
            )
        };
        let acc = Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        cmma::load(&mut mat_a, a, 8u32);
        cmma::load(&mut mat_b, b, 8u32);
        cmma::execute(&mat_a, &mat_b, &acc, &acc);
        cmma::store(partials, &acc, 8u32, MatrixLayout::RowMajor);
        sync_storage();
        let mut arrived = Shared::<u32>::new();
        if UNIT_POS == 0 {
            *arrived = counter[0].fetch_add(1u32);
        }
        sync_storage();
        if *arrived == (CUBE_COUNT - 1) as u32 && UNIT_POS == 0 {
            out[0] = partials[0];
        }
    }

    #[cube(launch)]
    fn device_sync_cmma_load_row_and_col(partials: &mut [f32], out: &mut [f32]) {
        let mut mat_a = unsafe {
            Matrix::<f32>::uninitialized(
                MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
            )
        };
        let mut mat_b = unsafe {
            Matrix::<f32>::uninitialized(
                MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                MatrixLayout::ColMajor,
            )
        };
        let acc = Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let len = partials.len();
        cmma::load(&mut mat_a, &partials[0..len], 8u32);
        cmma::load(&mut mat_b, &partials[0..len], 8u32);
        cmma::execute(&mat_a, &mat_b, &acc, &acc);
        cmma::store(partials, &acc, 8u32, MatrixLayout::ColMajor);
        sync_storage();
        out[UNIT_POS_PLANE as usize] = partials[UNIT_POS_PLANE as usize];
    }

    #[cube(launch)]
    fn system_sync_cmma_roundtrip(partials: &mut [f32], out: &mut [f32]) {
        let mut mat_a = unsafe {
            Matrix::<f32>::uninitialized(
                MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
            )
        };
        let acc = Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let len = partials.len();
        cmma::load(&mut mat_a, &partials[0..len], 8u32);
        cmma::execute(&mat_a, &mat_a, &acc, &acc);
        cmma::store(partials, &acc, 8u32, MatrixLayout::RowMajor);
        sync_system();
        out[0] = partials[0];
    }

    #[cube(launch)]
    fn device_sync_cmma_shared_and_ro(a: &[f32], partials: &mut [f32], out: &mut [f32]) {
        let mut smem = Shared::<[f32]>::new_slice(64usize);
        let mut mat_a = unsafe {
            Matrix::<f32>::uninitialized(
                MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
            )
        };
        let mut mat_b = unsafe {
            Matrix::<f32>::uninitialized(
                MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
            )
        };
        let acc = Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        cmma::load(&mut mat_a, a, 8u32);
        cmma::load(&mut mat_b, &smem, 8u32);
        cmma::execute(&mat_a, &mat_b, &acc, &acc);
        cmma::store(&mut smem, &acc, 8u32, MatrixLayout::RowMajor);
        if UNIT_POS == 0 {
            partials[0] = smem[0];
        }
        sync_storage();
        if UNIT_POS == 0 {
            out[0] = partials[0];
        }
    }

    #[cube(launch)]
    fn cube_sync_cmma_only(a: &[f32], scratch: &mut [f32], out: &mut [f32]) {
        let mut mat_a = unsafe {
            Matrix::<f32>::uninitialized(
                MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
            )
        };
        let acc = Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        cmma::load(&mut mat_a, a, 8u32);
        cmma::execute(&mat_a, &mat_a, &acc, &acc);
        cmma::store(scratch, &acc, 8u32, MatrixLayout::RowMajor);
        sync_cube();
        if UNIT_POS == 0 {
            out[0] = scratch[0];
        }
    }

    #[cube(launch)]
    fn cube_sync_cmma_row_and_col_store(a: &[f32], row_out: &mut [f32], col_out: &mut [f32]) {
        let mut mat_a = unsafe {
            Matrix::<f32>::uninitialized(
                MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
            )
        };
        let acc = Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        cmma::load(&mut mat_a, a, 8u32);
        cmma::execute(&mat_a, &mat_a, &acc, &acc);
        cmma::store(row_out, &acc, 8u32, MatrixLayout::RowMajor);
        cmma::store(col_out, &acc, 8u32, MatrixLayout::ColMajor);
        sync_cube();
    }

    fn metal_properties() -> Arc<DeviceProperties> {
        let mut props = offline_device_properties(32);
        register_metal_features(&mut props);
        Arc::new(props)
    }

    fn kernel_settings() -> KernelSettings {
        KernelSettings::new(
            *CubeDim::new_1d(32),
            ExecutionMode::Checked,
            AddressType::U32,
        )
    }

    fn compile_metal(kernel: impl CubeKernel) -> String {
        CppCompiler::<Metal>::default()
            .compile(kernel.define(), &CompilationOptions::default())
            .unwrap()
            .to_string()
    }

    fn kernel_signature(source: &str) -> &str {
        source
            .lines()
            .find(|line| line.contains("[[kernel]]"))
            .unwrap_or_else(|| panic!("expected kernel signature:\n{source}"))
    }

    #[test]
    fn device_sync_cmma_store_preserves_coherent_device_and_injects_lane() {
        let source = compile_metal(
            device_sync_cmma_store_handoff::DeviceSyncCmmaStoreHandoff::new(
                kernel_settings(),
                metal_properties(),
                Arc::new(TargetProperties::default()),
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
            ),
        );
        let sig = kernel_signature(&source);

        assert!(
            sig.contains("coherent(device) device float * const"),
            "partials must stay coherent(device):\n{sig}"
        );
        assert_eq!(
            sig.matches("[[thread_index_in_simdgroup]]").count(),
            1,
            "lane builtin must be injected once:\n{sig}"
        );
        // Read-only inputs still use hardware simdgroup_load.
        assert!(
            source.contains("simdgroup_load("),
            "read-only inputs should keep simdgroup_load:\n{source}"
        );
        // Coherent destination must not call simdgroup_store and must keep coherent(device).
        assert!(
            !source.contains("simdgroup_store("),
            "coherent(device) destination must not emit simdgroup_store:\n{source}"
        );
        assert!(
            source.contains("coherent(device) device float * const _cubecl_simd_ptr = reinterpret_cast<coherent(device) device float *>("),
            "coherent store must preserve coherent(device) pointer type:\n{source}"
        );
        assert!(
            source.contains("->thread_elements()[0]") && source.contains("->thread_elements()[1]"),
            "coherent store must write both thread_elements:\n{source}"
        );
        assert!(
            source
                .contains("simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"),
            "coherent store must issue device+threadgroup simdgroup barrier:\n{source}"
        );
    }

    #[test]
    fn device_sync_cmma_load_row_and_col_major_deduplicates_lane() {
        let source = compile_metal(
            device_sync_cmma_load_row_and_col::DeviceSyncCmmaLoadRowAndCol::new(
                kernel_settings(),
                metal_properties(),
                Arc::new(TargetProperties::default()),
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
            ),
        );
        let sig = kernel_signature(&source);

        assert_eq!(
            sig.matches("[[thread_index_in_simdgroup]]").count(),
            1,
            "existing UNIT_POS_PLANE and coherent matrix op must share one lane param:\n{sig}"
        );
        assert!(
            !source.contains("simdgroup_load(") && !source.contains("simdgroup_store("),
            "coherent(device) load/store must not emit simdgroup_load/simdgroup_store:\n{source}"
        );
        assert!(
            source.contains(
                "_cubecl_simd_ptr[_cubecl_simd_row * _cubecl_simd_stride + _cubecl_simd_col]"
            ),
            "expected row-major coherent load:\n{source}"
        );
        assert!(
            source.contains(
                "_cubecl_simd_ptr[_cubecl_simd_col * _cubecl_simd_stride + _cubecl_simd_row]"
            ),
            "expected col-major coherent load/store:\n{source}"
        );
        assert_eq!(
            source
                .matches("coherent(device) device float * const _cubecl_simd_ptr")
                .count(),
            3,
            "expected 2 coherent loads (row A, col B) + 1 coherent store (col):\n{source}"
        );
        assert!(
            source.contains("_cubecl_simd_ptr[(_cubecl_simd_col + 1ul) * _cubecl_simd_stride + _cubecl_simd_row]"),
            "expected col-major second cell coherent transfer:\n{source}"
        );
    }

    #[test]
    fn system_sync_cmma_load_and_store_preserve_coherent_device() {
        let source = compile_metal(system_sync_cmma_roundtrip::SystemSyncCmmaRoundtrip::new(
            kernel_settings(),
            metal_properties(),
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
        ));
        let sig = kernel_signature(&source);

        assert!(
            sig.contains("coherent(device) device float * const"),
            "system-scope sync must qualify read-write partials as coherent(device):\n{sig}"
        );
        assert!(
            !source.contains("simdgroup_load(") && !source.contains("simdgroup_store("),
            "system-scope coherent load/store must not emit simdgroup_load/simdgroup_store:\n{source}"
        );
        assert!(
            source.contains("coherent(device) device float * const _cubecl_simd_ptr"),
            "system-scope coherent transfer must keep coherent(device):\n{source}"
        );
    }

    #[test]
    fn device_sync_cmma_on_shared_and_readonly_keeps_simdgroup_intrinsics() {
        let source = compile_metal(
            device_sync_cmma_shared_and_ro::DeviceSyncCmmaSharedAndRo::new(
                kernel_settings(),
                metal_properties(),
                Arc::new(TargetProperties::default()),
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
            ),
        );
        let sig = kernel_signature(&source);

        assert!(
            !sig.contains("[[thread_index_in_simdgroup]]"),
            "non-coherent matrix ops should not inject thread_index_in_simdgroup:\n{sig}"
        );
        assert!(
            source.contains("simdgroup_load(") && source.contains("simdgroup_store("),
            "shared and read-only matrix ops should keep simdgroup_load/simdgroup_store:\n{source}"
        );
    }

    #[test]
    fn cube_sync_only_cmma_keeps_simdgroup_intrinsics() {
        let source = compile_metal(cube_sync_cmma_only::CubeSyncCmmaOnly::new(
            kernel_settings(),
            metal_properties(),
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
        ));

        assert!(
            !source.contains("coherent(device)"),
            "cube-sync-only kernel must not emit coherent(device):\n{source}"
        );
        assert!(
            source.contains("simdgroup_load(") && source.contains("simdgroup_store("),
            "cube-sync-only kernel must keep simdgroup_load/simdgroup_store:\n{source}"
        );
    }

    #[test]
    fn cube_sync_cmma_store_passes_transpose_flag_for_col_major() {
        let source = compile_metal(
            cube_sync_cmma_row_and_col_store::CubeSyncCmmaRowAndColStore::new(
                kernel_settings(),
                metal_properties(),
                Arc::new(TargetProperties::default()),
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
            ),
        );

        assert!(
            !source.contains("coherent(device)"),
            "cube-sync-only kernel must not emit coherent(device):\n{source}"
        );
        assert!(
            source.contains(", 0, false);"),
            "non-coherent row-major simdgroup_store must pass transpose=false:\n{source}"
        );
        assert!(
            source.contains(", 0, true);"),
            "non-coherent col-major simdgroup_store must pass transpose=true:\n{source}"
        );
    }
}
