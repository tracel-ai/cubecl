use cubecl_core::{
    cmma::{MatrixIdent, MatrixLayout, MatrixShape},
    ir::features::{MmaConfig, ScaledMmaConfig},
};

pub type SupportedMmaCombinations = Vec<MmaConfig>;
pub type SupportedScaledMmaCombinations = Vec<ScaledMmaConfig>;

pub trait Architecture {
    fn warp_size(&self) -> u32;
    fn is_wmma_capable(&self) -> bool;
    fn is_mfma_capable(&self) -> bool;
    fn get_version(&self) -> u32 {
        0
    }
}

pub mod wmma_api_base {
    use cubecl_core::{
        cmma::{MatrixIdent, MatrixLayout, MatrixType},
        ir::{
            dialect::matrix::{CastOp, FillOp, LoadOp, MultiplyAccumulateOp, StoreOp},
            interfaces::{TypeExt, TypedExt},
            types::{
                PointerType,
                scalar::{BFloat16Type, Float8E4M3Type, Float8E5M2Type, TFloat32Type},
            },
        },
    };
    use pliron::{
        context::Context,
        r#type::{TypeHandle, Typed},
        value::Value,
    };

    use crate::shared::{
        CppValue,
        ty::{TypeExtCPP, ptr_constness},
    };

    use super::*;

    const ROCWMMA_NAMESPACE: &str = "rocwmma";

    /// Maps an IR matrix element type to the C++ type expected by `<rocwmma/rocwmma.hpp>` or
    /// `<mma.h>` fragment template parameters.
    ///
    /// On HIP, scalar `bf16` lowers to `__hip_bfloat16` (`<hip/hip_bf16.h>`) and `fp8` lowers to
    /// `uint8_t`, whereas `rocwmma` specializes fragments, loads, stores, and fills on
    /// `rocwmma::bfloat16_t` (`hip_bfloat16`), `rocwmma::float8_t`, and `rocwmma::bfloat8_t`.
    fn fragment_elem_cpp(ctx: &Context, elem_ty: TypeHandle, ns: &str) -> String {
        let ty = elem_ty.deref(ctx);
        if ty.is::<TFloat32Type>() {
            format!("{ns}::precision::tf32")
        } else if let Some(rocwmma_ty) = rocwmma_storage_elem_cpp(ctx, elem_ty, ns) {
            rocwmma_ty.into()
        } else {
            elem_ty.to_cpp(ctx)
        }
    }

    fn rocwmma_storage_elem_cpp(
        ctx: &Context,
        elem_ty: TypeHandle,
        ns: &str,
    ) -> Option<&'static str> {
        if ns != ROCWMMA_NAMESPACE {
            return None;
        }
        let ty = elem_ty.deref(ctx);
        if ty.is::<BFloat16Type>() {
            Some("rocwmma::bfloat16_t")
        } else if ty.is::<Float8E4M3Type>() {
            Some("rocwmma::float8_t")
        } else if ty.is::<Float8E5M2Type>() {
            Some("rocwmma::bfloat8_t")
        } else {
            None
        }
    }

    pub fn compile_matrix_declaration(ctx: &Context, val: Value, value_ty: TypeHandle) -> String {
        format!(
            "{} {id}_store; {} {id} = &{id}_store;",
            value_ty.to_cpp(ctx),
            val.get_type(ctx).to_cpp(ctx),
            id = val.name(ctx),
        )
    }

    pub fn compile_matrix(ctx: &Context, ty: &MatrixType, ns: &str) -> String {
        let elem = fragment_elem_cpp(ctx, ty.elem_ty, ns);
        let ident = match ty.ident {
            MatrixIdent::A => format!("{ns}::matrix_a"),
            MatrixIdent::B => format!("{ns}::matrix_b"),
            MatrixIdent::Accumulator => format!("{ns}::accumulator"),
        };
        let MatrixShape { m, n, k } = ty.shape;
        // The layout-free fragment specialization exists for the accumulator and for nothing else.
        let layout = match (ty.ident, ty.layout) {
            (MatrixIdent::Accumulator, _) => {
                return format!("{ns}::fragment<{ident}, {m}, {n}, {k}, {elem}>");
            }
            (_, MatrixLayout::ColMajor) => format!("{ns}::col_major"),
            (_, MatrixLayout::RowMajor) => format!("{ns}::row_major"),
            (_, MatrixLayout::Undefined) => {
                panic!("An A or B fragment names the layout of the data it is loaded from.")
            }
        };
        format!("{ns}::fragment<{ident}, {m}, {n}, {k}, {elem}, {layout}>")
    }

    pub fn fill(ctx: &Context, op: &FillOp, namespace: &str) -> String {
        let mat = op.matrix(ctx).name(ctx);
        let value = op.value(ctx).name(ctx);
        let mat_ty = matrix_ty(ctx, op.matrix(ctx));
        let value = match rocwmma_storage_elem_cpp(ctx, mat_ty.elem_ty, namespace) {
            Some(elem) => format!("__builtin_bit_cast({elem}, {value})"),
            None => value.to_string(),
        };
        format!("{namespace}::fill_fragment(*{mat}, {value});")
    }

    pub fn load(ctx: &Context, op: &LoadOp, namespace: &str) -> String {
        let mat = op.matrix(ctx).name(ctx);
        let stride = op.stride(ctx).name(ctx);
        let mat_ty = matrix_ty(ctx, op.matrix(ctx));
        let ptr = as_matrix_scalar_ptr(ctx, op.source(ctx), mat_ty.elem_ty, namespace);
        // CUDA is annoying and doesn't allow layout on A/B even though the PTX equivalent takes one
        let layout = match mat_ty.ident {
            MatrixIdent::A | MatrixIdent::B => String::new(),
            MatrixIdent::Accumulator => match op.layout(ctx).0 {
                MatrixLayout::RowMajor => format!(", {namespace}::mem_row_major"),
                MatrixLayout::ColMajor => format!(", {namespace}::mem_col_major"),
                _ => String::new(),
            },
        };
        format!("{namespace}::load_matrix_sync(*{mat}, {ptr}, {stride}{layout});")
    }

    pub fn store(ctx: &Context, op: &StoreOp, namespace: &str) -> String {
        let mat = op.matrix(ctx).name(ctx);
        let stride = op.stride(ctx).name(ctx);
        let mat_ty = matrix_ty(ctx, op.matrix(ctx));
        let destination = as_matrix_scalar_ptr(ctx, op.destination(ctx), mat_ty.elem_ty, namespace);
        // CUDA is annoying and doesn't allow layout on A/B even though the PTX equivalent takes one
        let layout = match mat_ty.ident {
            MatrixIdent::A | MatrixIdent::B => String::new(),
            MatrixIdent::Accumulator => match op.layout(ctx).0 {
                MatrixLayout::RowMajor => format!(", {namespace}::mem_row_major"),
                MatrixLayout::ColMajor => format!(", {namespace}::mem_col_major"),
                _ => String::new(),
            },
        };

        format!("{namespace}::store_matrix_sync({destination}, *{mat}, {stride}{layout});")
    }

    pub fn execute(ctx: &Context, op: &MultiplyAccumulateOp, namespace: &str) -> String {
        let mat_a = op.mat_a(ctx).name(ctx);
        let mat_b = op.mat_b(ctx).name(ctx);
        let mat_c = op.mat_c(ctx).name(ctx);
        let mat_d = op.mat_d(ctx).name(ctx);

        format!("{namespace}::mma_sync(*{mat_d}, *{mat_a}, *{mat_b}, *{mat_c});")
    }

    pub fn cast(ctx: &Context, op: &CastOp) -> String {
        let input = op.input(ctx).name(ctx);
        let output = op.output(ctx).name(ctx);
        let in_ty = matrix_ty(ctx, op.input(ctx));
        let out_ty = matrix_ty(ctx, op.output(ctx));
        let is_rocwmma = op
            .output(ctx)
            .unwrap_ptr(ctx)
            .to_cpp(ctx)
            .starts_with("rocwmma::");
        if is_rocwmma {
            let out_elem = fragment_elem_cpp(ctx, out_ty.elem_ty, ROCWMMA_NAMESPACE);
            let touches_bf16 = in_ty.elem_ty.deref(ctx).is::<BFloat16Type>()
                || out_ty.elem_ty.deref(ctx).is::<BFloat16Type>();
            if touches_bf16 {
                return format!(
                    "for(int t=0; t<{input}->num_elements; t++) {{ {output}->x[t] = {out_elem}(float({input}->x[t])); }}"
                );
            }
            return format!(
                "for(int t=0; t<{input}->num_elements; t++) {{ {output}->x[t] = {out_elem}({input}->x[t]); }}"
            );
        }
        let out_elem = out_ty.elem_ty.to_cpp(ctx);
        format!(
            "for(int t=0; t<{input}->num_elements; t++) {{ {output}->x[t] = {out_elem}({input}->x[t]); }}"
        )
    }

    fn as_matrix_scalar_ptr(
        ctx: &Context,
        value: Value,
        elem_ty: TypeHandle,
        namespace: &str,
    ) -> String {
        if let Some(rocwmma_elem) = rocwmma_storage_elem_cpp(ctx, elem_ty, namespace) {
            let PointerType { address_space, .. } = value.get_type(ctx).as_ptr(ctx);
            let constness = ptr_constness(ctx, address_space);
            return format!(
                "reinterpret_cast<{rocwmma_elem} {constness}*>({})",
                value.name(ctx)
            );
        }
        as_scalar_ptr(ctx, value)
    }

    pub fn as_scalar_ptr(ctx: &Context, value: Value) -> String {
        let PointerType {
            inner,
            address_space,
        } = value.get_type(ctx).as_ptr(ctx);
        let new_ty = PointerType::get(ctx, inner.scalar_ty(ctx), address_space).to_handle();
        format!(
            "reinterpret_cast<{}>({})",
            new_ty.to_cpp(ctx),
            value.name(ctx)
        )
    }

    pub fn matrix_ty(ctx: &Context, value: impl Typed) -> MatrixType {
        let ty = value.unwrap_ptr(ctx).deref(ctx);
        *ty.downcast_ref::<MatrixType>().unwrap()
    }
}

pub fn frag_ident_str(frag: &MatrixIdent) -> &str {
    match frag {
        MatrixIdent::A => "a",
        MatrixIdent::B => "b",
        MatrixIdent::Accumulator => "c",
    }
}

pub fn frag_layout_str(frag: &MatrixLayout) -> &str {
    match frag {
        MatrixLayout::ColMajor => "col",
        MatrixLayout::RowMajor => "row",
        MatrixLayout::Undefined => "",
    }
}

#[cfg(all(test, feature = "hip"))]
mod tests {
    use super::*;
    use crate::target::{CtxTarget, Target};
    use cubecl_core::{
        cmma::MatrixType,
        ir::types::{
            matrix::MatrixScope,
            scalar::{BFloat16Type, Float8E4M3Type, Float8E5M2Type, Float16Type, TFloat32Type},
        },
    };
    use pliron::context::Context;

    #[test]
    fn rocwmma_fragments_use_rocwmma_bf16_and_fp8_types() {
        let mut ctx = Context::new();
        ctx.set_target(Target::Hip);
        let shape = MatrixShape {
            m: 16,
            n: 16,
            k: 16,
        };

        let bf16_ty = BFloat16Type::get(&ctx).to_handle();
        let mat_a = MatrixType {
            ident: MatrixIdent::A,
            layout: MatrixLayout::RowMajor,
            shape,
            elem_ty: bf16_ty,
            scope: MatrixScope::Plane,
        };
        assert_eq!(
            wmma_api_base::compile_matrix(&ctx, &mat_a, "rocwmma"),
            "rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, rocwmma::bfloat16_t, rocwmma::row_major>"
        );

        let mat_acc = MatrixType {
            ident: MatrixIdent::Accumulator,
            layout: MatrixLayout::Undefined,
            shape,
            elem_ty: bf16_ty,
            scope: MatrixScope::Plane,
        };
        assert_eq!(
            wmma_api_base::compile_matrix(&ctx, &mat_acc, "rocwmma"),
            "rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, rocwmma::bfloat16_t>"
        );

        let e4m3_ty = Float8E4M3Type::get(&ctx).to_handle();
        let mat_fp8 = MatrixType {
            ident: MatrixIdent::B,
            layout: MatrixLayout::ColMajor,
            shape,
            elem_ty: e4m3_ty,
            scope: MatrixScope::Plane,
        };
        assert_eq!(
            wmma_api_base::compile_matrix(&ctx, &mat_fp8, "rocwmma"),
            "rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, rocwmma::float8_t, rocwmma::col_major>"
        );

        let e5m2_ty = Float8E5M2Type::get(&ctx).to_handle();
        let mat_bf8 = MatrixType {
            ident: MatrixIdent::A,
            layout: MatrixLayout::RowMajor,
            shape,
            elem_ty: e5m2_ty,
            scope: MatrixScope::Plane,
        };
        assert_eq!(
            wmma_api_base::compile_matrix(&ctx, &mat_bf8, "rocwmma"),
            "rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, rocwmma::bfloat8_t, rocwmma::row_major>"
        );

        let f16_ty = Float16Type::get(&ctx).to_handle();
        let mat_f16 = MatrixType {
            ident: MatrixIdent::A,
            layout: MatrixLayout::RowMajor,
            shape,
            elem_ty: f16_ty,
            scope: MatrixScope::Plane,
        };
        assert_eq!(
            wmma_api_base::compile_matrix(&ctx, &mat_f16, "rocwmma"),
            "rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, __half, rocwmma::row_major>"
        );

        let tf32_ty = TFloat32Type::get(&ctx).to_handle();
        let mat_tf32 = MatrixType {
            ident: MatrixIdent::A,
            layout: MatrixLayout::RowMajor,
            shape,
            elem_ty: tf32_ty,
            scope: MatrixScope::Plane,
        };
        assert_eq!(
            wmma_api_base::compile_matrix(&ctx, &mat_tf32, "rocwmma"),
            "rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, rocwmma::precision::tf32, rocwmma::row_major>"
        );
    }
}
