macro_rules! hip_op {
    ($ty: ty, $impl: expr) => {
        #[pliron::derive::op_interface_impl]
        impl $crate::shared::operation::OpToCPP<$crate::target::Hip> for $ty {
            fn to_cpp(&self, ctx: &pliron::context::Context) -> String {
                $crate::shared::closure_inference_hack::<$ty, String>(self, ctx, $impl)
            }
        }
    };
}
use crate::{
    shared::{CompilationOptions, lowering::LowerOp},
    target::Hip,
};
use cubecl_core::{
    frontend::polyfills::expand_dp4a_polyfill,
    ir::{
        Scope,
        dialect::{
            bitwise::BytePermuteOp,
            math::Dp4aOp,
            synchronization::{
                FenceOp, MemoryOrder, ScheduleBarrierOp, SyncOp, SyncPlaneStorageOp, SyncScope,
            },
        },
        prelude::*,
    },
};
pub(super) use hip_op;

macro_rules! hip_op_with_out {
    ($ty: ty, $impl: expr) => {
        #[pliron::derive::op_interface_impl]
        impl $crate::shared::operation::OpToCPP<$crate::target::Hip> for $ty {
            fn to_cpp(&self, ctx: &pliron::context::Context) -> String {
                use cubecl_core::ir::prelude::*;
                use $crate::shared::CppValue;
                let op = $crate::shared::closure_inference_hack::<$ty, String>(self, ctx, $impl);
                let out = self.get_result(ctx).fmt_left(ctx);
                format!("{out} = {op};\n")
            }
        }
    };
}
pub(super) use hip_op_with_out;

hip_op!(SyncOp, |op, ctx| {
    match op.scope(ctx).0 {
        SyncScope::Plane => {
            // HIP has no `__syncwarp`. AMD wavefronts execute in lockstep, so the
            // execution half of the sync is a compiler scheduling barrier; the
            // wavefront-scope fence makes LDS writes by other lanes of the wave
            // visible past the sync.

            "
__builtin_amdgcn_fence(__ATOMIC_ACQ_REL, \"wavefront\", \"local\");
__builtin_amdgcn_wave_barrier();\n"
        }
        // `__syncthreads` fences global memory as well, so the barrier and its fences are written
        // out.
        SyncScope::Cube => {
            "
__builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\", \"local\");
__builtin_amdgcn_s_barrier();
__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\", \"local\");\n"
        }
        // As on CUDA: `__syncthreads` is the block's own ordering, and the fence is what makes
        // this block's writes visible to the others.
        SyncScope::Device => "__threadfence();\n__syncthreads();\n",
        // The same at the system's scope, which reaches the host and peer devices.
        SyncScope::System => "__threadfence_system();\n__syncthreads();\n__threadfence_system();\n",
        SyncScope::Unit => "",
    }
    .into()
});

hip_op!(FenceOp, |op, ctx| {
    let order = match op.order(ctx).0 {
        MemoryOrder::Acquire => "__ATOMIC_ACQUIRE",
        MemoryOrder::Release => "__ATOMIC_RELEASE",
        MemoryOrder::AcqRel => "__ATOMIC_ACQ_REL",
    };
    let scope = match op.scope(ctx).0 {
        SyncScope::Plane => "wavefront",
        SyncScope::Cube => "workgroup",
        SyncScope::Device => "agent",
        SyncScope::System => "",
        SyncScope::Unit => unreachable!("a unit fence is dropped at expansion"),
    };
    format!("__builtin_amdgcn_fence({order}, \"{scope}\");\n")
});

// Mask 0: the backend's schedulers move no instruction across it.
hip_op!(ScheduleBarrierOp, |_, _| {
    "__builtin_amdgcn_sched_barrier(0);\n".into()
});

// The plane barrier with its fence over every address space, global included.
hip_op!(SyncPlaneStorageOp, |_, _| {
    "
__builtin_amdgcn_fence(__ATOMIC_ACQ_REL, \"wavefront\");
__builtin_amdgcn_wave_barrier();\n"
        .into()
});

// The permute reads its first word as the high one.
hip_op_with_out!(BytePermuteOp, |op, ctx| {
    let low = op.low(ctx).name(ctx);
    let high = op.high(ctx).name(ctx);
    let selectors = op.selectors(ctx).name(ctx);
    format!("__builtin_amdgcn_perm({high}, {low}, {selectors})")
});

hip_op_with_out!(Dp4aOp, |op, ctx| {
    let a = op.a(ctx).name(ctx);
    let b = op.b(ctx).name(ctx);
    let c = op.c(ctx).name(ctx);
    format!("__builtin_amdgcn_sdot4({a}, {b}, {c}, false)")
});

#[op_interface_impl]
impl LowerOp<Hip> for Dp4aOp {
    fn should_lower(&self, ctx: &Context) -> bool {
        !ctx.aux_ty::<CompilationOptions>().supports_features.dp4a
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        vec![expand_dp4a_polyfill(
            scope,
            self.a(ctx),
            self.b(ctx),
            self.c(ctx),
        )]
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        shared::{CompilationOptions, CppCompiler, CppSupportedFeatures},
        target::Hip,
    };
    use alloc::{string::ToString, sync::Arc};
    use cubecl_core::{
        self as cubecl,
        ir::{
            AddressType, DeviceIdentity, HardwareProperties, MemoryDeviceProperties,
            TargetProperties, VectorSize, features::Features, settings::KernelSettings,
        },
        prelude::*,
    };
    use cubecl_runtime::{compiler::Compiler, kernel::CubeKernel};

    #[cube(launch)]
    fn packed_dot_products(a: &[i32], b: &[i32], sums: &mut [i32]) {
        let unit = UNIT_POS as usize;
        sums[unit] = dp4a(a[unit], b[unit], sums[unit]);
    }

    fn properties() -> Arc<DeviceProperties> {
        Arc::new(DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            HardwareProperties {
                load_width: 128,
                vector_register_count: None,
                max_unit_register_count: None,
                plane_size_min: 64,
                plane_size_max: 64,
                max_bindings: 32,
                max_shared_memory_size: 65536,
                max_cube_count: (u32::MAX, u16::MAX as u32, u16::MAX as u32),
                max_units_per_cube: 1024,
                max_cube_dim: (1024, 1024, 1024),
                num_streaming_multiprocessors: None,
                num_tensor_cores: None,
                min_tensor_cores_dim: None,
                num_cpu_cores: None,
                num_cpu_physical_cores: None,
                last_level_cache_size: None,
                max_vector_size: VectorSize::MAX,
                cube_mma_reserved_shared_memory: 0,
            },
            cubecl_core::profile::TimingMethod::Device,
            DeviceIdentity {
                name: "offline".to_string(),
                fingerprint: "offline".to_string(),
                physical: None,
            },
        ))
    }

    fn packed_dot_product_kernel() -> impl CubeKernel {
        let settings = KernelSettings::new(
            *CubeDim::new_1d(64),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        packed_dot_products::PackedDotProducts::new(
            settings,
            properties(),
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
            BufferCompilationArg { inplace: None },
        )
    }

    #[test]
    fn a_packed_dot_product_is_an_sdot4_when_the_part_has_it() {
        let with_dp4a = CompilationOptions {
            supports_features: CppSupportedFeatures {
                dp4a: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let source = CppCompiler::<Hip>::default()
            .compile(packed_dot_product_kernel().define(), &with_dp4a)
            .unwrap()
            .to_string();
        assert!(
            source.contains("__builtin_amdgcn_sdot4(") && source.contains(", false)"),
            "{source}"
        );

        let without_dp4a = CompilationOptions::default();
        let source = CppCompiler::<Hip>::default()
            .compile(packed_dot_product_kernel().define(), &without_dp4a)
            .unwrap()
            .to_string();
        assert!(!source.contains("__builtin_amdgcn_sdot4"), "{source}");
    }
}
