use cubecl_core::ir::{
    AddressSpace,
    attributes::BufferIOAttr,
    dialect::synchronization::{FenceOp, SyncOp, SyncScope},
    interfaces::{TypeExt, TypedExt},
    prelude::*,
    types::{
        AtomicType, PointerType,
        scalar::{
            BFloat16Type, Float4E2M1x2Type, Float8E4M3Type, Float8E5M2Type, Float8E8M0Type,
            Float16Type,
        },
    },
};

use crate::{
    shared::ty::{TypeExtCPP, TypeToCPP, UniformPointerType, find_global_io, ptr_constness},
    target::Metal,
};

/// Whether the Metal module being emitted performs device- or system-scope synchronization.
///
/// By default in MSL (Section 4.8, Memory Coherency), `device` address-space buffers have
/// threadgroup coherence only: stores are not guaranteed visible to other threadgroups even across
/// `atomic_thread_fence(..., thread_scope_device)`. When a kernel synchronizes at device or system
/// scope, read-write global buffers must carry `coherent(device)` so cross-threadgroup loads and
/// stores observe each other on all Apple Silicon GPUs.
#[derive(Default, Clone, Copy, Debug)]
pub struct MetalDeviceCoherence(pub bool);

/// Scan `module_op` for device- or system-scope synchronization and record the result in `ctx`.
pub fn detect_msl_device_coherence(ctx: &mut Context, module_op: Ptr<Operation>) {
    let mut needs_coherence = false;
    visit_all_ops_of_type::<SyncOp, _>(ctx, &mut needs_coherence, module_op, |ctx, flag, op| {
        if matches!(op.scope(ctx).0, SyncScope::Device | SyncScope::System) {
            *flag = true;
        }
    });
    if !needs_coherence {
        visit_all_ops_of_type::<FenceOp, _>(
            ctx,
            &mut needs_coherence,
            module_op,
            |ctx, flag, op| {
                if matches!(op.scope(ctx).0, SyncScope::Device | SyncScope::System) {
                    *flag = true;
                }
            },
        );
    }
    ctx.set_aux_ty(MetalDeviceCoherence(needs_coherence));
}

pub(crate) fn needs_device_coherence(ctx: &Context, idx: usize) -> bool {
    ctx.try_aux_ty::<MetalDeviceCoherence>()
        .is_some_and(|coherence| coherence.0)
        && find_global_io(ctx, idx) == BufferIOAttr::ReadWrite
}

/// Whether `value` is a pointer into a global buffer qualified with `coherent(device)`.
pub(crate) fn is_coherent_device_ptr(ctx: &Context, value: Value) -> bool {
    matches!(
        value.get_type(ctx).as_ptr(ctx).address_space,
        AddressSpace::Global(idx) if needs_device_coherence(ctx, idx)
    )
}

/// The MSL type string of `value` reinterpreted as a pointer to its scalar element,
/// preserving address space and `coherent(device)` qualification.
pub(crate) fn scalar_ptr_ty(ctx: &Context, value: Value) -> String {
    let PointerType {
        inner,
        address_space,
    } = value.get_type(ctx).as_ptr(ctx);
    PointerType::get(ctx, inner.scalar_ty(ctx), address_space)
        .to_handle()
        .to_cpp(ctx)
}

macro_rules! metal_ty {
    ($ty: ty, $impl: expr) => {
        #[type_interface_impl]
        impl TypeToCPP<Metal> for $ty {
            fn to_cpp(&self, ctx: &Context) -> String {
                $crate::shared::closure_inference_hack::<$ty, String>(self, ctx, $impl)
            }
        }
    };
}
pub(super) use metal_ty;

metal_ty!(Float16Type, |_, _| "half".into());
metal_ty!(BFloat16Type, |_, _| "bfloat".into());
metal_ty!(Float8E4M3Type, |_, _| "uint8_t".into());
metal_ty!(Float8E5M2Type, |_, _| "uint8_t".into());
metal_ty!(Float8E8M0Type, |_, _| "uint8_t".into());
metal_ty!(Float4E2M1x2Type, |_, _| "uint8_t".into());

metal_ty!(PointerType, |ty, ctx| format!(
    "{} {} {}*",
    ptr_space(ctx, ty.address_space),
    ty.inner.to_cpp(ctx),
    ptr_constness(ctx, ty.address_space),
));
metal_ty!(UniformPointerType, |ty, ctx| format!(
    "constant {} const*",
    ty.inner.to_cpp(ctx)
));

pub fn ptr_space(ctx: &Context, addr_space: AddressSpace) -> &'static str {
    match addr_space {
        AddressSpace::Global(idx) if needs_device_coherence(ctx, idx) => "coherent(device) device",
        AddressSpace::Global(_) => "device",
        AddressSpace::Shared => "threadgroup",
        AddressSpace::Local => "thread",
    }
}

metal_ty!(AtomicType, |ty, ctx| format!(
    "atomic<{}>",
    ty.inner.to_cpp(ctx)
));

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
        ir::{
            AddressType, TargetProperties,
            settings::{ExecutionMode, KernelSettings},
        },
        prelude::*,
        runtime_tests::offline::offline_device_properties,
    };
    use cubecl_runtime::kernel::CubeKernel;

    #[cube(launch)]
    fn device_sync_handoff(
        input: &[f32],
        partials: &mut [f32],
        counter: &[Atomic<u32>],
        out: &mut [f32],
    ) {
        if UNIT_POS == 0 {
            partials[CUBE_POS] = input[CUBE_POS];
        }
        sync_storage();
        let mut arrived = Shared::<u32>::new();
        if UNIT_POS == 0 {
            *arrived = counter[0].fetch_add(1u32);
        }
        sync_storage();
        if *arrived == (CUBE_COUNT - 1) as u32 && UNIT_POS == 0 {
            out[0] = partials[0] + partials[CUBE_POS];
        }
    }

    #[cube(launch)]
    fn cube_sync_only(input: &[f32], scratch: &mut [f32], out: &mut [f32]) {
        scratch[UNIT_POS as usize] = input[UNIT_POS as usize];
        sync_cube();
        out[UNIT_POS as usize] = scratch[UNIT_POS as usize];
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

    #[test]
    fn device_sync_qualifies_read_write_buffers_as_coherent_device() {
        let kernel = device_sync_handoff::DeviceSyncHandoff::new(
            kernel_settings(),
            metal_properties(),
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

        let signature = source
            .lines()
            .find(|line| line.contains("[[kernel]]"))
            .unwrap_or_else(|| panic!("expected kernel signature:\n{source}"));

        // Read-write buffers participating in cross-threadgroup hand-off get `coherent(device)`.
        assert!(
            signature.contains("coherent(device) device float * const"),
            "expected coherent(device) on read-write partials:\n{signature}"
        );
        assert!(
            signature.contains("coherent(device) device atomic<uint32_t> * const"),
            "expected coherent(device) on atomic arrival counter:\n{signature}"
        );
        // Read-only input and write-only output remain regular `device` buffers.
        assert!(
            signature.contains("device float const* const")
                && !signature.contains("coherent(device) device float const*"),
            "read-only input should remain plain device:\n{signature}"
        );
        assert_eq!(
            signature.matches("coherent(device) device").count(),
            2,
            "only the two read-write buffer parameters should carry coherent(device):\n{signature}"
        );
    }

    #[test]
    fn cube_sync_only_leaves_device_buffers_unqualified() {
        let kernel = cube_sync_only::CubeSyncOnly::new(
            kernel_settings(),
            metal_properties(),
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
            "kernels without device-scope sync should not emit coherent(device):\n{source}"
        );
    }
}
