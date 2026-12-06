#![cfg(feature = "nvptx")]

use cubecl_core as cubecl;
use cubecl_core::ir::nvidia::SmArch;
use cubecl_core::prelude::*;
use cubecl_core::runtime_tests::offline::offline_device_properties;
use cubecl_llvm::{PlironArtifact, PlironCompiler, PlironOptions, target::LlvmTarget};
use cubecl_runtime::{compiler::Compiler, kernel::CubeKernel};
use std::{ffi::CStr, sync::Arc};

#[cube(launch)]
fn floor_mod<const LANES: usize>(
    input: &[Vector<f32, Const<LANES>>],
    scalar: InputScalar,
    out: &mut [Vector<f32, Const<LANES>>],
) {
    out[0] = Vector::mod_floor(input[0], Vector::new(scalar.get::<f32>()));
}

fn kernel<const LANES: usize>() -> impl CubeKernel {
    floor_mod::FloorMod::<LANES>::new(
        KernelSettings::new(
            *CubeDim::new_1d(1),
            ExecutionMode::Unchecked,
            AddressType::U32,
        ),
        Arc::new(offline_device_properties(32)),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        InputScalarCompilationArg::new(ElemType::Float(cubecl::ir::FloatKind::F32)),
        BufferCompilationArg { inplace: None },
    )
}

/// Compiles through libdevice to PTX without requiring a CUDA GPU.
#[test]
#[ignore = "requires a CUDA toolkit containing nvvm/libdevice/libdevice.10.bc (CUDA_PATH)"]
fn cuda_f32_floor_mod_calls_libdevice_without_dividing() {
    for (kernel, lanes) in [(kernel::<1>().define(), 1), (kernel::<4>().define(), 4)] {
        let artifact = PlironCompiler {
            target: LlvmTarget::Nvptx,
        }
        .compile(
            kernel,
            &PlironOptions {
                sm_arch: Some(SmArch::new(80, false)),
                ..Default::default()
            },
        )
        .unwrap();
        let PlironArtifact::NvptxCode(module) = artifact else {
            panic!("expected PTX")
        };
        assert_eq!(
            module.ir.matches("call float @__nv_fmodf(").count(),
            lanes,
            "{}",
            module.ir
        );
        assert!(
            !module.ir.contains("fdiv ") && !module.ir.contains("frem "),
            "{}",
            module.ir
        );
        // SAFETY: NvptxModule stores NUL-terminated PTX.
        let ptx = unsafe { CStr::from_ptr(module.ptx.as_ptr()) }
            .to_str()
            .unwrap();
        assert!(ptx.contains(".target sm_80"), "{ptx}");
        assert!(
            !ptx.lines()
                .any(|line| line.contains(".extern") && line.contains("__nv_fmodf")),
            "libdevice must be linked: {ptx}"
        );
    }
}
