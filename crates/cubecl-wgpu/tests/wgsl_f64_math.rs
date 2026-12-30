//! End-to-end verification of `f64` transcendental emulation on the WGSL compiler (#1446).

use cubecl_core::{
    self as cubecl, Compiler, WgpuCompilationOptions,
    ir::{AddressType, metadata::Info, settings::Dim3},
    prelude::*,
    runtime_tests::f64_math::{F64Function, test_f64_function},
};
use cubecl_server::{kernel::KernelDefinition, runtime::Runtime};
use cubecl_wgpu::{WgpuDevice, WgpuRuntime, WgslCompiler};

type WgslTestRuntime = WgpuRuntime<WgslCompiler>;

const ALL_FUNCTIONS: [F64Function; 16] = [
    F64Function::Sin,
    F64Function::Cos,
    F64Function::Tan,
    F64Function::Asin,
    F64Function::Acos,
    F64Function::Atan,
    F64Function::Atan2,
    F64Function::Sinh,
    F64Function::Cosh,
    F64Function::Tanh,
    F64Function::Asinh,
    F64Function::Acosh,
    F64Function::Atanh,
    F64Function::Exp,
    F64Function::Ln,
    F64Function::Powf,
];

#[cube]
fn exercise_all_f64_transcendentals(x: f64, y: f64) -> f64 {
    x.sin()
        + x.cos()
        + x.tan()
        + x.asin()
        + x.acos()
        + x.atan()
        + x.atan2(y)
        + x.sinh()
        + x.cosh()
        + x.tanh()
        + x.asinh()
        + x.acosh()
        + x.atanh()
        + x.exp()
        + x.exp2()
        + x.ln()
        + x.powf(y)
        + x.to_degrees()
        + x.to_radians()
}

#[test]
fn wgsl_f64_transcendentals_emit_no_builtin_transcendental_calls() {
    let settings = KernelSettings::new(Dim3::new_1d(64), ExecutionMode::Checked, AddressType::U32);
    let scope = Scope::root(settings.clone());
    let x = 0.25f64.into();
    let y = 1.5f64.into();
    let _ = exercise_all_f64_transcendentals::expand(&scope, x, y);
    let definition = KernelDefinition {
        body: scope,
        settings,
        info: Info::default(),
    };
    let options = WgpuCompilationOptions {
        supports_u64: true,
        ..Default::default()
    };
    let shader = WgslCompiler
        .compile(definition, &options)
        .expect("f64 transcendental kernel compiles to WGSL")
        .to_string();

    for forbidden in [
        "sin(", "cos(", "tan(", "asin(", "acos(", "atan(", "atan2(", "sinh(", "cosh(", "tanh(",
        "asinh(", "acosh(", "atanh(", "exp(", "exp2(", "log(", "pow(", "degrees(", "radians(",
    ] {
        assert!(
            !shader.contains(forbidden),
            "WGSL output for f64 must not emit builtin `{forbidden}` (Naga lowers 64-bit \
             transcendentals to invalid GLSL.std.450 instructions):\n{shader}"
        );
    }
}

#[test]
fn wgsl_emulates_every_f64_transcendental_within_ulp_bounds() {
    let client = WgslTestRuntime::client(&WgpuDevice::default());
    for function in ALL_FUNCTIONS {
        test_f64_function::<WgslTestRuntime>(&client, function, 1);
        test_f64_function::<WgslTestRuntime>(&client, function, 2);
    }
}
