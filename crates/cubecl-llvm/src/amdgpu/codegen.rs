//! AMDGPU code generation.

use crate::{
    amdgpu::{
        device_libs::{DeviceLibs, link_device_libs},
        lld::LldLinker,
        ocml::Ocml,
        printf::lower_printf_to_hostcall,
    },
    prelude::{BufferIOAttr, Context, ModuleOp},
    shared::{
        AmdGpuModule,
        buffer_params::{AtomicReads, annotate_buffer_params},
        debug_info::{check_debug_info, convert_module},
        llvm_module::{EmitOptions, EntryFunction, LlvmModule},
        math_library::redirect_intrinsics,
        target_machine::{TargetMachine, TargetSpec},
    },
};
use cubecl_common::bytes::Bytes;
use cubecl_core::{
    codegen::KernelDump,
    ir::{amd::GfxArch, settings::Dim3},
};
use cubecl_runtime::config::compilation::OptimizationLevel;
use llvm_sys::{
    LLVMAtomicRMWBinOp, LLVMDiagnosticHandler, LLVMDiagnosticSeverity,
    core::{
        LLVMContextGetDiagnosticContext, LLVMContextGetDiagnosticHandler,
        LLVMContextSetDiagnosticHandler, LLVMDisposeMessage, LLVMGetDiagInfoDescription,
        LLVMGetDiagInfoSeverity, LLVMGetModuleContext,
    },
    prelude::{LLVMContextRef, LLVMDiagnosticInfoRef},
    target_machine::{LLVMCodeGenFileType, LLVMCodeModel, LLVMRelocMode},
};
use pliron_llvm::{attributes::set_data_layout, llvm_sys::core::LLVMContext};
use std::{
    ffi::{CStr, CString, c_void},
    sync::Once,
};

const TRIPLE: &CStr = c"amdgcn-amd-amdhsa";

const DATA_LAYOUT: &str = "A5";

/// HSA code object version.
const CODE_OBJECT_VERSION: u32 = 500;

const AMDGPU_KERNEL_CC: u32 = 91;

/// Wave32 feature for RDNA devices.
const WAVE32: &str = "+wavefrontsize32";

static INIT_AMDGPU: Once = Once::new();

fn init_amdgpu() {
    INIT_AMDGPU.call_once(|| unsafe {
        llvm_sys::target::LLVMInitializeAMDGPUTargetInfo();
        llvm_sys::target::LLVMInitializeAMDGPUTarget();
        llvm_sys::target::LLVMInitializeAMDGPUTargetMC();
        llvm_sys::target::LLVMInitializeAMDGPUAsmPrinter();
    });
}

fn features_for(arch: &GfxArch) -> &'static str {
    if arch.plane_dim() == Some(32) {
        WAVE32
    } else {
        ""
    }
}

/// Kernel entry point requirements.
pub struct AmdGpuEntry {
    /// Units per cube along each axis.
    pub cube_dim: Dim3,
    /// Shared memory required per launch, in bytes.
    pub shared_memory_size: usize,
    /// Buffer access modes in binding order.
    pub io: Vec<BufferIOAttr>,
    /// The global buffers the kernel's atomics read.
    pub atomic_reads: AtomicReads,
    /// The bindings of buffers in memory shared with peers.
    pub peers: Vec<usize>,
}

/// Emits loadable AMDGPU code objects from lowered pliron modules.
pub struct AmdGpuEmitter;

impl AmdGpuEmitter {
    /// Converts `module` to LLVM IR, optimizes it, compiles it for `arch`, and links a code object.
    ///
    /// # Errors
    /// When conversion, finalization, optimization, code generation, or linking fails.
    pub fn emit(
        &self,
        ctx: &Context,
        module: ModuleOp,
        entrypoint: &str,
        arch: &GfxArch,
        entry: AmdGpuEntry,
        options: EmitOptions,
    ) -> Result<AmdGpuModule, String> {
        let llvm_ctx = LLVMContext::default();

        set_data_layout(ctx, module, DATA_LAYOUT.to_string());
        let converted = convert_module(ctx, &llvm_ctx, module, options.debug_info, true)
            .map_err(|err| err.to_string())?;

        let module = LlvmModule::from_pliron(llvm_ctx, converted)?;
        check_debug_info(&module, entrypoint, options.debug_info);
        finalize(&module, entrypoint, arch, &entry)?;
        let dump = KernelDump::new(entrypoint);
        let ir = module.print_if_needed(options.keep_ir, &dump);
        let (object, asm) = compile(module, arch, options.opt_level, Assembly::wanted(&dump))?;

        dump_optional(&dump, "amdgpu.ll", ir.as_deref());
        dump_optional(&dump, "amdgpu.s", asm.as_deref());

        let code_object = Bytes::from_bytes_vec(LldLinker.link(&object, entrypoint)?);

        Ok(AmdGpuModule {
            code_object,
            entrypoint: entrypoint.to_string(),
            ir,
            asm,
            shared_memory_size: entry.shared_memory_size,
            io: entry.io,
        })
    }
}

fn dump_optional(dump: &KernelDump, name: &str, text: Option<&str>) {
    if let Some(text) = text {
        dump.write(name, || text);
    }
}

/// Whether a compile also emits the assembly, which only a debugging dump reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Assembly {
    Keep,
    Skip,
}

impl Assembly {
    /// `Keep` when the kernel is dumped.
    fn wanted(dump: &KernelDump) -> Self {
        if dump.is_enabled() {
            Assembly::Keep
        } else {
            Assembly::Skip
        }
    }
}

/// The metadata pointer `KernargArgs` appends after the buffers.
const METADATA_PARAMS: u32 = 1;

/// Stamps the target, the code object version and the entry point's calling convention and
/// attributes on `module`.
fn finalize(
    module: &LlvmModule,
    entrypoint: &str,
    arch: &GfxArch,
    entry: &AmdGpuEntry,
) -> Result<(), String> {
    let cube_dim = entry.cube_dim;
    // `reqd_work_group_size` fixes the size, and LLVM's verifier requires the flat range to be
    // exactly its product.
    let units = cube_dim.num_elems();
    let flat_work_group_size = format!("{units},{units}");
    let mut attributes = vec![
        ("target-cpu", arch.name()),
        ("amdgpu-flat-work-group-size", &flat_work_group_size),
        // Every launch is a whole number of cubes.
        ("uniform-work-group-size", "true"),
    ];
    let features = features_for(arch);
    if !features.is_empty() {
        attributes.push(("target-features", features));
    }
    // Eight waves per EU, the coexecutive scheduler and no post-RA scheduler improved the measured
    // 512-thread GEMM on gfx1012; keep all three scoped here.
    if arch.name() == "gfx1012" && units == 512 {
        attributes.push(("amdgpu-waves-per-eu", "8,8"));
        attributes.push(("amdgpu-sched-strategy", "coexec"));
        attributes.push(("amdgpu-post-sched-strategy", "nop"));
    }

    module.set_triple(TRIPLE);
    let entry_fn = module.entry_point(entrypoint)?;
    entry_fn.set_calling_convention(AMDGPU_KERNEL_CC);
    entry_fn.add_attributes(&attributes);
    require_work_group_size(&entry_fn, cube_dim);
    // AMDGPU has no tensor maps.
    annotate_buffer_params(
        &entry_fn,
        &entry.io,
        &entry.atomic_reads,
        &entry.peers,
        &[],
        METADATA_PARAMS,
    );
    mark_atomics_device_local(&entry_fn);
    module.add_module_flag("amdhsa_code_object_version", CODE_OBJECT_VERSION);
    Ok(())
}

/// The cube dimensions are fixed when a kernel compiles, so the work-item ids are bounded by
/// them exactly: an axis of one unit is always zero, and the backend then neither unpacks its
/// id nor adds it into a position.
fn require_work_group_size(entry: &EntryFunction<'_>, cube_dim: Dim3) {
    entry.set_metadata(
        "reqd_work_group_size",
        &[cube_dim.x, cube_dim.y, cube_dim.z],
    );
}

/// What every atomic here may assume about the memory it touches, as the metadata the AMDGPU
/// backend reads.
///
/// Kernel buffers are device allocations: coarse-grained, and another device's memory only
/// when a kernel binds a buffer a peer shared, so no device-scope atomic has to stay correct
/// against a concurrent host or peer access. Without saying so, the backend expands float
/// atomics to CAS loops on the parts whose native instruction is not coherent for fine-grained
/// memory (RDNA3, CDNA2). An atomic on a `Peer` buffer synchronizes at system scope, which is how
/// one reaching another device's memory is told apart, so it makes no such promise. An f32 add
/// also ignores the
/// denormal mode, where the native instruction flushes, which is the trade NVRTC's
/// `atomicAdd(float*)` makes and the NVPTX target makes too.
const DEVICE_LOCAL_ATOMIC: [&str; 2] = ["amdgpu.no.fine.grained.memory", "amdgpu.no.remote.memory"];
const DENORMAL_AGNOSTIC_ATOMIC: &str = "amdgpu.ignore.denormal.mode";

fn mark_atomics_device_local(entry: &EntryFunction<'_>) {
    for inst in entry.instructions() {
        let Some(op) = inst.atomic_rmw_op() else {
            continue;
        };
        if !inst.is_system_scope() {
            for kind in DEVICE_LOCAL_ATOMIC {
                entry.set_flag_metadata(&inst, kind);
            }
        }
        if op == LLVMAtomicRMWBinOp::LLVMAtomicRMWBinOpFAdd {
            entry.set_flag_metadata(&inst, DENORMAL_AGNOSTIC_ATOMIC);
        }
    }
}

/// The part of LLVM's diagnostic that the gfx1012 `coexec` opt-in intentionally triggers.
/// Different LLVM revisions list different supported architectures after `gfx1250`.
const COEXEC_UNSUPPORTED_WARNING: &str =
    "'amdgpu-sched-strategy'='coexec' is only supported for gfx1250";

struct CoExecDiagnosticFilter {
    previous: LLVMDiagnosticHandler,
    context: *mut c_void,
}

fn is_coexec_unsupported_warning(severity: LLVMDiagnosticSeverity, description: &str) -> bool {
    severity == LLVMDiagnosticSeverity::LLVMDSWarning
        && description.contains(COEXEC_UNSUPPORTED_WARNING)
}

extern "C" fn filter_coexec_warning(info: LLVMDiagnosticInfoRef, context: *mut c_void) {
    // SAFETY: `context` points at the live `CoExecDiagnosticFilter` installed below.
    let filter = unsafe { &*(context as *const CoExecDiagnosticFilter) };
    let severity = unsafe { LLVMGetDiagInfoSeverity(info) };
    // SAFETY: `info` is a diagnostic owned by LLVM for this callback, and the description is
    // released with `LLVMDisposeMessage`.
    let description = unsafe {
        let raw = LLVMGetDiagInfoDescription(info);
        let description = CStr::from_ptr(raw).to_string_lossy().into_owned();
        LLVMDisposeMessage(raw);
        description
    };
    if is_coexec_unsupported_warning(severity, &description) {
        return;
    }
    if let Some(previous) = filter.previous {
        previous(info, filter.context);
        return;
    }
    let prefix = match severity {
        LLVMDiagnosticSeverity::LLVMDSWarning => "warning",
        LLVMDiagnosticSeverity::LLVMDSNote => "note",
        LLVMDiagnosticSeverity::LLVMDSError => "error",
        // The default handler drops pass remarks unless the context enables them, which the C
        // API does not expose; keep remarks quiet as they are on the unmodified path.
        LLVMDiagnosticSeverity::LLVMDSRemark => return,
    };
    eprintln!("{prefix}: {description}");
}

/// Suppresses the "coexec is only supported for ..." warning LLVM emits on gfx1012 while
/// keeping every other diagnostic on the context's previous handler.
struct CoExecWarningFilter {
    ctx: LLVMContextRef,
    previous: LLVMDiagnosticHandler,
    previous_context: *mut c_void,
    _filter: Box<CoExecDiagnosticFilter>,
}

impl CoExecWarningFilter {
    /// # Safety
    /// `ctx` must be a live LLVM context.
    unsafe fn install(ctx: LLVMContextRef) -> Self {
        // SAFETY: `ctx` is live, and its previous handler and context are restored in `drop`.
        let previous = unsafe { LLVMContextGetDiagnosticHandler(ctx) };
        let previous_context = unsafe { LLVMContextGetDiagnosticContext(ctx) };
        let filter = Box::new(CoExecDiagnosticFilter {
            previous,
            context: previous_context,
        });
        // SAFETY: `filter` stays alive in the returned guard and outlives the installed callback.
        unsafe {
            LLVMContextSetDiagnosticHandler(
                ctx,
                Some(filter_coexec_warning),
                &*filter as *const CoExecDiagnosticFilter as *mut c_void,
            );
        }
        Self {
            ctx,
            previous,
            previous_context,
            _filter: filter,
        }
    }
}

impl Drop for CoExecWarningFilter {
    fn drop(&mut self) {
        // SAFETY: `self.ctx` is still live while the guard is held.
        unsafe {
            LLVMContextSetDiagnosticHandler(self.ctx, self.previous, self.previous_context);
        }
    }
}

/// Installs the coexec warning filter only for the target that opts into it.
///
/// # Safety
/// `ctx` must be a live LLVM context.
unsafe fn filter_coexec_warning_for(
    arch: &GfxArch,
    ctx: LLVMContextRef,
) -> Option<CoExecWarningFilter> {
    (arch.name() == "gfx1012").then(|| unsafe { CoExecWarningFilter::install(ctx) })
}

/// The relocatable object `module` compiles to, and its assembly when `assembly` keeps it.
fn compile(
    module: LlvmModule,
    arch: &GfxArch,
    opt_level: OptimizationLevel,
    assembly: Assembly,
) -> Result<(Vec<u8>, Option<String>), String> {
    init_amdgpu();

    let features =
        CString::new(features_for(arch)).expect("static feature string should have no NUL");
    // AMD code objects require position-independent code.
    let machine = TargetMachine::new(&TargetSpec {
        triple: TRIPLE,
        cpu: arch.name(),
        features: &features,
        reloc: LLVMRelocMode::LLVMRelocPIC,
        code_model: LLVMCodeModel::LLVMCodeModelDefault,
        opt_level,
    })?;
    machine.set_data_layout(&module);

    // SAFETY: the module is live, stamped with the AMDGPU triple and layout.
    unsafe { lower_to_device_libs(module.raw(), arch)? };
    module.optimize(opt_level, &machine)?;

    // SAFETY: the module's context is live for the duration of the compile.
    let _filter = unsafe { filter_coexec_warning_for(arch, LLVMGetModuleContext(module.raw())) };

    // Emission consumes a module, so the assembly comes from a copy.
    let asm = if assembly == Assembly::Keep {
        Some(emit_assembly(&module, &machine, arch)?)
    } else {
        None
    };
    let object = machine.emit(module, LLVMCodeGenFileType::LLVMObjectFile)?;
    Ok((object, asm))
}

fn emit_assembly(
    module: &LlvmModule,
    machine: &TargetMachine,
    arch: &GfxArch,
) -> Result<String, String> {
    let copy = LlvmModule::new(&module.print())?;
    // SAFETY: the copy owns its context for the duration of the emission.
    let _filter = unsafe { filter_coexec_warning_for(arch, LLVMGetModuleContext(copy.raw())) };
    let bytes = machine.emit(copy, LLVMCodeGenFileType::LLVMAssemblyFile)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// The object and assembly the finalized IR `ir` compiles to, for the tests that start from IR
/// rather than from a kernel, in this module and in `amdgpu::offline_tests`.
#[cfg(test)]
pub fn compile_to_object(
    ir: &str,
    arch: &GfxArch,
    assembly: Assembly,
) -> Result<(Vec<u8>, Option<String>), String> {
    compile(LlvmModule::new(ir)?, arch, OptimizationLevel::O3, assembly)
}

/// # Safety
/// `module` must be a live LLVM module.
unsafe fn lower_to_device_libs(
    module: llvm_sys::prelude::LLVMModuleRef,
    arch: &GfxArch,
) -> Result<(), String> {
    unsafe {
        let needs = DeviceLibs {
            math: redirect_intrinsics(module, &Ocml)?,
            printf: lower_printf_to_hostcall(module),
        };

        if needs.any() {
            link_device_libs(module, arch, needs, CODE_OBJECT_VERSION)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_rdna_parts_ask_for_wave32() {
        for name in ["gfx1201", "gfx1100", "gfx1030"] {
            assert_eq!(features_for(&GfxArch::parse(name)), WAVE32, "{name}");
        }
        for name in ["gfx90a", "gfx942", "gfx908"] {
            assert_eq!(features_for(&GfxArch::parse(name)), "", "{name}");
        }
    }

    #[test]
    fn finalize_sets_triple_callconv_and_arch() {
        let ir = r#"
define void @k(ptr addrspace(1) %out) {
entry:
  store i32 7, ptr addrspace(1) %out, align 4
  ret void
}
"#;
        let finalized = finalize_ir(
            ir,
            "k",
            &GfxArch::parse("gfx1201"),
            Dim3::new_1d(64),
            &[],
            AtomicReads::None,
        )
        .unwrap();
        assert!(
            finalized.contains(r#"target triple = "amdgcn-amd-amdhsa""#),
            "{finalized}"
        );
        assert!(finalized.contains("amdgpu_kernel"), "{finalized}");
        assert!(
            finalized.contains(r#""target-cpu"="gfx1201""#),
            "{finalized}"
        );
        assert!(
            finalized.contains("amdhsa_code_object_version"),
            "{finalized}"
        );
        // `reqd_work_group_size` fixes the size, so the flat range is exactly its product.
        assert!(
            finalized.contains(r#""amdgpu-flat-work-group-size"="64,64""#),
            "{finalized}"
        );
    }

    #[test]
    fn gfx1012_512_thread_entry_requests_eight_waves_and_coexec() {
        let ir = r#"
define void @k() {
entry:
  ret void
}
"#;
        let arch = GfxArch::parse("gfx1012");
        let with_hint =
            finalize_ir(ir, "k", &arch, Dim3::new_1d(512), &[], AtomicReads::None).unwrap();
        for expected in [
            r#""amdgpu-waves-per-eu"="8,8""#,
            r#""amdgpu-sched-strategy"="coexec""#,
            r#""amdgpu-post-sched-strategy"="nop""#,
        ] {
            assert!(
                with_hint.contains(expected),
                "missing {expected}: {with_hint}"
            );
        }

        let other_arch = finalize_ir(
            ir,
            "k",
            &GfxArch::parse("gfx1030"),
            Dim3::new_1d(512),
            &[],
            AtomicReads::None,
        )
        .unwrap();
        for attr in [
            "amdgpu-waves-per-eu",
            "amdgpu-sched-strategy",
            "amdgpu-post-sched-strategy",
        ] {
            assert!(
                !other_arch.contains(attr),
                "unexpected {attr}: {other_arch}"
            );
        }

        let smaller =
            finalize_ir(ir, "k", &arch, Dim3::new_1d(256), &[], AtomicReads::None).unwrap();
        for attr in [
            "amdgpu-waves-per-eu",
            "amdgpu-sched-strategy",
            "amdgpu-post-sched-strategy",
        ] {
            assert!(!smaller.contains(attr), "unexpected {attr}: {smaller}");
        }
    }

    #[test]
    fn only_the_unsupported_gfx1012_coexec_warning_is_filtered() {
        for warning in [
            "warning: <unknown>:0:0: in function k: 'amdgpu-sched-strategy'='coexec' is only supported for gfx1250",
            "warning: <unknown>:0:0: in function k: 'amdgpu-sched-strategy'='coexec' is only supported for gfx1250/gfx950/gfx942",
        ] {
            assert!(is_coexec_unsupported_warning(
                LLVMDiagnosticSeverity::LLVMDSWarning,
                warning
            ));
            assert!(!is_coexec_unsupported_warning(
                LLVMDiagnosticSeverity::LLVMDSError,
                warning
            ));
        }
        assert!(!is_coexec_unsupported_warning(
            LLVMDiagnosticSeverity::LLVMDSWarning,
            "warning: <unknown>:0:0: in function k: something else"
        ));
    }

    #[test]
    fn shared_memory_becomes_lds() {
        let ir = r#"
@cube_shared = external addrspace(3) global [0 x i8], align 16
declare void @llvm.amdgcn.s.barrier()
define void @k(ptr addrspace(1) %out, i32 %tid) {
entry:
  %slice = getelementptr i8, ptr addrspace(3) @cube_shared, i32 64
  %flat = addrspacecast ptr addrspace(3) %slice to ptr
  %idx = getelementptr float, ptr %flat, i32 %tid
  store float 1.0, ptr %idx, align 4
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %v = load float, ptr %idx, align 4
  store float %v, ptr addrspace(1) %out
  ret void
}
"#;
        let finalized = finalize_ir(
            ir,
            "k",
            &GfxArch::parse("gfx1201"),
            Dim3::new_1d(64),
            &[],
            AtomicReads::None,
        )
        .unwrap();
        let (object, asm) =
            compile_to_object(&finalized, &GfxArch::parse("gfx1201"), Assembly::Keep).unwrap();
        assert_eq!(&object[..4], b"\x7fELF");

        let asm = asm.unwrap();
        assert!(
            asm.contains("ds_store"),
            "the write should reach LDS:\n{asm}"
        );
        assert!(asm.contains("ds_load"), "the read should reach LDS:\n{asm}");
        assert!(
            !asm.contains("flat_store") && !asm.contains("flat_load"),
            "the generic pointers should be inferred away:\n{asm}"
        );
        assert!(asm.contains("s_barrier"), "the cube barrier:\n{asm}");

        assert!(
            asm.contains(".group_segment_fixed_size: 0"),
            "the block should be sized at launch, not baked in:\n{asm}"
        );

        LldLinker.link(&object, "k").unwrap();
    }

    #[test]
    fn wmma_reaches_the_code_object() {
        for (name, ab) in [("gfx1201", "<8 x half>"), ("gfx1100", "<16 x half>")] {
            let arch = GfxArch::parse(name);
            let width = if ab.starts_with("<8") {
                "v8f16"
            } else {
                "v16f16"
            };
            let ir = format!(
                r#"
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.{width}({ab}, {ab}, <8 x float>)
define void @k(ptr addrspace(1) %out, {ab} %a, {ab} %b, <8 x float> %c) {{
entry:
  %d = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.{width}({ab} %a, {ab} %b, <8 x float> %c)
  store <8 x float> %d, ptr addrspace(1) %out
  ret void
}}
"#
            );
            let finalized =
                finalize_ir(&ir, "k", &arch, Dim3::new_1d(32), &[], AtomicReads::None).unwrap();
            let (object, asm) = compile_to_object(&finalized, &arch, Assembly::Keep).unwrap();
            assert_eq!(&object[..4], b"\x7fELF");

            let asm = asm.unwrap();
            assert!(
                asm.contains("v_wmma_f32_16x16x16_f16"),
                "{name} should reach the matrix instruction:\n{asm}"
            );

            LldLinker.link(&object, "k").unwrap();
        }
    }

    #[test]
    fn a_uniform_metadata_read_stays_scalar_across_stores() {
        // The bound is read on every iteration, after a store through another buffer: only
        // knowing the two do not alias lets it be hoisted and loaded once, into an SGPR.
        let ir = r#"
define void @k(ptr addrspace(1) %out, ptr addrspace(1) %info) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %len = load i32, ptr addrspace(1) %info, align 4
  %slot = getelementptr inbounds nuw i32, ptr addrspace(1) %out, i32 %i
  store i32 %i, ptr addrspace(1) %slot, align 4
  %next = add nuw i32 %i, 1
  %more = icmp ult i32 %next, %len
  br i1 %more, label %loop, label %exit
exit:
  ret void
}
"#;
        let arch = GfxArch::parse("gfx1201");
        let finalized = finalize_ir(
            ir,
            "k",
            &arch,
            Dim3::new_1d(64),
            &[BufferIOAttr::WriteOnly],
            AtomicReads::None,
        )
        .unwrap();
        assert!(finalized.contains("noalias"), "{finalized}");
        assert!(
            finalized.contains("readonly"),
            "the metadata is read-only:\n{finalized}"
        );

        let (_, asm) = compile_to_object(&finalized, &arch, Assembly::Keep).unwrap();
        let asm = asm.unwrap();
        assert!(
            asm.contains("s_load_b32"),
            "the bound is a scalar load:\n{asm}"
        );
        assert!(
            !asm.contains("global_load"),
            "the bound is not reloaded per iteration:\n{asm}"
        );
    }

    #[test]
    fn a_read_after_an_atomic_handoff_is_not_scalar() {
        // Another cube writes `carry`, then hands the turn on through `turns`: the read after the
        // acquire must reach memory, where a scalar load is served from a cache it does not
        // invalidate. `weights`, which no cube writes, keeps its promises.
        let ir = r#"
define void @k(ptr addrspace(1) %turns, ptr addrspace(1) %carry, ptr addrspace(1) %weights, ptr addrspace(1) %out, ptr addrspace(1) %metadata) {
entry:
  br label %spin
spin:
  %turn = load atomic i32, ptr addrspace(1) %turns syncscope("agent") monotonic, align 4
  %ready = icmp eq i32 %turn, 1
  br i1 %ready, label %taken, label %spin
taken:
  fence syncscope("agent") acquire
  %carried = load float, ptr addrspace(1) %carry, align 4
  %weight = load float, ptr addrspace(1) %weights, align 4
  %sum = fadd float %carried, %weight
  store float %sum, ptr addrspace(1) %carry, align 4
  store float %sum, ptr addrspace(1) %out, align 4
  ret void
}
"#;
        let arch = GfxArch::parse("gfx1151");
        let io = [
            BufferIOAttr::ReadWrite,
            BufferIOAttr::ReadWrite,
            BufferIOAttr::ReadOnly,
            BufferIOAttr::WriteOnly,
        ];
        // The atomic load of `turns`, read off the cube dialect.
        let reads = AtomicReads::Bindings(vec![0]);
        let finalized = finalize_ir(ir, "k", &arch, Dim3::new_1d(64), &io, reads).unwrap();
        let signature = finalized
            .lines()
            .find(|line| line.starts_with("define"))
            .unwrap();
        for written in ["%turns", "%carry", "%out"] {
            assert!(
                signature.contains(&format!("ptr addrspace(1) {written}")),
                "{written} is written by some cube within the launch, so it is promised nothing:\n{signature}"
            );
        }
        assert!(
            signature.contains("noalias readonly %weights"),
            "no cube writes the weights:\n{signature}"
        );

        let (_, asm) = compile_to_object(&finalized, &arch, Assembly::Keep).unwrap();
        let asm = asm.unwrap();
        let scalar_loads = asm.matches("s_load_b32").count();
        assert_eq!(
            scalar_loads, 1,
            "the weight alone is a scalar load, the carry is not:\n{asm}"
        );
    }

    #[test]
    fn a_read_after_a_storage_barrier_handoff_is_not_scalar() {
        // The first unit writes `slots`, the cube meets at a storage barrier, then every unit
        // reads the one address back: the read must reach memory after the barrier, where a
        // scalar load of a buffer promised to nobody else is hoisted above it. `weights`, which
        // no unit writes, keeps its promises.
        let ir = r#"
declare i32 @llvm.amdgcn.workitem.id.x()
declare void @llvm.amdgcn.s.barrier()

define void @k(ptr addrspace(1) %slots, ptr addrspace(1) %weights, ptr addrspace(1) %out, ptr addrspace(1) %metadata) {
entry:
  %unit = call i32 @llvm.amdgcn.workitem.id.x()
  %first = icmp eq i32 %unit, 0
  br i1 %first, label %write, label %meet
write:
  store float 3.0, ptr addrspace(1) %slots, align 4
  br label %meet
meet:
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %slot = load float, ptr addrspace(1) %slots, align 4
  %weight = load float, ptr addrspace(1) %weights, align 4
  %sum = fadd float %slot, %weight
  %at = getelementptr float, ptr addrspace(1) %out, i32 %unit
  store float %sum, ptr addrspace(1) %at, align 4
  ret void
}
"#;
        let arch = GfxArch::parse("gfx1201");
        let io = [
            BufferIOAttr::ReadWrite,
            BufferIOAttr::ReadOnly,
            BufferIOAttr::WriteOnly,
        ];
        let finalized =
            finalize_ir(ir, "k", &arch, Dim3::new_1d(64), &io, AtomicReads::None).unwrap();
        let signature = finalized
            .lines()
            .find(|line| line.starts_with("define"))
            .unwrap();
        for written in ["%slots", "%out"] {
            assert!(
                signature.contains(&format!("ptr addrspace(1) {written}")),
                "{written} is written by a unit within the launch, so it is promised nothing:\n{signature}"
            );
        }
        assert!(
            signature.contains("noalias readonly %weights"),
            "no unit writes the weights:\n{signature}"
        );

        let (_, asm) = compile_to_object(&finalized, &arch, Assembly::Keep).unwrap();
        let asm = asm.unwrap();
        let scalar_loads = asm.matches("s_load_b32").count();
        assert_eq!(
            scalar_loads, 1,
            "the weight alone is a scalar load, the slot is not:\n{asm}"
        );
    }

    #[test]
    fn a_float_atomic_add_is_the_native_instruction() {
        let ir = r#"
define void @k(ptr addrspace(1) %p, float %v, ptr addrspace(1) %o) {
entry:
  %r = atomicrmw fadd ptr addrspace(1) %p, float %v syncscope("agent") monotonic, align 4
  store float %r, ptr addrspace(1) %o
  ret void
}
"#;
        // RDNA3 and CDNA2 are the parts that fall back to a CAS loop without the metadata.
        for name in ["gfx1100", "gfx90a", "gfx1201", "gfx942"] {
            let arch = GfxArch::parse(name);
            let finalized =
                finalize_ir(ir, "k", &arch, Dim3::new_1d(64), &[], AtomicReads::None).unwrap();
            let (_, asm) = compile_to_object(&finalized, &arch, Assembly::Keep).unwrap();
            let asm = asm.unwrap();
            assert!(asm.contains("global_atomic_add_f32"), "{name}:\n{asm}");
            assert!(!asm.contains("cmpswap"), "{name} has no CAS loop:\n{asm}");
        }
    }

    #[test]
    fn emits_a_linked_shared_object() {
        let ir = r#"
define void @k(ptr addrspace(1) %out) {
entry:
  store i32 7, ptr addrspace(1) %out, align 4
  ret void
}
"#;
        let finalized = finalize_ir(
            ir,
            "k",
            &GfxArch::parse("gfx1201"),
            Dim3::new_1d(64),
            &[],
            AtomicReads::None,
        )
        .unwrap();
        let (object, asm) =
            compile_to_object(&finalized, &GfxArch::parse("gfx1201"), Assembly::Keep).unwrap();
        assert_eq!(&object[..4], b"\x7fELF");
        assert_eq!(
            u16::from_le_bytes([object[16], object[17]]),
            1,
            "codegen gives ET_REL"
        );
        assert_eq!(object[7], 64, "EI_OSABI is ELFOSABI_AMDGPU_HSA");
        assert_eq!(object[8], 3, "EI_ABIVERSION is code object v5");
        assert_eq!(
            u16::from_le_bytes([object[18], object[19]]),
            0xe0,
            "EM_AMDGPU"
        );
        assert_eq!(
            u32::from_le_bytes(object[48..52].try_into().unwrap()) & 0xff,
            0x4e,
            "e_flags names gfx1201"
        );
        assert!(
            asm.unwrap().contains("amdhsa.kernels"),
            "assembly should carry HSA metadata"
        );

        let code = LldLinker.link(&object, "k").unwrap();
        assert_eq!(&code[..4], b"\x7fELF");
        assert_eq!(
            u16::from_le_bytes([code[16], code[17]]),
            3,
            "lld must give ET_DYN"
        );
    }

    #[test]
    fn default_compile_omits_textual_ir() {
        use crate::{
            PlironCompiler, PlironOptions, shared::offline_kernels::scale_kernel,
            target::LlvmTarget,
        };
        use cubecl_core::{Compiler, ir::AddressType};
        use cubecl_runtime::kernel::CubeKernel;

        let arch = GfxArch::parse("gfx1201");
        let mut compiler = PlironCompiler {
            target: LlvmTarget::AmdGpu,
        };
        let options = PlironOptions {
            arch: Some(arch),
            ..Default::default()
        };
        let module = into_amdgpu(
            compiler
                .compile(scale_kernel(AddressType::U32).define(), &options)
                .unwrap(),
        );
        // A dump directory set for the run renders the IR for the dump.
        let dumped = cubecl_core::codegen::KernelDump::new(&module.entrypoint).is_enabled();
        assert_eq!(module.ir.is_some(), dumped);
        assert_eq!(&module.code_object[..4], b"\x7fELF");
    }

    #[test]
    fn keep_ir_retains_textual_ir() {
        use crate::{
            PlironCompiler, PlironOptions, shared::offline_kernels::scale_kernel,
            target::LlvmTarget,
        };
        use cubecl_core::{Compiler, ir::AddressType};
        use cubecl_runtime::kernel::CubeKernel;

        let arch = GfxArch::parse("gfx1201");
        let mut compiler = PlironCompiler {
            target: LlvmTarget::AmdGpu,
        };
        let options = PlironOptions {
            arch: Some(arch),
            keep_ir: true,
            ..Default::default()
        };
        let module = into_amdgpu(
            compiler
                .compile(scale_kernel(AddressType::U32).define(), &options)
                .unwrap(),
        );
        let ir = module.ir.as_deref().expect("keep_ir should retain IR");
        assert!(ir.contains("amdgpu_kernel"), "{ir}");
    }

    #[test]
    fn real_kernels_compile_at_lower_opt_levels() {
        use crate::{
            PlironCompiler, PlironOptions,
            shared::offline_kernels::{
                bf16_math_kernel, cube_meeting_kernel, scale_kernel, tile_product_kernel,
            },
            target::LlvmTarget,
        };
        use cubecl_core::{Compiler, ir::AddressType};
        use cubecl_runtime::kernel::CubeKernel;
        use half::f16;

        let arch = GfxArch::parse("gfx1201");
        for level in [
            OptimizationLevel::O0,
            OptimizationLevel::O1,
            OptimizationLevel::O2,
        ] {
            let mut compiler = PlironCompiler {
                target: LlvmTarget::AmdGpu,
            };
            let options = PlironOptions {
                arch: Some(arch.clone()),
                opt_level: level,
                ..Default::default()
            };
            for kernel in [
                scale_kernel(AddressType::U32).define(),
                cube_meeting_kernel().define(),
                bf16_math_kernel().define(),
                tile_product_kernel::<f16, f16, f16>((16, 16, 16)).define(),
            ] {
                let module = into_amdgpu(compiler.compile(kernel, &options).unwrap());
                assert_eq!(&module.code_object[..4], b"\x7fELF", "{level}");
                assert_eq!(
                    u16::from_le_bytes([module.code_object[16], module.code_object[17]]),
                    3,
                    "{level}: lld should give ET_DYN"
                );
            }
        }
    }

    fn into_amdgpu(artifact: crate::PlironArtifact) -> AmdGpuModule {
        match artifact {
            crate::PlironArtifact::AmdGpuCode(module) => module,
            #[allow(unreachable_patterns)]
            _ => unreachable!("the AMDGPU target produces a code object"),
        }
    }

    fn finalize_ir(
        ir: &str,
        entrypoint: &str,
        arch: &GfxArch,
        cube_dim: Dim3,
        io: &[BufferIOAttr],
        atomic_reads: AtomicReads,
    ) -> Result<String, String> {
        let module = LlvmModule::new(ir)?;
        let entry = AmdGpuEntry {
            cube_dim,
            shared_memory_size: 0,
            io: io.to_vec(),
            atomic_reads,
            peers: Vec::new(),
        };
        finalize(&module, entrypoint, arch, &entry)?;
        Ok(module.print())
    }
}
