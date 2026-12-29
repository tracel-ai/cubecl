#[cfg(feature = "amdgpu")]
use crate::amdgpu::{abi::AmdGpuLowering, matrix::set_matrix_core};
#[cfg(feature = "cpu")]
use crate::cpu::{
    abi::CpuLowering,
    jit::engine::{KernelRequirements, PlironEngine},
    shared_memory::SharedMemories,
    synchronization::uses_cube_barrier,
};
#[cfg(feature = "nvptx")]
use crate::nvptx::{
    abi::NvptxLowering,
    codegen::{MetadataParams, NvptxEntry},
    ptx_version::PtxVersion,
};
use crate::prelude::ContextExt;
use crate::shared::native_decode::NativeDecode;
#[cfg(feature = "cpu")]
use crate::shared::shared_memory::declares_shared_memory;
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
use crate::shared::{
    buffer_params::AtomicReads, plane::CtxPlaneDim, shared_memory::CtxSharedMemory,
};
use crate::{
    prelude::{
        AnalysisManager, Context, CtxTarget, FuncOp, LlvmTarget, ModuleOp, NestedOpsPass, Op,
        OpPass, Operation, Pass, Passes, Printable, Ptr, TargetLowering,
    },
    shared::{
        branch::SCFToLlvmCf,
        metadata::{CtxGridConstants, LowerEntryAbiPass},
        polyfill::LowerComplexOpPass,
        to_llvm::CubeToLLVMPass,
    },
};
#[cfg(feature = "cpu")]
use core::cell::RefCell;
use cubecl_common::backtrace::BackTrace;
#[cfg(feature = "amdgpu")]
use cubecl_common::bytes::Bytes;
#[cfg(feature = "amdgpu")]
use cubecl_core::ir::amd::GfxArch;
#[cfg(feature = "nvptx")]
use cubecl_core::ir::nvidia::SmArch;
use cubecl_core::{
    Compiler,
    codegen::KernelDump,
    ir::{
        dialect::scf::BranchToSCFPass,
        metadata::Info,
        rewrite::{CanonicalizePass, InheritLocationPass, LowerOpsPass, SimplifyOpsPass},
    },
    post_processing::{
        bf16::LowerWideBf16CastPass,
        bitwise::PromoteBitwisePass,
        checked_io::{CheckedIo, CheckedIoPass},
        half_math::PromoteHalfMathPass,
        minifloat::LowerMinifloatComparePass,
    },
    prelude::*,
};
use cubecl_opt::passes::{
    annotate_buffer_visibility::AnnotateGlobalVisibilityPass, inst_combine::InstCombinePass,
    mem2reg::Mem2RegPass, resolve_pending::ResolvePendingPass, sccp::SCCPPass,
    simple_cse::SimpleCSEPass, sroa::SROAPass, stack_move::RemoveStackMoves,
};
use cubecl_runtime::{
    compiler::CompilationError,
    config::compilation::{F16Evaluation, OptimizationLevel},
    kernel::BufferIOAttr,
};
use pliron::{
    operation::verify_operation,
    opts::{dce::DCEPass, simplify_cfg::SimplifyCFGPass},
};
use pliron_llvm::builtin_to_llvm::builtin_to_llvm_pass;
#[cfg(feature = "cpu")]
use std::rc::Rc;

#[derive(Clone, Debug)]
#[cfg_attr(feature = "cpu", derive(Default))]
pub struct PlironCompiler {
    pub target: LlvmTarget,
}

#[derive(Clone, Debug, Default)]
pub struct PlironOptions {
    /// Minimum CPU buffer alignment, including view offsets. Must be a power of two.
    /// `None` makes no alignment promise.
    pub cpu_buffer_alignment: Option<u32>,
    /// AMDGPU architecture, or `None` for other targets.
    #[cfg(feature = "amdgpu")]
    pub arch: Option<GfxArch>,
    /// CPU f16 evaluation precision.
    pub f16_evaluation: F16Evaluation,
    /// NVPTX architecture, or `None` for other targets.
    #[cfg(feature = "nvptx")]
    pub sm_arch: Option<SmArch>,
    /// PTX version to emit, or `None` for the oldest the architecture accepts.
    #[cfg(feature = "nvptx")]
    pub ptx_version: Option<PtxVersion>,
    /// Pass scalars and static metadata in the kernel parameter block.
    /// The host must use the same layout.
    pub grid_constants: bool,
    /// Whether to retain compiled object bytes in the resulting engine for caching.
    pub keep_object: bool,
    /// LLVM JIT optimization level (`O0` through `O3`). Defaults to `O3`.
    pub opt_level: OptimizationLevel,
    /// Whether to retain textual LLVM IR on compiled GPU modules even when kernel dumps are off.
    pub keep_ir: bool,
}

#[cfg(feature = "amdgpu")]
/// Compiled AMDGPU module.
#[derive(Clone, Debug)]
pub struct AmdGpuModule {
    /// Loadable AMD code object.
    pub code_object: Bytes,
    /// Kernel entry point symbol.
    pub entrypoint: String,
    /// Textual LLVM IR, populated when `keep_ir` is true or kernel dumps are enabled.
    pub ir: Option<String>,
    /// Assembly available when `CUBECL_DEBUG_PLIRON` is set.
    pub asm: Option<String>,
    /// Shared memory required per launch, in bytes.
    pub shared_memory_size: usize,
    /// Buffer access modes in binding order.
    pub io: Vec<BufferIOAttr>,
}

/// Compiled PTX module.
#[derive(Clone, Debug)]
#[cfg(feature = "nvptx")]
pub struct NvptxModule {
    /// NUL-terminated PTX assembly.
    pub ptx: Vec<core::ffi::c_char>,
    /// Kernel entry point symbol.
    pub entrypoint: String,
    /// Textual LLVM IR, populated when `keep_ir` is true or kernel dumps are enabled.
    pub ir: Option<String>,
    /// Shared memory required per launch, in bytes.
    pub shared_memory_size: usize,
    /// Buffer access modes in binding order.
    pub io: Vec<BufferIOAttr>,
}

#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
fn write_optional_ir(f: &mut core::fmt::Formatter<'_>, ir: Option<&str>) -> core::fmt::Result {
    f.write_str(ir.unwrap_or(""))
}

#[cfg(feature = "amdgpu")]
impl core::fmt::Display for AmdGpuModule {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write_optional_ir(f, self.ir.as_deref())
    }
}

#[cfg(feature = "nvptx")]
impl core::fmt::Display for NvptxModule {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write_optional_ir(f, self.ir.as_deref())
    }
}

/// Compiled kernel artifact.
#[derive(Clone)]
pub enum PlironArtifact {
    #[cfg(feature = "cpu")]
    Jit(PlironEngine),
    #[cfg(feature = "amdgpu")]
    AmdGpuCode(AmdGpuModule),
    #[cfg(feature = "nvptx")]
    NvptxCode(NvptxModule),
}

#[cfg(feature = "cpu")]
impl PlironArtifact {
    pub fn expect_jit(self) -> PlironEngine {
        match self {
            PlironArtifact::Jit(engine) => engine,
            #[cfg(feature = "amdgpu")]
            PlironArtifact::AmdGpuCode(_) => {
                panic!("expected a JIT engine, got an AMDGPU code object")
            }
            #[cfg(feature = "nvptx")]
            PlironArtifact::NvptxCode(_) => panic!("expected a JIT engine, got a PTX module"),
        }
    }
}

impl core::fmt::Display for PlironArtifact {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            #[cfg(feature = "cpu")]
            PlironArtifact::Jit(engine) => write!(f, "{engine}"),
            #[cfg(feature = "amdgpu")]
            PlironArtifact::AmdGpuCode(module) => write!(f, "{module}"),
            #[cfg(feature = "nvptx")]
            PlironArtifact::NvptxCode(module) => write!(f, "{module}"),
        }
    }
}

impl Compiler for PlironCompiler {
    type Representation = PlironArtifact;

    type CompilationOptions = PlironOptions;

    fn buffer_io(repr: &Self::Representation) -> Option<Vec<BufferIOAttr>> {
        match repr {
            #[cfg(feature = "cpu")]
            PlironArtifact::Jit(engine) => Some(engine.buffer_io().to_vec()),
            #[cfg(feature = "amdgpu")]
            PlironArtifact::AmdGpuCode(module) => Some(module.io.clone()),
            #[cfg(feature = "nvptx")]
            PlironArtifact::NvptxCode(module) => Some(module.io.clone()),
        }
    }

    fn compile(
        &mut self,
        kernel: KernelDefinition,
        compilation_options: &Self::CompilationOptions,
    ) -> Result<Self::Representation, CompilationError> {
        let errors = kernel.body.pop_errors();
        if !errors.is_empty() {
            let mut reason = "Can't compile pliron kernel\n Caused by:\n  ".to_string();
            for error in errors {
                reason += error.as_str();
                reason += "\n";
            }

            return Err(CompilationError::Validation {
                reason,
                backtrace: BackTrace::capture(),
            });
        }

        self.clone().compile_ir(kernel, compilation_options)
    }

    fn extension(&self) -> &'static str {
        match self.target {
            #[cfg(feature = "cpu")]
            LlvmTarget::Cpu => "plir",
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu => "ll",
            #[cfg(feature = "nvptx")]
            LlvmTarget::Nvptx => "ll",
        }
    }

    fn lang_tag(&self) -> &'static str {
        match self.target {
            #[cfg(feature = "cpu")]
            LlvmTarget::Cpu => "mlir",
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu => "llvm",
            #[cfg(feature = "nvptx")]
            LlvmTarget::Nvptx => "llvm",
        }
    }
}

impl PlironCompiler {
    fn compile_ir(
        self,
        kernel: KernelDefinition,
        options: &PlironOptions,
    ) -> Result<PlironArtifact, CompilationError> {
        match self.target {
            #[cfg(feature = "cpu")]
            LlvmTarget::Cpu => Ok(PlironArtifact::Jit(self.compile_cpu(kernel, options)?)),
            #[cfg(feature = "amdgpu")]
            LlvmTarget::AmdGpu => {
                let arch = options.arch.as_ref().ok_or_else(|| {
                    generic("the AMDGPU target needs the device it compiles for".to_string())
                })?;
                Ok(PlironArtifact::AmdGpuCode(self.compile_amdgpu(
                    kernel,
                    arch,
                    options.opt_level,
                    options.keep_ir,
                )?))
            }
            #[cfg(feature = "nvptx")]
            LlvmTarget::Nvptx => {
                let arch = options.sm_arch.ok_or_else(|| {
                    generic("the NVPTX target needs the device it compiles for".to_string())
                })?;
                Ok(PlironArtifact::NvptxCode(self.compile_nvptx(
                    kernel,
                    arch,
                    options.ptx_version,
                    options.grid_constants,
                    options.opt_level,
                    options.keep_ir,
                )?))
            }
        }
    }

    #[cfg(feature = "cpu")]
    fn compile_cpu(
        self,
        kernel: KernelDefinition,
        options: &PlironOptions,
    ) -> Result<PlironEngine, CompilationError> {
        let lowered = lower_cpu(kernel, options)?;
        PlironEngine::compile_with_debug_info(
            &lowered.ctx,
            lowered.module,
            &lowered.kernel_name,
            lowered.requirements,
            lowered.io,
            lowered.debug_info,
            options.keep_object,
            options.opt_level,
        )
    }

    #[cfg(feature = "amdgpu")]
    fn compile_amdgpu(
        self,
        kernel: KernelDefinition,
        arch: &GfxArch,
        opt_level: OptimizationLevel,
        keep_ir: bool,
    ) -> Result<AmdGpuModule, CompilationError> {
        let module = kernel.body.state().module;
        let ir = KernelIr::of(&kernel);
        let mut ctx = kernel.body.into_context().expect("Should be owned scope");

        let plane_dim = arch.plane_dim().ok_or_else(|| {
            generic(format!(
                "no known wavefront width for '{}', so a kernel cannot be generated for it",
                arch.name()
            ))
        })?;

        ctx.set_target(LlvmTarget::AmdGpu);
        ctx.set_grid_constants(false);
        ctx.set_shared_memory_size(0);
        ctx.set_plane_dim(plane_dim);
        let matrix = arch.matrix_core();
        set_matrix_core(&mut ctx, matrix);

        let Lowered {
            io,
            atomic_reads,
            peers,
        } = lower(&mut ctx, &ir, &AmdGpuLowering { plane_dim, matrix })?;

        let shared_memory_size = ctx.shared_memory_size();

        crate::amdgpu::codegen::AmdGpuEmitter
            .emit(
                &ctx,
                module,
                &kernel.settings.kernel_name,
                arch,
                crate::amdgpu::codegen::AmdGpuEntry {
                    cube_dim: kernel.settings.cube_dim,
                    shared_memory_size,
                    io,
                    atomic_reads,
                    peers,
                },
                crate::shared::llvm_module::EmitOptions {
                    debug_info: kernel.settings.debug_info,
                    opt_level,
                    keep_ir,
                },
            )
            .map_err(|err| {
                generic(format!(
                    "compiling '{}' for {}: {err}",
                    kernel.settings.kernel_name,
                    arch.name()
                ))
            })
    }

    #[cfg(feature = "nvptx")]
    fn compile_nvptx(
        self,
        kernel: KernelDefinition,
        arch: SmArch,
        ptx_version: Option<PtxVersion>,
        grid_constants: bool,
        opt_level: OptimizationLevel,
        keep_ir: bool,
    ) -> Result<NvptxModule, CompilationError> {
        let module = kernel.body.state().module;
        let ir = KernelIr::of(&kernel);
        let mut ctx = kernel.body.into_context().expect("Should be owned scope");

        ctx.set_target(LlvmTarget::Nvptx);
        ctx.set_shared_memory_size(0);
        ctx.set_grid_constants(grid_constants);
        let plane_dim = arch.plane_dim();
        ctx.set_plane_dim(plane_dim);
        ctx.set_aux_ty(ptx_version);
        ctx.set_aux_ty(arch);

        let tensor_maps = crate::nvptx::tensor_map::TensorMapParams::new(&ctx, ir.entry_func);
        let Lowered {
            io,
            atomic_reads,
            peers,
        } = lower(&mut ctx, &ir, &NvptxLowering { plane_dim, arch })?;

        let shared_memory_size = ctx.shared_memory_size();

        let metadata = if grid_constants && ir.info.has_info() {
            MetadataParams::GridConstant {
                bytes: ir.info.dynamic_meta_offset,
                dynamic_buffer: ir.info.has_dynamic_meta,
            }
        } else {
            MetadataParams::Buffer
        };

        crate::nvptx::codegen::NvptxEmitter
            .emit(
                &ctx,
                module,
                &kernel.settings.kernel_name,
                crate::nvptx::codegen::NvptxTarget { arch, ptx_version },
                NvptxEntry {
                    cube_dim: kernel.settings.cube_dim,
                    shared_memory_size,
                    io,
                    atomic_reads,
                    peers,
                    metadata,
                    tensor_maps,
                },
                crate::shared::llvm_module::EmitOptions {
                    debug_info: kernel.settings.debug_info,
                    opt_level,
                    keep_ir,
                },
            )
            .map_err(|err| {
                generic(format!(
                    "compiling '{}' for sm_{}: {err}",
                    kernel.settings.kernel_name,
                    arch.version()
                ))
            })
    }
}

struct KernelIr {
    module_op: Ptr<Operation>,
    entry_func: FuncOp,
    info: Info,
    name: String,
    execution_mode: ExecutionMode,
}

impl KernelIr {
    fn of(kernel: &KernelDefinition) -> Self {
        let state = kernel.body.state();
        Self {
            module_op: state.module.get_operation(),
            entry_func: state.entry_func,
            info: kernel.info.clone(),
            name: kernel.settings.kernel_name.clone(),
            execution_mode: kernel.settings.execution_mode,
        }
    }
}

/// A kernel lowered to the LLVM dialect for the CPU target.
#[cfg(feature = "cpu")]
pub(crate) struct LoweredCpu {
    pub ctx: Context,
    pub module: ModuleOp,
    pub kernel_name: String,
    pub requirements: KernelRequirements,
    pub io: Vec<BufferIOAttr>,
    pub debug_info: cubecl_core::ir::settings::DebugInfo,
}

#[cfg(feature = "cpu")]
pub(crate) fn lower_cpu(
    kernel: KernelDefinition,
    options: &PlironOptions,
) -> Result<LoweredCpu, CompilationError> {
    let module = kernel.body.state().module;
    let module_op = module.get_operation();
    let ir = KernelIr::of(&kernel);
    let mut ctx = kernel.body.into_context().expect("Should be owned scope");

    ctx.set_target(LlvmTarget::Cpu);
    let alignment = options.cpu_buffer_alignment.unwrap_or(1);
    assert!(alignment.is_power_of_two());
    ctx.set_aux_ty(crate::target::CpuBufferAlignment(alignment));
    ctx.set_grid_constants(false);

    let needs_parallelism = kernel.settings.cube_dim.num_elems() > 1
        && (uses_cube_barrier(&ctx, module_op) || declares_shared_memory(&ctx, module_op));
    let shared_memories = Rc::new(RefCell::new(SharedMemories::default()));

    let lowering = CpuLowering::new(shared_memories.clone(), options.f16_evaluation);
    let Lowered { io, .. } = lower(&mut ctx, &ir, &lowering)?;

    let requirements = KernelRequirements {
        needs_parallelism,
        shared_memories: shared_memories.take(),
    };

    Ok(LoweredCpu {
        ctx,
        module,
        kernel_name: kernel.settings.kernel_name,
        requirements,
        io,
        debug_info: kernel.settings.debug_info,
    })
}

/// Buffer positions whose read-only non-peer global loads carry LLVM `!nontemporal` metadata.
///
/// The inner `Vec<usize>` is scanned linearly for membership (membership usage), since a kernel
/// binds at most a handful of streaming buffers.
pub(crate) struct StreamingBindings(Vec<usize>);

impl StreamingBindings {
    pub(crate) fn contains(&self, position: usize) -> bool {
        self.0.contains(&position)
    }
}

impl StreamingBindings {
    fn of(ctx: &Context, entry_func: FuncOp, io: &[BufferIOAttr], peers: &[usize]) -> Self {
        let positions = cubecl_core::ir::attributes::streaming_buffer_positions(ctx, entry_func)
            .into_iter()
            .filter(|&pos| {
                !peers.contains(&pos) && io.get(pos).is_some_and(|attr| !attr.is_writable())
            })
            .collect();
        Self(positions)
    }
}

/// What a lowering read off the cube dialect before it was gone.
struct Lowered {
    /// Buffer access modes in binding order.
    io: Vec<BufferIOAttr>,
    /// The global buffers the kernel's atomics read.
    #[cfg(any(feature = "amdgpu", feature = "nvptx"))]
    atomic_reads: AtomicReads,
    /// The bindings of buffers in memory shared with peers.
    #[cfg(any(feature = "amdgpu", feature = "nvptx"))]
    peers: Vec<usize>,
}

fn lower(
    ctx: &mut Context,
    kernel: &KernelIr,
    target: &dyn TargetLowering,
) -> Result<Lowered, CompilationError> {
    let (module_op, entry_func) = (kernel.module_op, kernel.entry_func);

    let mut analyses = AnalysisManager::default();
    analyses.set_config(KernelDump::new(&kernel.name).pass_config());

    let mut func_passes = OpPass::<FuncOp, Passes>::default();
    // Before the polyfills, so that those of half-precision functions are evaluated in f32.
    func_passes.add_pass(PromoteHalfMathPass::default());
    func_passes.add_pass(LowerOpsPass::default());
    target.prologue(&mut func_passes);
    func_passes.add_pass(BranchToSCFPass::default());
    func_passes.add_pass(SROAPass);
    func_passes.add_pass(ResolvePendingPass);
    func_passes.add_pass(CheckedIoPass::new(CheckedIo::new(
        entry_func,
        kernel.execution_mode,
        kernel.name.clone(),
    )));
    func_passes.add_pass(SCCPPass);
    func_passes.add_pass(SimpleCSEPass::with_memory());
    func_passes.add_pass(SimplifyOpsPass::default());
    func_passes.add_pass(CanonicalizePass::default());
    func_passes.add_pass(PromoteBitwisePass);
    func_passes.add_pass(InstCombinePass::default());
    // LLVM converts between `f32` and `bfloat`; a wider source would round twice through `f32`.
    func_passes.add_pass(LowerWideBf16CastPass::default());
    NativeDecode::add_codec_passes(target.native_decodes(), &mut func_passes);
    func_passes.add_pass(LowerMinifloatComparePass::default());
    func_passes.add_pass(LowerComplexOpPass::default());
    target.epilogue(&mut func_passes);
    func_passes.add_pass(BranchToSCFPass::default());
    func_passes.add_pass(DCEPass);
    func_passes.add_pass(Mem2RegPass);
    func_passes.add_pass(RemoveStackMoves);
    func_passes.add_pass(DCEPass);
    func_passes.add_pass(SROAPass);
    func_passes.add_pass(DCEPass);
    func_passes.add_pass(Mem2RegPass);
    func_passes.add_pass(DCEPass);

    let mut after_pre_func_passes = OpPass::<FuncOp, Passes>::default();
    after_pre_func_passes.add_pass(SCCPPass);
    after_pre_func_passes.add_pass(SimplifyOpsPass::default());
    after_pre_func_passes.add_pass(DCEPass);
    after_pre_func_passes.add_pass(CanonicalizePass::default());
    after_pre_func_passes.add_pass(DCEPass);
    after_pre_func_passes.add_pass(RemoveStackMoves);

    let mut lowering_passes = OpPass::<FuncOp, Passes>::default();

    lowering_passes.add_pass(SCFToLlvmCf::default());
    lowering_passes.add_pass(LowerEntryAbiPass::new(
        kernel.info.clone(),
        target.arg_layout(),
    ));
    lowering_passes.add_pass(CubeToLLVMPass::default());
    lowering_passes.add_pass(SimplifyCFGPass);
    lowering_passes.add_pass(DCEPass);
    lowering_passes.add_pass(Mem2RegPass);

    let mut passes = OpPass::<ModuleOp, Passes>::default();
    passes.add_pass(NestedOpsPass::new(func_passes));
    target.pre(&mut passes);
    passes.add_pass(NestedOpsPass::new(after_pre_func_passes));
    // Memory effects must be annotated before cube operations are lowered.
    passes.add_pass(AnnotateGlobalVisibilityPass);
    run(&mut passes, module_op, ctx, &mut analyses)?;

    let io = cubecl_core::ir::attributes::buffer_io_by_position(ctx, entry_func);
    #[cfg(any(feature = "amdgpu", feature = "nvptx"))]
    let atomic_reads = AtomicReads::of(ctx, module_op);
    let peers = cubecl_core::ir::attributes::peer_buffer_positions(ctx, entry_func);
    ctx.set_aux_ty(StreamingBindings::of(ctx, entry_func, &io, &peers));

    let mut passes = OpPass::<ModuleOp, Passes>::default();
    passes.add_pass(NestedOpsPass::new(lowering_passes));
    passes.add_pass(builtin_to_llvm_pass());
    // Last, for the ops that pliron's own passes insert without a location.
    passes.add_pass(InheritLocationPass);
    run(&mut passes, module_op, ctx, &mut analyses)?;

    verify_operation(module_op, ctx).map_err(|err| {
        generic(format!(
            "the lowered module does not verify: {}",
            err.disp(ctx)
        ))
    })?;

    Ok(Lowered {
        io,
        #[cfg(any(feature = "amdgpu", feature = "nvptx"))]
        atomic_reads,
        #[cfg(any(feature = "amdgpu", feature = "nvptx"))]
        peers,
    })
}

fn run(
    passes: &mut OpPass<ModuleOp, Passes>,
    module_op: Ptr<Operation>,
    ctx: &mut Context,
    analyses: &mut AnalysisManager,
) -> Result<(), CompilationError> {
    passes
        .run(module_op, ctx, analyses)
        .map(|_| ())
        .map_err(|err| generic(format!("{}", err.disp(ctx))))
}

fn generic(reason: String) -> CompilationError {
    CompilationError::Generic {
        reason,
        backtrace: BackTrace::capture(),
    }
}
