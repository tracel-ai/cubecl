use super::{
    data::PlironData,
    lljit::Jit,
    symbols::{JitSymbols, write_perf_map},
};
use crate::{
    cpu::{shared_memory::SharedMemories, synchronization::SYNC_CUBE_STATE_LEN},
    prelude::{Context, ModuleOp},
    shared::{
        debug_info::{check_debug_info, convert_module},
        llvm_module::LlvmModule,
        target_machine::TargetMachine,
    },
};
use cubecl_common::{backtrace::BackTrace, bytes::Bytes};
use cubecl_core::{codegen::KernelDump, ir::settings::DebugInfo};
use cubecl_runtime::{
    compiler::CompilationError, config::compilation::OptimizationLevel, kernel::BufferIOAttr,
};
use llvm_sys::target_machine::LLVMCodeGenFileType;
use pliron_llvm::llvm_sys::core::LLVMContext;
use std::{
    ffi::c_void,
    fmt::Display,
    sync::{Arc, Mutex, Once},
};

/// Kernel ABI: pointer table, cube count x/y/z, unit position x/y/z, the
/// task's cube box as x/y/z begin/end, barrier state, metadata.
type KernelFn = extern "C" fn(
    *mut *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut u32,
    *mut u64,
);

#[cfg(cubecl_frame_pointers)]
const FRAME_POINTER_ATTR: &str = "frame-pointer";
#[cfg(cubecl_frame_pointers)]
const FRAME_POINTER_ALL: &str = "all";

#[cfg(feature = "jitdump")]
const UWTABLE_ATTR: &str = "uwtable";
/// `uwtable(async)`, matching rustc's host unwind tables.
#[cfg(feature = "jitdump")]
const UWTABLE_ASYNC: u64 = 2;

/// Resources and scheduling required for a launch.
#[derive(Clone, Debug, Default)]
pub struct KernelRequirements {
    /// Cube barriers require a separate thread for each unit.
    pub needs_parallelism: bool,
    /// Shared memory required for a launch.
    pub shared_memories: SharedMemories,
}

/// A compiled kernel and its owning JIT.
#[repr(C)]
struct JitKernel {
    func: KernelFn,
    requirements: KernelRequirements,
    /// Buffer access modes in binding order.
    io: Vec<BufferIOAttr>,
    object_bytes: Mutex<Option<Bytes>>,
    _jit: Jit,
}

/// SAFETY: Compiled code is immutable and its JIT owns the context.
unsafe impl Send for JitKernel {}
unsafe impl Sync for JitKernel {}

/// A compiled CPU kernel held alive alongside its owning LLVM JIT.
///
/// # Guarantees
///
/// - The compiled entry point stays resident and immutable for as long as any clone of this engine
///   lives.
#[derive(Clone)]
pub struct PlironEngine(Arc<JitKernel>);

static INIT_NATIVE: Once = Once::new();

pub(crate) fn init_native() {
    INIT_NATIVE.call_once(|| {
        pliron_llvm::llvm_sys::target::initialize_native()
            .expect("native LLVM target should initialize");
    });
}

impl PlironEngine {
    /// Compiles `module` at [`OptimizationLevel::O3`] without debug data.
    ///
    /// # Assumptions
    ///
    /// - The linked LLVM build supports the host's native target.
    /// - The compiled entry point `kernel_name` matches the CPU kernel ABI.
    ///
    /// # Guarantees
    ///
    /// - When `keep_object` is true, the emitted object bytes are available once from
    ///   [`take_object_bytes`](Self::take_object_bytes).
    ///
    /// # Errors
    ///
    /// Returns [`CompilationError`] when conversion to LLVM IR, JIT creation, target-machine
    /// setup, optimization, emission, or object loading fails.
    ///
    /// # Panics
    ///
    /// Panics if the native LLVM target fails to initialize, violating the native target
    /// assumption.
    pub fn compile(
        ctx: &Context,
        module: ModuleOp,
        kernel_name: &str,
        requirements: KernelRequirements,
        io: Vec<BufferIOAttr>,
        keep_object: bool,
    ) -> Result<Self, CompilationError> {
        Self::compile_with_debug_info(
            ctx,
            module,
            kernel_name,
            requirements,
            io,
            DebugInfo::None,
            keep_object,
            OptimizationLevel::O3,
        )
    }

    /// Compiles `module` at `opt_level`, carrying `debug_info` and writing profiler symbol files
    /// requested by the environment when debug data is enabled.
    ///
    /// # Assumptions
    ///
    /// - The linked LLVM build supports the host's native target.
    /// - The compiled entry point `kernel_name` matches the CPU kernel ABI.
    ///
    /// # Guarantees
    ///
    /// - When `keep_object` is true, the emitted object bytes are available once from
    ///   [`take_object_bytes`](Self::take_object_bytes).
    ///
    /// # Errors
    ///
    /// Returns [`CompilationError`] when conversion to LLVM IR, JIT creation, target-machine
    /// setup, optimization, emission, or object loading fails.
    ///
    /// # Panics
    ///
    /// Panics if the native LLVM target fails to initialize, violating the native target
    /// assumption.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_with_debug_info(
        ctx: &Context,
        module: ModuleOp,
        kernel_name: &str,
        requirements: KernelRequirements,
        io: Vec<BufferIOAttr>,
        debug_info: DebugInfo,
        keep_object: bool,
        opt_level: OptimizationLevel,
    ) -> Result<Self, CompilationError> {
        init_native();

        let llvm_module = Self::to_llvm_module(ctx, module, kernel_name, debug_info)?;
        let dump = KernelDump::new(kernel_name);
        dump.write("llvm.ll", || llvm_module.print());

        let symbols = match debug_info {
            DebugInfo::None => JitSymbols::default(),
            _ => JitSymbols::from_env(),
        };
        #[cfg(cubecl_frame_pointers)]
        llvm_module.add_function_attribute(FRAME_POINTER_ATTR, FRAME_POINTER_ALL);
        // The perf support plugin copies the `.eh_frame` of each kernel into the jitdump. Then
        // `perf --call-graph dwarf` can unwind through the kernel.
        #[cfg(feature = "jitdump")]
        if symbols.jitdump {
            llvm_module.add_function_enum_attribute(UWTABLE_ATTR, UWTABLE_ASYNC);
        }
        let jit = Jit::new(symbols, debug_info != DebugInfo::None)
            .map_err(|err| generic_error(format!("failed to create LLJIT: {err}")))?;
        let machine =
            TargetMachine::native(&llvm_module, jit.code_model(), opt_level).map_err(|err| {
                generic_error(format!("failed to create native target machine: {err}"))
            })?;
        llvm_module.optimize(opt_level, &machine).map_err(|err| {
            generic_error(format!(
                "LLVM optimization failed for '{kernel_name}': {err}"
            ))
        })?;
        dump.write("llvm.opt.ll", || llvm_module.print());

        let object = machine
            .emit(llvm_module, LLVMCodeGenFileType::LLVMObjectFile)
            .map_err(|err| {
                generic_error(format!(
                    "LLVM code generation failed for '{kernel_name}': {err}"
                ))
            })?;
        dump.write("kernel.o", || &object);

        let (func, jit) = Self::load(jit, &object, kernel_name).map_err(|err| {
            generic_error(format!(
                "failed to load compiled object for '{kernel_name}': {err}"
            ))
        })?;
        Ok(Self::from_loaded(
            func,
            jit,
            requirements,
            io,
            keep_object.then(|| Bytes::from_bytes_vec(object)),
        ))
    }

    /// Loads precompiled object `bytes` directly into a fresh JIT linking layer.
    ///
    /// # Assumptions
    ///
    /// - The linked LLVM build supports the host's native target.
    ///
    /// # Guarantees
    ///
    /// - Returns an engine ready to invoke `entrypoint` without retaining a copy of `bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`CompilationError`] when the JIT cannot be created, cannot link `bytes`, or
    /// `bytes` does not define `entrypoint`.
    ///
    /// # Panics
    ///
    /// Panics if the native LLVM target fails to initialize, violating the native target
    /// assumption.
    ///
    /// # Safety
    ///
    /// `entrypoint` in `bytes` is a function with the CPU kernel ABI, as
    /// [`compile_with_debug_info`](Self::compile_with_debug_info) emits it for `requirements`
    /// and `io`: running the engine calls it as one.
    pub unsafe fn from_object(
        bytes: &[u8],
        entrypoint: &str,
        requirements: KernelRequirements,
        io: Vec<BufferIOAttr>,
    ) -> Result<Self, CompilationError> {
        init_native();

        let jit = Jit::new(JitSymbols::default(), false)
            .map_err(|err| generic_error(format!("failed to create the JIT: {err}")))?;
        let (func, jit) = Self::load(jit, bytes, entrypoint).map_err(generic_error)?;
        Ok(Self::from_loaded(func, jit, requirements, io, None))
    }

    /// Takes the precompiled object bytes by value, leaving `None` in the engine.
    pub fn take_object_bytes(&self) -> Option<Bytes> {
        self.0
            .object_bytes
            .lock()
            .expect("object bytes lock should not be poisoned")
            .take()
    }

    pub fn requirements(&self) -> &KernelRequirements {
        &self.0.requirements
    }

    /// Buffer access modes in binding order.
    pub fn buffer_io(&self) -> &[BufferIOAttr] {
        &self.0.io
    }

    pub fn run_kernel(&self, data: &mut PlironData) {
        let b = data.builtins;
        let chunk = data.chunk;
        let state = &data.cube_state;
        debug_assert!(chunk < state.chunks.max(1));
        let table = state
            .tables
            .as_ptr()
            .wrapping_add(chunk * state.table_stride) as *mut *mut c_void;
        let sync_cube_state = state
            .sync_cube_state
            .as_ptr()
            .wrapping_add(chunk * SYNC_CUBE_STATE_LEN) as *mut u32;
        let metadata = data.shared.metadata.as_ptr() as *mut u64;
        (self.0.func)(
            table,
            b[0],
            b[1],
            b[2],
            b[3],
            b[4],
            b[5],
            b[6],
            b[7],
            b[8],
            b[9],
            b[10],
            b[11],
            sync_cube_state,
            metadata,
        );
    }
}

impl PlironEngine {
    /// Converts `module` to an LLVM module, with the DWARF of `debug_info`.
    pub(crate) fn to_llvm_module(
        ctx: &Context,
        module: ModuleOp,
        kernel_name: &str,
        debug_info: DebugInfo,
    ) -> Result<LlvmModule, CompilationError> {
        let llvm_ctx = LLVMContext::default();
        let llvm_module = convert_module(ctx, &llvm_ctx, module, debug_info, true)
            .map_err(|err| generic_error(format!("converting to LLVM IR: {err}")))?;
        let llvm_module = LlvmModule::from_pliron(llvm_ctx, llvm_module).map_err(|err| {
            generic_error(format!(
                "LLVM IR does not convert for '{kernel_name}': {err}"
            ))
        })?;
        check_debug_info(&llvm_module, kernel_name, debug_info);
        Ok(llvm_module)
    }

    /// Links the object code `bytes` into `jit`, and takes the kernel `entrypoint` from it.
    fn load(jit: Jit, bytes: &[u8], entrypoint: &str) -> Result<(KernelFn, Jit), String> {
        jit.add_object_file(bytes, entrypoint)
            .map_err(|err| format!("failed to add object file to JIT: {err}"))?;
        let addr = jit
            .lookup(entrypoint)
            .map_err(|err| format!("kernel symbol '{entrypoint}' not found: {err}"))?;
        if let Some(size) = jit.symbol_size(entrypoint) {
            write_perf_map(addr, size, entrypoint);
        }
        // SAFETY: The generated entry point matches `KernelFn`.
        let func: KernelFn = unsafe { std::mem::transmute::<u64, KernelFn>(addr) };
        Ok((func, jit))
    }

    fn from_loaded(
        func: KernelFn,
        jit: Jit,
        requirements: KernelRequirements,
        io: Vec<BufferIOAttr>,
        kept_object: Option<Bytes>,
    ) -> Self {
        PlironEngine(Arc::new(JitKernel {
            func,
            requirements,
            io,
            object_bytes: Mutex::new(kept_object),
            _jit: jit,
        }))
    }
}

impl Display for PlironEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Pliron JIT engine")
    }
}

fn generic_error(reason: String) -> CompilationError {
    CompilationError::Generic {
        reason,
        backtrace: BackTrace::capture(),
    }
}
