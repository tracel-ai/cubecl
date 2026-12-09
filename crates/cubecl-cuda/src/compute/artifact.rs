//! The half of CUDA's compilation any thread can do: from a kernel to the
//! PTX, and from the PTX to the machine code `cuModuleLoadData` reads.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::compiler::{CudaBackend, CudaCompilationOptions, CudaCompiler, CudaRepresentation};
use crate::compute::events::driver_error;
use crate::install::{cccl_include_path, include_path};
use cubecl_core::{
    ir::{DeviceProperties, settings::DebugInfo},
    prelude::*,
};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::{formatter::format_cpp, shared::signature::source_forbids_contraction};
use cubecl_environment::backtrace::BackTrace;
use cubecl_server::compiler::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationRecording, SpillReport,
};
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl_server::driver::DriverError;
use cubecl_server::kernel::{BufferIOAttr, CompiledKernel, CubeKernel, DebugInformation};
use cubecl_server::logging::ServerLogger;
use cubecl_server::validation::{validate_cube_dim, validate_shared_memory, validate_units};
use cudarc::driver::sys::{self, CUctx_st, CUjit_option, CUjitInputType, CUlinkState};
use std::ffi::{CStr, CString, c_char, c_void};
use std::mem::MaybeUninit;
use std::str::FromStr;

/// How much of the assembler's log a failed assembly reports.
const ASSEMBLER_LOG_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone, Copy)]
struct DriverContext(*mut CUctx_st);

// SAFETY: a CUDA context is a driver handle, not memory this process reads: any thread may make
// it current, and the driver API it is used through is thread-safe.
unsafe impl Send for DriverContext {}
// SAFETY: as for `Send`; sharing the handle shares nothing but the right to make it current.
unsafe impl Sync for DriverContext {}

/// Compiles kernels for one CUDA device, through whichever backend the build
/// selected: C++ through NVRTC, or LLVM straight to PTX.
#[derive(Debug)]
pub(crate) struct CudaArtifactCompiler {
    properties: DeviceProperties,
    options: CudaCompilationOptions,
    arch: CudaArchitecture,
    /// The CUDA context to assemble PTX on.
    context: DriverContext,
}

impl CudaArtifactCompiler {
    pub(crate) fn new(
        properties: DeviceProperties,
        options: CudaCompilationOptions,
        arch: CudaArchitecture,
        context: *mut CUctx_st,
    ) -> Self {
        Self {
            properties,
            options,
            arch,
            context: DriverContext(context),
        }
    }

    /// The options kernels are compiled with.
    pub(crate) fn options(&self) -> &CudaCompilationOptions {
        &self.options
    }

    /// The architecture kernels are compiled for.
    pub(crate) fn arch(&self) -> &CudaArchitecture {
        &self.arch
    }
}

/// A kernel ready for `cuModuleLoadData`, with what launching it needs: what the
/// compilation store keeps for a kernel.
#[derive(Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq, Clone)]
pub struct CudaArtifact {
    pub entrypoint_name: String,
    pub shared_mem_bytes: usize,
    pub ptx: Vec<std::ffi::c_char>,
    /// The machine code the driver assembled `ptx` to, which the load hands the driver.
    pub cubin: Vec<u8>,
    /// See [`CudaCompiledKernel::io`](super::modules::CudaCompiledKernel::io);
    /// defaulted for entries persisted before the field existed.
    #[serde(default)]
    pub io: Option<Vec<BufferIOAttr>>,
    /// The verbose `info` log the driver's assembler wrote when it assembled `cubin`, which
    /// reports what each function spills. Required, so an entry stored before it existed does
    /// not decode and is compiled again rather than loaded with no report.
    pub assembler_log: String,
}

/// The machine code the driver assembled, and the verbose log it wrote doing so.
#[derive(Debug)]
pub struct Assembled {
    pub cubin: Vec<u8>,
    pub log: String,
}

/// The most registers a unit addresses on every architecture.
const MOST_UNIT_REGISTER_COUNT: u64 = 255;
/// The registers a block may take, on every architecture since `sm_50` but the Tegra `sm_53` and
/// `sm_62`, whose smaller file makes a spill there go unreported rather than invented.
const BLOCK_REGISTER_COUNT: u64 = 64 * 1024;
/// The registers a unit is given at a time: a warp's 256.
const UNIT_REGISTER_STEP_COUNT: u64 = 8;
/// The units of a warp, which registers are given to whole.
const WARP_UNIT_COUNT: u64 = 32;

/// What the assembler's verbose `log` reports of the spills of the functions it assembled, for
/// `ptx`: the spill stores summed over the functions, and the largest stack frame. `None` when no
/// line reports a function's spills or stack.
///
/// ptxas writes `N bytes stack frame, N bytes spill stores, N bytes spill loads`. The driver's
/// own assembler writes `used N registers, used N barriers, N stack, ...`, which does not tell
/// spills from local arrays: its stack counts as spill stores where the registers reach the most
/// the launch bound allows, since only then does the assembler spill. At that cap a local array
/// counts as spilled too, the one case this format cannot tell apart.
fn report_in_assembler_log(log: &str, ptx: &str) -> Option<SpillReport> {
    let cap = register_cap(ptx);
    log.lines()
        .filter_map(|line| ptxas_report(line).or_else(|| driver_report(line, cap)))
        .reduce(|total, function| SpillReport {
            spill_store_bytes: total
                .spill_store_bytes
                .saturating_add(function.spill_store_bytes),
            scratch_bytes: total.scratch_bytes.max(function.scratch_bytes),
        })
}

/// One function's report in ptxas's format.
fn ptxas_report(line: &str) -> Option<SpillReport> {
    Some(SpillReport {
        spill_store_bytes: number_before(line, "bytes spill stores")?,
        scratch_bytes: number_before(line, "bytes stack frame").unwrap_or(0),
    })
}

/// One function's report in the driver's format, its registers capped at `cap`.
fn driver_report(line: &str, cap: u64) -> Option<SpillReport> {
    let registers = number_before(line, "registers,")?;
    let stack = line
        .split(',')
        .find_map(|field| field.trim().strip_suffix(" stack")?.parse().ok())?;
    let capped = registers >= cap;
    Some(SpillReport {
        spill_store_bytes: if capped { stack } else { 0 },
        scratch_bytes: stack,
    })
}

/// The most registers a unit of `ptx`'s kernel may use: what its launch bound leaves each unit
/// of the block's registers, given a step at a time. The C++ backend states the bound as
/// `.maxntid`, the LLVM backend as `.reqntid`.
fn register_cap(ptx: &str) -> u64 {
    let units = ptx.lines().find_map(|line| {
        let line = line.trim();
        let dims = (line.strip_prefix(".maxntid")).or_else(|| line.strip_prefix(".reqntid"))?;
        dims.split(',')
            .map(|dim| dim.trim().parse::<u64>().ok())
            .product::<Option<u64>>()
    });
    units
        .filter(|&units| units > 0)
        .map_or(MOST_UNIT_REGISTER_COUNT, unit_share_of_block)
}

/// The registers each of `units` units is given of the block's, a step at a time.
fn unit_share_of_block(units: u64) -> u64 {
    let per_unit = BLOCK_REGISTER_COUNT / units.next_multiple_of(WARP_UNIT_COUNT);
    (per_unit - per_unit % UNIT_REGISTER_STEP_COUNT).min(MOST_UNIT_REGISTER_COUNT)
}

/// Warns, once a process, that the assembler's `log` reports no spill, when the configuration
/// refuses spills, everywhere or in races: a driver that changed the log's format, or wrote none,
/// never has a kernel refused. Races refuse spills by default, so the warning would otherwise
/// repeat for every kernel such a driver assembles.
fn warn_on_unreported_spills(log: &str) {
    static WARNED: AtomicBool = AtomicBool::new(false);

    let compilation = &CubeClRuntimeConfig::get().compilation;
    let refusing =
        compilation.refuse_register_spills || compilation.refuse_register_spills_in_races;
    if refusing
        && report_in_assembler_log(log, "").is_none()
        && !WARNED.swap(true, Ordering::Relaxed)
    {
        log::warn!(
            "The CUDA assembler's log reports no register spill, so no kernel it assembled is \
             refused for spilling:\n{log}"
        );
    }
}

/// The number written right before `label` in `line`.
fn number_before(line: &str, label: &str) -> Option<u64> {
    let before = &line[..line.find(label)?];
    before.split_whitespace().next_back()?.parse().ok()
}

impl ArtifactCompiler for CudaArtifactCompiler {
    type Variant = ();
    type Lowered = CompiledKernel<CudaCompiler>;
    type Artifact = CudaArtifact;

    fn lower(
        &self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
        recording: &mut CompilationRecording,
        logger: &ServerLogger,
    ) -> Result<Self::Lowered, LaunchError> {
        log::trace!("Compiling kernel");

        validate_cube_dim(&self.properties, &id.kernel)?;
        validate_units(&self.properties, &id.kernel)?;

        let mut lowered = CompiledKernel::lower(kernel, recording, |definition| {
            CompiledKernel::compile(
                kernel,
                definition,
                &mut CudaCompiler::default(),
                &self.options,
            )
        })?;

        validate_shared_memory(
            &self.properties,
            lowered.repr.as_ref().map(|repr| repr.shared_memory_size()),
        )?;

        if logger.compilation_source_activated() {
            let extension = match lowered.repr {
                Some(CudaRepresentation::Llvm(_)) => "ll",
                _ => "cpp",
            };
            lowered.debug_info = Some(DebugInformation::new(extension, id.kernel.clone()));
            if extension == "cpp"
                && let Ok(formatted) = format_cpp(&lowered.source)
            {
                lowered.source = formatted;
            }
        }
        logger.log_compilation(&lowered);

        Ok(lowered)
    }

    /// The C++ source NVRTC compiles, which is slow enough that PTX already
    /// compiled from the same text is worth reusing. The LLVM backend's
    /// output is already PTX, so it has none.
    fn source(lowered: &Self::Lowered) -> Option<&str> {
        match backend_of(lowered) {
            CudaBackend::Cpp => Some(&lowered.source),
            CudaBackend::Llvm => None,
        }
    }

    fn finalize(
        &self,
        id: &ArtifactId<Self::Variant>,
        mut lowered: Self::Lowered,
    ) -> Result<Self::Artifact, LaunchError> {
        let io = lowered.io.take();
        let (ptx, shared_mem_bytes) = match (backend_of(&lowered), &lowered.repr) {
            // What the LLVM backend hands back is already PTX, so no `nvrtc*`
            // call belongs here. The driver still JITs it when the module
            // loads, which is what it does with NVRTC's output too.
            (_, Some(CudaRepresentation::Llvm(module))) => {
                (module.ptx.clone(), module.shared_memory_size)
            }
            // A precompiled kernel has no representation to read the size
            // from: it declares its shared memory statically, so the launch
            // reserves none.
            (CudaBackend::Cpp, repr) => (
                self.compile_to_ptx(&lowered.source)?,
                repr.as_ref()
                    .map(|repr| repr.shared_memory_size())
                    .unwrap_or(0),
            ),
            (CudaBackend::Llvm, _) => {
                return Err(CompilationError::Generic {
                    reason: "the LLVM backend cannot load a precompiled kernel: it has no text to \
                         compile from"
                        .to_string(),
                    backtrace: BackTrace::capture(),
                }
                .into());
            }
        };

        let assembled = self.assemble(&ptx, id.kernel.debug_info() != DebugInfo::None)?;
        Ok(CudaArtifact {
            entrypoint_name: lowered.entrypoint_name,
            shared_mem_bytes,
            ptx,
            cubin: assembled.cubin,
            io,
            assembler_log: assembled.log,
        })
    }

    /// What the assembler's verbose log, kept with the artifact, reports. Both backends' PTX is
    /// assembled by the driver, so both report.
    fn spill_report(artifact: &CudaArtifact) -> Option<SpillReport> {
        let ptx: Vec<u8> = artifact.ptx.iter().map(|&c| c as u8).collect();
        report_in_assembler_log(&artifact.assembler_log, &String::from_utf8_lossy(&ptx))
    }
}

impl CudaArtifactCompiler {
    /// Assembles `ptx` into the machine code of this context's device, with the line table of
    /// the PTX's `.loc` directives if `line_info` is set, and the assembler's verbose log.
    ///
    /// # Errors
    ///
    /// The driver call that failed, with the assembler's log when it wrote one: PTX the
    /// assembler rejects, or a kernel past the device's limits.
    pub fn assemble(&self, ptx: &[c_char], line_info: bool) -> Result<Assembled, CompilationError> {
        let mut log = vec![0u8; ASSEMBLER_LOG_BYTES];
        let mut info = vec![0u8; ASSEMBLER_LOG_BYTES];
        let mut options = vec![
            CUjit_option::CU_JIT_ERROR_LOG_BUFFER,
            CUjit_option::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CUjit_option::CU_JIT_INFO_LOG_BUFFER,
            CUjit_option::CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CUjit_option::CU_JIT_LOG_VERBOSE,
        ];
        // The driver reads a size or flag option's value as the number itself, not through a
        // pointer.
        let mut values = vec![
            log.as_mut_ptr() as *mut c_void,
            log.len() as *mut c_void,
            info.as_mut_ptr() as *mut c_void,
            info.len() as *mut c_void,
            std::ptr::without_provenance_mut(1),
        ];
        if line_info {
            options.push(CUjit_option::CU_JIT_GENERATE_LINE_INFO);
            values.push(std::ptr::without_provenance_mut(1));
        }

        // SAFETY: the context is the device's, valid for the server's life, and any thread may
        // make it current. `log`, `options` and `values` outlive the link state, which reads the
        // options and writes the log and how much of it it filled.
        let assembled = unsafe {
            cudarc::driver::result::ctx::set_current(self.context.0)
                .map_err(|err| driver_error("cuCtxSetCurrent", err))?;
            let mut state = MaybeUninit::uninit();
            sys::cuLinkCreate_v2(
                options.len() as u32,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
                state.as_mut_ptr(),
            )
            .result()
            .map_err(|err| driver_error("cuLinkCreate", err))?;
            let state = state.assume_init();
            let assembled = Self::link(state, ptx);
            let _ = sys::cuLinkDestroy(state);
            assembled
        };

        let cubin = assembled.map_err(|err| match CompilationError::from(err) {
            CompilationError::Generic { reason, backtrace } => {
                let log = CStr::from_bytes_until_nul(&log).map_or("", |log| {
                    log.to_str().unwrap_or("the assembler's log is not UTF-8")
                });
                CompilationError::Generic {
                    reason: format!("[Assembly Error] {reason}\n{log}"),
                    backtrace,
                }
            }
            poisoned => poisoned,
        })?;
        let log = CStr::from_bytes_until_nul(&info)
            .map(|info| info.to_string_lossy().into_owned())
            .unwrap_or_default();
        warn_on_unreported_spills(&log);

        Ok(Assembled { cubin, log })
    }

    /// Assembles `ptx` with the link `state`, and copies out the machine code it yields.
    ///
    /// # Safety
    ///
    /// `state` is a live link state, and `ptx` the null-terminated PTX `cuModuleLoadData`
    /// would read.
    unsafe fn link(state: CUlinkState, ptx: &[c_char]) -> Result<Vec<u8>, DriverError> {
        // SAFETY: as the caller promises. The machine code is the link state's, and copied out
        // before the caller destroys the state, which frees it.
        unsafe {
            sys::cuLinkAddData_v2(
                state,
                CUjitInputType::CU_JIT_INPUT_PTX,
                ptx.as_ptr() as *mut c_void,
                ptx.len(),
                c"kernel".as_ptr(),
                0,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
            .result()
            .map_err(|err| driver_error("cuLinkAddData", err))?;
            let mut cubin = core::ptr::null_mut();
            let mut size = 0usize;
            sys::cuLinkComplete(state, &mut cubin, &mut size)
                .result()
                .map_err(|err| driver_error("cuLinkComplete", err))?;
            Ok(core::slice::from_raw_parts(cubin as *const u8, size).to_vec())
        }
    }

    /// Compiles `source` to PTX with NVRTC.
    ///
    /// # Errors
    ///
    /// [`CompilationError::Generic`] carrying the compiler's own log, and the source that
    /// produced it, so a kernel the compiler refuses says why.
    fn compile_to_ptx(&self, source: &str) -> Result<Vec<c_char>, CompilationError> {
        let arch = if self.arch.version >= 90 {
            format!("--gpu-architecture=sm_{}a", self.arch)
        } else {
            format!("--gpu-architecture=sm_{}", self.arch)
        };

        let include_path = include_path();
        let include_option = format!("--include-path={}", include_path.to_str().unwrap());
        let cccl_include_path = cccl_include_path();
        let cccl_include_option = format!("--include-path={}", cccl_include_path.to_str().unwrap());
        let mut options = vec![arch.as_str(), include_option.as_str(), "-lineinfo"];
        if cccl_include_path.exists() {
            options.push(&cccl_include_option);
        }
        // NVRTC fuses multiply-adds by default, whatever the source's pragma says.
        let contraction = source_forbids_contraction(source).then_some("--fmad=false");
        options.extend(contraction);

        // SAFETY: Calling NVRTC FFI to create, compile, and extract PTX from a program.
        // The `CString` source is null-terminated and outlives the program. On compilation
        // failure, the error log is retrieved and reported before returning.
        unsafe {
            // I'd like to set the name to the kernel name, but keep getting UTF-8 errors so let's
            // leave it `None` for now
            let c_source = CString::from_str(source).unwrap();
            let program = cudarc::nvrtc::result::create_program(c_source.as_c_str(), None)
                .map_err(|err| CompilationError::Generic {
                    reason: format!("{err}"),
                    backtrace: BackTrace::capture(),
                })?;
            if cudarc::nvrtc::result::compile_program(program, &options).is_err() {
                // On newer minor architectures (e.g. B300 sm_103a running on a CUDA 12.8 NVRTC
                // that only knows sm_100a), retry once with the major architecture target.
                if self.arch.version > 90 && !self.arch.version.is_multiple_of(10) {
                    let major_arch =
                        format!("--gpu-architecture=sm_{}a", (self.arch.version / 10) * 10);
                    let mut fallback_opts =
                        vec![major_arch.as_str(), include_option.as_str(), "-lineinfo"];
                    if cccl_include_path.exists() {
                        fallback_opts.push(&cccl_include_option);
                    }
                    fallback_opts.extend(contraction);
                    let fallback_prog =
                        cudarc::nvrtc::result::create_program(c_source.as_c_str(), None).map_err(
                            |err| CompilationError::Generic {
                                reason: format!("{err}"),
                                backtrace: BackTrace::capture(),
                            },
                        )?;
                    if cudarc::nvrtc::result::compile_program(fallback_prog, &fallback_opts).is_ok()
                    {
                        let _ = cudarc::nvrtc::result::destroy_program(program);
                        return cudarc::nvrtc::result::get_ptx(fallback_prog).map_err(|err| {
                            CompilationError::Generic {
                                reason: format!("{err}"),
                                backtrace: BackTrace::capture(),
                            }
                        });
                    }
                    let _ = cudarc::nvrtc::result::destroy_program(fallback_prog);
                }

                let log_raw = cudarc::nvrtc::result::get_program_log(program).map_err(|err| {
                    CompilationError::Generic {
                        reason: format!("{err}"),
                        backtrace: BackTrace::capture(),
                    }
                })?;

                let log_ptr = log_raw.as_ptr();
                let log = CStr::from_ptr(log_ptr).to_str().unwrap();
                let mut message = "[Compilation Error] ".to_string();
                for line in log.split('\n') {
                    if !line.is_empty() {
                        message += format!("\n    {line}").as_str();
                    }
                }
                Err(CompilationError::Generic {
                    reason: format!("{message}\n[Source]  \n{source}"),
                    backtrace: BackTrace::capture(),
                })?;
            };
            cudarc::nvrtc::result::get_ptx(program).map_err(|err| CompilationError::Generic {
                reason: format!("{err}"),
                backtrace: BackTrace::capture(),
            })
        }
    }
}

/// Which backend finalizes `lowered`: the one that compiled it, or, for a
/// precompiled kernel whose text passed the language check in
/// `CompiledKernel::compile`, the build's default — CUDA C++ goes through
/// NVRTC like a transpiled kernel, and the LLVM backend has no route for text.
fn backend_of(lowered: &CompiledKernel<CudaCompiler>) -> CudaBackend {
    match &lowered.repr {
        Some(CudaRepresentation::Cpp(_)) => CudaBackend::Cpp,
        Some(CudaRepresentation::Llvm(_)) => CudaBackend::Llvm,
        None => CudaBackend::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A verbose log in the format ptxas documents, for a kernel past its registers.
    const SPILLING_LOG: &str = "ptxas info    : Compiling entry function 'kernel' for 'sm_89'\n\
        ptxas info    : Function properties for kernel\n    \
        1224 bytes stack frame, 1188 bytes spill stores, 1188 bytes spill loads\n\
        ptxas info    : Used 255 registers, used 0 barriers, 1224 bytes cumulative stack size";

    #[test]
    fn spill_stores_are_read_from_the_log() {
        assert_eq!(
            report_in_assembler_log(SPILLING_LOG, ""),
            Some(SpillReport {
                spill_store_bytes: 1188,
                scratch_bytes: 1224,
            })
        );
    }

    /// A local array in local memory makes a stack frame with no spill store.
    #[test]
    fn a_stack_frame_without_spill_stores_does_not_spill() {
        let log = "ptxas info    : Function properties for kernel\n    \
                   1024 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads";

        let report = report_in_assembler_log(log, "").expect("the log reports spills");

        assert_eq!(report.scratch_bytes, 1024);
        assert!(!report.spills());
    }

    #[test]
    fn spill_stores_of_every_function_add_up() {
        let log = "ptxas info    : Function properties for helper\n    \
                   8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads\n\
                   ptxas info    : Function properties for kernel\n    \
                   64 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads";

        assert_eq!(
            report_in_assembler_log(log, ""),
            Some(SpillReport {
                spill_store_bytes: 24,
                scratch_bytes: 64,
            })
        );
    }

    /// A verbose log in the format the driver writes, for a kernel past its registers.
    const DRIVER_SPILLING_LOG: &str = "info    : 0 bytes gmem\n\
        info    : Function properties for 'kernel':\n\
        info    : used 255 registers, used 7 barriers, 360 stack, 0 bytes smem, \
        376 bytes cmem[0], 0 bytes lmem";

    #[test]
    fn a_driver_log_at_the_register_cap_counts_its_stack_as_spill_stores() {
        assert_eq!(
            report_in_assembler_log(DRIVER_SPILLING_LOG, ""),
            Some(SpillReport {
                spill_store_bytes: 360,
                scratch_bytes: 360,
            })
        );
    }

    /// A local array in local memory makes a stack with registers to spare.
    #[test]
    fn a_driver_log_below_the_register_cap_does_not_spill() {
        let log = "info    : used 40 registers, used 1 barriers, 64 stack, 0 bytes smem, \
                   368 bytes cmem[0], 0 bytes lmem";

        let report = report_in_assembler_log(log, "").expect("the log reports the stack");

        assert_eq!(report.scratch_bytes, 64);
        assert!(!report.spills());
    }

    #[test]
    fn the_launch_bound_lowers_the_register_cap() {
        let ptx = ".visible .entry kernel()\n.maxntid 512, 1, 1\n{";
        let log = "info    : used 128 registers, used 1 barriers, 32 stack, 0 bytes smem, \
                   368 bytes cmem[0], 0 bytes lmem";

        assert_eq!(register_cap(ptx), 128);
        assert!(report_in_assembler_log(log, ptx).is_some_and(|report| report.spills()));
    }

    #[test]
    fn a_kernel_without_a_launch_bound_takes_every_register() {
        assert_eq!(
            register_cap(".visible .entry kernel()\n{"),
            MOST_UNIT_REGISTER_COUNT
        );
        assert_eq!(register_cap(".maxntid 0, 1, 1"), MOST_UNIT_REGISTER_COUNT);
    }

    /// The LLVM backend states its launch bound as `.reqntid`.
    #[test]
    fn a_required_launch_bound_caps_the_registers_too() {
        assert_eq!(register_cap(".reqntid 1024, 1, 1"), 64);
    }

    /// Registers are given to whole warps, a step at a time: 300 units take ten warps' share.
    #[test]
    fn a_unit_share_counts_whole_warps_and_whole_steps() {
        assert_eq!(unit_share_of_block(300), 200);
    }

    /// One step below the cap, a stack is a local array, not a spill.
    #[test]
    fn a_driver_log_one_step_below_the_cap_does_not_spill() {
        let ptx = ".maxntid 512, 1, 1";
        let log = "info    : used 120 registers, used 1 barriers, 32 stack, 0 bytes smem, \
                   368 bytes cmem[0], 0 bytes lmem";

        let report = report_in_assembler_log(log, ptx).expect("the log reports the stack");

        assert!(!report.spills());
    }

    #[test]
    fn a_log_without_function_properties_reports_nothing() {
        assert_eq!(
            report_in_assembler_log("ptxas info    : Used 32 registers", ""),
            None
        );
    }
}
