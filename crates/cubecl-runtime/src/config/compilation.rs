use super::debug_info::resolve_debug_info;
use super::{LogLevel, LoggerConfig};
use cubecl_ir::settings::DebugInfo;

/// The debug data the cargo profile asks for: [`LineTables`](DebugInfo::LineTables) when the
/// profile sets `debug`, as `dev` does by default, else [`None`](DebugInfo::None).
pub const PROFILE_DEBUG_INFO: DebugInfo = if cfg!(cubecl_debug_info) {
    DebugInfo::LineTables
} else {
    DebugInfo::None
};

/// How kernels compile: their bounds checks, debug data and dumps, and the threads they compile on.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CompilationConfig {
    /// Where the compilation log goes, and how much it says.
    #[serde(default)]
    pub logger: LoggerConfig<CompilationLogLevel>,
    /// Request caching compiled kernels between runs. Requires server persistence.
    #[serde(default)]
    pub cache: bool,
    /// Controls whether kernel launches enforce bounds checks.
    #[serde(default)]
    pub check_mode: BoundsCheckMode,
    /// How far the CPU runtime carries an f16 intermediate in f32 before rounding it. `None`
    /// chooses by whether the host computes in f16 directly. Other runtimes ignore it.
    #[serde(default)]
    pub f16_evaluation: Option<F16Evaluation>,
    /// Directory for compiler dumps. Each kernel writes its IR after every compiler pass, and
    /// its final source, to a subdirectory named after the kernel. Set by `CUBECL_DEBUG_PLIRON`.
    #[serde(default)]
    #[cfg(feature = "std")]
    pub dump_dir: Option<std::path::PathBuf>,
    /// Log how long each compiler pass takes, at the `info` level. Set by `CUBECL_TIME_PASSES`.
    #[serde(default)]
    pub time_passes: bool,
    /// The most debug data a kernel may carry. `None` keeps what the cargo profile and the kernel
    /// ask for. It can only lower that level. Set by `CUBECL_DEBUG_INFO`.
    #[serde(default)]
    pub debug_info: Option<DebugInfo>,
    /// The format of the debug data in SPIR-V kernels. Set by `CUBECL_SPIRV_DEBUG_FORMAT`.
    #[serde(default)]
    pub spirv_debug_format: SpirvDebugFormat,
    /// A directory for the source text of kernels with full debug data. When no directory on this
    /// computer has the source files of a kernel, cubecl writes the texts into this directory, and
    /// the debug data points to them. `None` writes no files. Set by `CUBECL_SOURCE_CACHE`.
    #[serde(default)]
    #[cfg(feature = "std")]
    pub source_cache: Option<std::path::PathBuf>,
    /// How many threads a server compiles a queue of kernels on — see
    /// [`LaunchMode::Queue`](crate::execution::LaunchMode::Queue). The
    /// queue itself is as long as what was queued; each thread takes the next
    /// kernel as it finishes one. `None` uses every core the process may run
    /// on; a smaller number leaves cores to other work. It does not bound
    /// memory: a batch holds every queued kernel's artifacts until it ends.
    #[serde(default)]
    pub parallelism: Option<usize>,
    /// Whether a kernel whose compiled code spills registers to scratch memory fails to compile
    /// with [`CompilationError::RegisterSpill`](crate::compiler::CompilationError::RegisterSpill)
    /// for every launch. An autotune then drops the candidate as it drops any that fails to
    /// compile, and a launch of the kernel fails. Off by default: a kernel with no candidate that
    /// fits in registers would fail where it now runs slowly, which
    /// [`refuse_register_spills_in_races`](Self::refuse_register_spills_in_races) avoids. Set by
    /// `CUBECL_REFUSE_REGISTER_SPILLS`.
    ///
    /// HIP reports spills for both of its backends, from the code object's metadata, and CUDA
    /// for both of its backends, from the assembler's log. wgpu, Metal and the CPU runtime
    /// report none, so they never refuse a kernel. A CUDA kernel whose stored machine code the
    /// driver refuses is assembled again when it loads, and judged by the stored report.
    ///
    /// Autotune tunes measured with this option on are kept apart from those measured with it
    /// off, so turning it on never serves a winner that spills.
    #[serde(default)]
    pub refuse_register_spills: bool,
    /// Whether a kernel that spills registers fails to compile, as
    /// [`refuse_register_spills`](Self::refuse_register_spills) has it fail, for an autotune
    /// race's warmup of a candidate alone: the run that loads its kernels before the race
    /// measures it. The kernel loads and is stored all the same, and every other launch of it runs
    /// it with its spills. The race places the refused candidate again behind the ones its
    /// estimate, slowed by the spill, now ranks ahead of it, then measures it without a warmup: a
    /// candidate that fits is measured first, a spilling one only where the race still reaches it,
    /// and a race whose every candidate spills measures them all. On by default. Set by
    /// `CUBECL_REFUSE_REGISTER_SPILLS_IN_RACES`.
    ///
    /// Unlike [`refuse_register_spills`](Self::refuse_register_spills), it does not keep its
    /// tunes apart: a winner that spills is measured like any other.
    #[serde(default = "refuse_register_spills_in_races_by_default")]
    pub refuse_register_spills_in_races: bool,
    /// How hard the LLVM backends (CPU, and the LLVM backends of CUDA and HIP) optimize kernels;
    /// the C++ backends, wgpu and Metal compile as they always do. A level other than the default
    /// keeps the compiled kernels, the autotune tables and the measured throughput peaks of the
    /// process apart from those of the default level, whatever the runtime. Set by
    /// `CUBECL_JIT_OPT_LEVEL`, which takes `0`–`3`, `O0`–`O3`, `none`, `fast` or `less`,
    /// `balanced`, `full` or `aggressive`, in any case.
    #[serde(default)]
    pub opt_level: OptimizationLevel,
    /// How `#[cube(launch)]` kernels name their entry points. Set by `CUBECL_KERNEL_NAMES`.
    #[serde(default)]
    pub kernel_names: KernelNames,
}

/// Races refuse a spilling candidate's warmup unless told otherwise: enough to measure the
/// candidates that fit before it.
fn refuse_register_spills_in_races_by_default() -> bool {
    true
}

impl Default for CompilationConfig {
    fn default() -> Self {
        Self {
            logger: Default::default(),
            cache: Default::default(),
            check_mode: Default::default(),
            f16_evaluation: Default::default(),
            #[cfg(feature = "std")]
            dump_dir: Default::default(),
            time_passes: Default::default(),
            debug_info: Default::default(),
            spirv_debug_format: Default::default(),
            #[cfg(feature = "std")]
            source_cache: Default::default(),
            parallelism: Default::default(),
            refuse_register_spills: Default::default(),
            refuse_register_spills_in_races: refuse_register_spills_in_races_by_default(),
            opt_level: Default::default(),
            kernel_names: Default::default(),
        }
    }
}

impl CompilationConfig {
    /// The debug data of a kernel that asks for `requested`: at least [`PROFILE_DEBUG_INFO`], at
    /// most [`debug_info`](Self::debug_info).
    #[must_use]
    pub fn resolve_debug_info(&self, requested: DebugInfo) -> DebugInfo {
        resolve_debug_info(requested, self.debug_info)
    }

    /// How many threads compile at once: the configured count, or every core
    /// the process may run on. Never zero, and one without threads — on wasm
    /// too, whatever is configured, since it cannot spawn them.
    pub fn parallelism(&self) -> usize {
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        let threads = self
            .parallelism
            .unwrap_or_else(|| cubecl_common::device_handle::ProcessCpus::get().parallelism());
        #[cfg(any(not(feature = "std"), target_family = "wasm"))]
        let threads = 1;

        threads.max(1)
    }
}

/// How far an f32 intermediate is allowed to travel before it is rounded back to f16.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum F16Evaluation {
    /// Round after every operation, which is what a GPU does. Where f16 is not native it costs a
    /// convert pair per operation.
    #[serde(rename = "per-operation")]
    PerOperation,
    /// Round where a value is stored, a `let mut` included, or read by anything but arithmetic.
    /// The default where f16 is not native.
    #[default]
    #[serde(rename = "chain")]
    Chain,
    /// Also hold a private f16 variable in f32 where that removes more converts than it adds, so
    /// a running total read often enough inside its loop stays in f16. Costs vector registers, so
    /// a wide kernel may want a narrower line.
    #[serde(rename = "accumulators")]
    Accumulators,
}

impl F16Evaluation {
    /// The mode for a host that does or does not compute in f16 directly. Where it does, a chain
    /// held in f32 only adds converts.
    pub fn for_native_f16(native: bool) -> Self {
        match native {
            true => Self::PerOperation,
            false => Self::Chain,
        }
    }
}

impl core::fmt::Display for F16Evaluation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::PerOperation => "per-operation",
            Self::Chain => "chain",
            Self::Accumulators => "accumulators",
        })
    }
}

/// Optimization level for LLVM JIT compilation (`default<O0>` through `default<O3>`).
///
/// Defaults to [`O3`](Self::O3) for full optimization. Lower levels trade runtime kernel
/// throughput for faster compilation, such as in test suites.
#[derive(
    Default, Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum OptimizationLevel {
    /// No IR optimization (`default<O0>`, `LLVMCodeGenLevelNone`).
    O0,
    /// Fast optimization (`default<O1>`, `LLVMCodeGenLevelLess`).
    O1,
    /// Balanced optimization (`default<O2>`, `LLVMCodeGenLevelDefault`).
    O2,
    /// Full optimization (`default<O3>`, `LLVMCodeGenLevelAggressive`).
    #[default]
    O3,
}

impl OptimizationLevel {
    /// The level's name, as configuration files and cache namespaces write it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::O0 => "O0",
            Self::O1 => "O1",
            Self::O2 => "O2",
            Self::O3 => "O3",
        }
    }

    /// The namespace of compiled kernels or of their measurements stored under `base`, kept
    /// apart for each level that is not the default.
    ///
    /// # Guarantees
    ///
    /// - [`O3`](Self::O3) gives `base` unchanged, so caches written before levels were
    ///   configurable stay readable.
    /// - Any other level gives `base`, `separator` and [`as_str`](Self::as_str): two levels never
    ///   share a namespace.
    pub fn tag_namespace(self, base: &str, separator: char) -> alloc::string::String {
        match self {
            Self::O3 => base.into(),
            level => alloc::format!("{base}{separator}{}", level.as_str()),
        }
    }
}

impl core::fmt::Display for OptimizationLevel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How a `#[cube(launch)]` kernel names its entry point, shown for `fn my_kernel<F: Float>` in
/// module `my_crate::ops`, launched with `f32`. Dumps are filed under the full name in every mode.
#[derive(
    Default, Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum KernelNames {
    /// `my_crate_ops_my_kernel_f_f32_1a2b3c4d`: the type suffixes and a hash of the kernel id.
    #[default]
    #[serde(rename = "full")]
    Full,
    /// `my_crate_ops_my_kernel_f_f32`: the type suffixes alone.
    #[serde(rename = "typed")]
    Typed,
    /// `my_crate_ops_my_kernel`: the module path and function name alone.
    #[serde(rename = "plain")]
    Plain,
}

impl KernelNames {
    /// The mode's name, as configuration files write it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Typed => "typed",
            Self::Plain => "plain",
        }
    }

    /// The namespace of compiled kernels stored under `base`. A compiled kernel holds its entry
    /// point name, so each mode has its own; [`Full`](Self::Full) keeps `base`, so caches written
    /// before the mode existed stay valid.
    pub fn tag_namespace(self, base: &str) -> alloc::string::String {
        match self {
            Self::Full => base.into(),
            names => alloc::format!("{base}-names-{}", names.as_str()),
        }
    }
}

/// The format of the debug data in SPIR-V kernels. A kernel without debug data ignores it.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SpirvDebugFormat {
    /// `NonSemantic` when the device supports it, else `OpLine`.
    #[default]
    #[serde(rename = "auto")]
    Auto,
    /// Core `OpLine`: the line of the innermost `#[cube]` function only. All devices support it.
    #[serde(rename = "op-line")]
    OpLine,
    /// `NonSemantic.Shader.DebugInfo.100`: each inlined `#[cube]` function is a separate frame.
    /// A device without support gets `OpLine`.
    #[serde(rename = "non-semantic")]
    NonSemantic,
}

/// Which launches check their accesses against the bounds of what they read and write.
#[derive(Default, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum BoundsCheckMode {
    #[serde(rename = "enforce")]
    /// Always enforce bounds checks on every kernel launch.
    Enforce,
    #[serde(rename = "validate")]
    /// Always enforce bounds checks on every kernel launch, and validate unchecked kernels for OOB.
    Validate,
    /// Enforce bounds checking on standard launches, but skip checks on
    /// explicitly unchecked launches for better performance.
    #[default]
    #[serde(rename = "auto")]
    Auto,
}

/// How much the compilation log says.
#[derive(Default, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum CompilationLogLevel {
    /// No compilation log is written.
    #[default]
    #[serde(rename = "disabled")]
    Disabled,

    /// Basic compilation information is logged such as when kernels are compiled.
    #[serde(rename = "basic")]
    Basic,

    /// Full compilation details are logged including source code.
    #[serde(rename = "full")]
    Full,
}

impl LogLevel for CompilationLogLevel {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_configured_limit_lowers_debug_data() {
        let config = CompilationConfig {
            debug_info: Some(DebugInfo::LineTables),
            ..Default::default()
        };

        assert_eq!(
            config.resolve_debug_info(DebugInfo::Full),
            DebugInfo::LineTables
        );
    }

    #[test]
    fn at_least_one_thread_compiles() {
        let config = CompilationConfig {
            parallelism: Some(0),
            ..Default::default()
        };

        assert_eq!(config.parallelism(), 1);
    }

    #[test]
    fn a_host_with_native_f16_rounds_per_operation() {
        assert_eq!(
            F16Evaluation::for_native_f16(true),
            F16Evaluation::PerOperation
        );
    }

    #[test]
    fn a_host_without_native_f16_rounds_chains() {
        assert_eq!(F16Evaluation::for_native_f16(false), F16Evaluation::Chain);
    }

    #[cfg(feature = "std")]
    #[test]
    fn register_spills_are_accepted_by_default() {
        let config: crate::config::CubeClRuntimeConfig = toml::from_str("").unwrap();

        assert!(!config.compilation.refuse_register_spills);
    }

    #[cfg(feature = "std")]
    #[test]
    fn races_refuse_register_spills_by_default() {
        let config: crate::config::CubeClRuntimeConfig = toml::from_str("").unwrap();

        assert!(config.compilation.refuse_register_spills_in_races);
    }

    #[test]
    fn races_refuse_register_spills_in_a_default_config() {
        assert!(CompilationConfig::default().refuse_register_spills_in_races);
    }

    #[cfg(feature = "std")]
    #[test]
    fn races_can_accept_register_spills() {
        let config: crate::config::CubeClRuntimeConfig =
            toml::from_str("[compilation]\nrefuse_register_spills_in_races = false").unwrap();

        assert!(!config.compilation.refuse_register_spills_in_races);
    }

    #[cfg(feature = "std")]
    #[test]
    fn register_spills_can_be_refused() {
        let config: crate::config::CubeClRuntimeConfig =
            toml::from_str("[compilation]\nrefuse_register_spills = true").unwrap();

        assert!(config.compilation.refuse_register_spills);
    }

    #[cfg(feature = "std")]
    #[test]
    fn display_writes_the_config_name() {
        for mode in [
            F16Evaluation::PerOperation,
            F16Evaluation::Chain,
            F16Evaluation::Accumulators,
        ] {
            assert_eq!(
                serde_json::to_string(&mode).unwrap(),
                alloc::format!("\"{mode}\"")
            );
        }
    }

    #[test]
    fn opt_level_defaults_to_o3() {
        assert_eq!(
            CompilationConfig::default().opt_level,
            OptimizationLevel::O3
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn opt_level_deserializes_from_toml() {
        let config: crate::config::CubeClRuntimeConfig =
            toml::from_str("[compilation]\nopt_level = \"O1\"").unwrap();

        assert_eq!(config.compilation.opt_level, OptimizationLevel::O1);
    }

    #[cfg(feature = "std")]
    #[test]
    fn opt_level_display_writes_the_config_name() {
        for level in [
            OptimizationLevel::O0,
            OptimizationLevel::O1,
            OptimizationLevel::O2,
            OptimizationLevel::O3,
        ] {
            assert_eq!(
                serde_json::to_string(&level).unwrap(),
                alloc::format!("\"{level}\"")
            );
        }
    }

    #[test]
    fn the_default_level_keeps_its_namespace() {
        assert_eq!(OptimizationLevel::O3.tag_namespace("base", '-'), "base");
    }

    #[cfg(feature = "std")]
    #[test]
    fn kernel_names_deserialize_from_toml() {
        let config =
            |text: &str| -> crate::config::CubeClRuntimeConfig { toml::from_str(text).unwrap() };

        assert_eq!(config("").compilation.kernel_names, KernelNames::Full);
        for names in [KernelNames::Full, KernelNames::Typed, KernelNames::Plain] {
            let text = alloc::format!("[compilation]\nkernel_names = \"{}\"", names.as_str());
            assert_eq!(config(&text).compilation.kernel_names, names);
        }
    }

    #[test]
    fn only_shorter_kernel_names_tag_their_namespace() {
        assert_eq!(KernelNames::Full.tag_namespace("base"), "base");
        assert_eq!(KernelNames::Typed.tag_namespace("base"), "base-names-typed");
        assert_eq!(KernelNames::Plain.tag_namespace("base"), "base-names-plain");
    }

    #[test]
    fn lower_levels_tag_their_namespace() {
        assert_eq!(OptimizationLevel::O0.tag_namespace("base", '-'), "base-O0");
        assert_eq!(OptimizationLevel::O1.tag_namespace("base", '@'), "base@O1");
        assert_eq!(OptimizationLevel::O2.tag_namespace("base", '-'), "base-O2");
    }
}
