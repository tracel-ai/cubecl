use crate::kernel::KernelDefinition;
use crate::poison::DevicePoison;
use alloc::string::{String, ToString};
use cubecl_environment::backtrace::BackTrace;
use thiserror::Error;

/// JIT compilation error.
#[derive(Error, Clone)]
#[cfg_attr(serializable, derive(serde::Serialize, serde::Deserialize))]
pub enum CompilationError {
    /// An instruction isn't supported.
    #[error(
        "An unsupported instruction caused the compilation to fail\nCaused by:\n  {reason}\nBacktrace:\n{backtrace}"
    )]
    UnsupportedInstruction {
        /// The caused of the error.
        reason: String,
        /// The backtrace for this error.
        #[cfg_attr(serializable, serde(skip))]
        backtrace: BackTrace,
    },

    /// A generic compilation error.
    #[error(
        "An error caused the compilation to fail\nCaused by:\n  {reason}\nBacktrace:\n{backtrace}"
    )]
    Generic {
        /// The error context.
        reason: String,
        /// The backtrace for this error.
        #[cfg_attr(serializable, serde(skip))]
        backtrace: BackTrace,
    },
    /// The device was poisoned before the compiled kernel could be loaded onto
    /// it. See [`ServerError::DevicePoisoned`](crate::server::ServerError::DevicePoisoned).
    #[error("The device is poisoned, the kernel could not be loaded\nCaused by:\n  {0}")]
    DevicePoisoned(#[from] DevicePoison),

    /// A generic compilation error.
    #[error(
        "A validation error caused the compilation to fail\nCaused by:\n  {reason}\nBacktrace:\n{backtrace}"
    )]
    Validation {
        /// The error context.
        reason: String,
        /// The backtrace for this error.
        #[cfg_attr(serializable, serde(skip))]
        backtrace: BackTrace,
    },
    /// The kernel's own code panicked while it expanded, an assertion in it included: a defect
    /// in the kernel, where every other variant is a compiler turning it down.
    #[error(
        "Expanding the kernel `{kernel}` panicked\nCaused by:\n  {message}\nBacktrace:\n{backtrace}"
    )]
    ExpansionPanicked {
        /// The kernel that panicked.
        kernel: String,
        /// The panic's message.
        message: String,
        /// The backtrace for this error.
        #[cfg_attr(serializable, serde(skip))]
        backtrace: BackTrace,
    },
    /// The compiled kernel holds more values than the device has registers for, and its
    /// compiler moved some of them to scratch memory. Only a server whose configuration
    /// [refuses register spills](crate::config::compilation::CompilationConfig::refuse_register_spills)
    /// returns it.
    #[error(
        "The kernel `{kernel}` spills registers: its spill stores write {} bytes per unit, within {} bytes of scratch memory per unit",
        report.spill_store_bytes,
        report.scratch_bytes
    )]
    RegisterSpill {
        /// The kernel that spills.
        kernel: String,
        /// What its compiler reported.
        report: SpillReport,
    },
}

/// What a device compiler reported of the registers one compiled kernel spills.
///
/// # Guarantees
///
/// Both fields mean the same on every vendor that reports them, counted over the kernel's code
/// rather than over a run: a spill store in a loop counts once. A kernel whose local arrays live
/// in scratch memory while its registers all fit has no spill store bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(serializable, derive(serde::Serialize, serde::Deserialize))]
pub struct SpillReport {
    /// The bytes the kernel's spill stores write to scratch memory, per unit.
    pub spill_store_bytes: u64,
    /// The scratch memory each unit reserves, for spills, local arrays and its stack together.
    pub scratch_bytes: u64,
}

impl SpillReport {
    /// Whether the compiler moved any register to scratch memory.
    pub fn spills(&self) -> bool {
        self.spill_store_bytes > 0
    }
}

/// Per-kernel resource attributes queried from the GPU driver after loading a module function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(serializable, derive(serde::Serialize, serde::Deserialize))]
pub struct KernelResourceAttributes {
    /// Registers allocated per unit (`NUM_REGS`).
    pub num_regs: u32,
    /// Per-unit local / scratch memory reserved in bytes (`LOCAL_SIZE_BYTES`).
    pub local_size_bytes: usize,
    /// Statically allocated shared memory per cube in bytes (`SHARED_SIZE_BYTES`).
    pub shared_size_bytes: usize,
    /// Maximum units per cube the compiled function allows (`MAX_THREADS_PER_BLOCK`).
    pub max_threads_per_block: u32,
}

impl KernelResourceAttributes {
    /// Rejects a launch configuration whose `cube_dim` exceeds this compiled function's
    /// [`max_threads_per_block`](Self::max_threads_per_block) when the driver reports a positive
    /// limit.
    pub fn validate_cube_dim(
        &self,
        entrypoint: &str,
        cube_dim: cubecl_ir::settings::Dim3,
    ) -> Result<(), CompilationError> {
        let requested = cube_dim.num_elems();
        if self.max_threads_per_block > 0 && requested > self.max_threads_per_block {
            return Err(CompilationError::Generic {
                reason: alloc::format!(
                    "kernel `{entrypoint}` requests {requested} units per cube ({cube_dim:?}), \
                     exceeding its compiled limit of {} ({self})",
                    self.max_threads_per_block
                ),
                backtrace: BackTrace::capture(),
            });
        }
        Ok(())
    }
}

impl core::fmt::Display for KernelResourceAttributes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "regs={}, local_bytes={}, static_shared_bytes={}, max_threads_per_block={}",
            self.num_regs,
            self.local_size_bytes,
            self.shared_size_bytes,
            self.max_threads_per_block
        )
    }
}

#[cfg(test)]
mod resource_attribute_tests {
    use super::*;
    use cubecl_ir::settings::Dim3;

    #[test]
    fn cube_dim_within_compiled_limit_is_accepted() {
        let attrs = KernelResourceAttributes {
            num_regs: 32,
            local_size_bytes: 0,
            shared_size_bytes: 128,
            max_threads_per_block: 256,
        };
        assert!(
            attrs
                .validate_cube_dim("my_kernel", Dim3::new_1d(256))
                .is_ok()
        );
    }

    #[test]
    fn cube_dim_above_compiled_limit_is_refused_with_attributes() {
        let attrs = KernelResourceAttributes {
            num_regs: 96,
            local_size_bytes: 4096,
            shared_size_bytes: 0,
            max_threads_per_block: 256,
        };
        let err = attrs
            .validate_cube_dim("heavy_kernel", Dim3::new_1d(512))
            .expect_err("512 units should exceed compiled max_threads_per_block=256");
        assert!(err.is_refusal());
        let msg = err.to_string();
        assert!(msg.contains("heavy_kernel"), "{msg}");
        assert!(msg.contains("512"), "{msg}");
        assert!(msg.contains("256"), "{msg}");
        assert!(msg.contains("regs=96"), "{msg}");
        assert!(msg.contains("local_bytes=4096"), "{msg}");
    }
}

impl CompilationError {
    /// Whether the device that emitted the error is poisoned.
    pub fn is_device_poisoned(&self) -> bool {
        matches!(self, Self::DevicePoisoned(_))
    }

    /// Whether this is the kernel being turned down, a candidate to drop or a case to skip,
    /// rather than a defect in it to report or something going wrong while building it.
    ///
    /// Every variant is, except two:
    /// - a kernel that panicked while it expanded: a kernel declines a configuration by
    ///   returning an error, so a panic is a bug that skipping would hide;
    /// - a device that died before the module could load.
    pub fn is_refusal(&self) -> bool {
        !matches!(self, Self::ExpansionPanicked { .. }) && !self.is_device_poisoned()
    }
}

impl core::fmt::Debug for CompilationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self}")
    }
}

impl From<pliron::result::Error> for CompilationError {
    fn from(value: pliron::result::Error) -> Self {
        CompilationError::Validation {
            reason: value.to_string(),
            backtrace: BackTrace::capture(),
        }
    }
}

/// Compiles the representation into its own representation that can be formatted into tokens.
pub trait Compiler: Sync + Send + 'static + Clone + core::fmt::Debug {
    /// The representation for the compiled code.
    type Representation: core::fmt::Display;
    /// The compilation options used to configure the compiler
    type CompilationOptions: Send + Default + core::fmt::Debug;

    /// Compiles the [kernel definition](KernelDefinition) into the compiler's representation.
    fn compile(
        &mut self,
        kernel: KernelDefinition,
        compilation_options: &Self::CompilationOptions,
    ) -> Result<Self::Representation, CompilationError>;

    /// What the compiled kernel does with each buffer binding, by buffer
    /// position — the visibility analysis's answer, when the representation
    /// kept it (see [`BufferIOAttr`](crate::kernel::BufferIOAttr)).
    ///
    /// `None` reads as every buffer both read and written, the conservative
    /// direction. A compiler overriding this must answer from the IR
    /// attributes the annotate pass stamped, never from what its shader
    /// language kept — wgpu's shader visibility, for one, is deliberately
    /// forced wider than the kernel's own behavior.
    fn buffer_io(
        _repr: &Self::Representation,
    ) -> Option<alloc::vec::Vec<crate::kernel::BufferIOAttr>> {
        None
    }

    /// The default extension for the runtime's kernel/shader code.
    /// Might change based on which compiler is used.
    fn extension(&self) -> &'static str;

    /// Short identifier of the language this compiler produces, such as
    /// `"wgsl"` or `"cuda"`.
    ///
    /// What a [`PrecompiledSource`](crate::kernel::PrecompiledSource) has to
    /// name to be accepted by this compiler.
    fn lang_tag(&self) -> &'static str;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_without_spill_stores_does_not_spill() {
        let report = SpillReport {
            spill_store_bytes: 0,
            scratch_bytes: 2048,
        };

        assert!(!report.spills());
    }

    #[test]
    fn a_register_spill_is_a_refusal() {
        let refused = CompilationError::RegisterSpill {
            kernel: "matmul".into(),
            report: SpillReport {
                spill_store_bytes: 1188,
                scratch_bytes: 1224,
            },
        };

        assert!(refused.is_refusal());
    }
}
