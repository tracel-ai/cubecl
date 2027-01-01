use alloc::{boxed::Box, string::String};
use core::hash::Hash;
use pliron::derive::format;

use cubecl_ir::{
    ElemType, Scope,
    metadata::Info,
    pliron::value::Value,
    settings::{ExecutionMode, KernelSettings},
};
use serde::{Deserialize, Serialize};

use crate::compiler::CompilationError;
use crate::id::KernelId;
#[cfg(feature = "std")]
use cubecl_environment::backtrace::BackTrace;

/// Implement this trait to create a [kernel definition](KernelDefinition).
pub trait KernelMetadata: core::any::Any + Send + Sync + 'static {
    /// Name of the kernel for debugging.
    fn name(&self) -> &'static str {
        core::any::type_name::<Self>()
    }

    /// Identifier for the kernel, used for caching kernel compilation.
    fn id(&self) -> KernelId;

    /// Type of addresses in this kernel
    fn address_type(&self) -> ElemType;
}

#[allow(missing_docs)]
pub struct KernelDefinition {
    pub body: Scope,
    pub info: Info,
    pub settings: KernelSettings,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
/// Global argument of a kernel.
pub struct KernelArg {
    /// The index of the arg.
    pub id: usize,
    /// The value the argument is bound to.
    pub value: Value,
    /// Whether the argument has metadata.
    pub has_extended_meta: bool,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct ScalarKernelArg {
    pub ty: ElemType,
    pub count: usize,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy, Serialize, Deserialize, Hash)]
#[allow(missing_docs)]
#[format]
pub enum Visibility {
    Uniform,
    Read,
    ReadWrite,
}

/// What a compiled kernel does with each buffer binding, by buffer position.
///
/// The IR owns this concept — the visibility analysis stamps it on the entry
/// function's arguments — so the launch path reads that enum rather than a
/// copy of it that could drift. Re-exported here because a backend reaching
/// for it is holding a `CompiledKernel` (in `cubecl-server`), not an IR
/// context.
pub use cubecl_ir::attributes::BufferIOAttr;

/// A hand-written kernel's own compiled text, standing in for what the
/// compiler would have produced from a [`KernelDefinition`].
///
/// The text goes to the backend as is, so two things the compiler would have
/// settled are the kernel's to settle:
///
/// - `lang` names the language the text is written in, and must equal the
///   [`lang_tag`](crate::compiler::Compiler::lang_tag) of the compiler the
///   client runs. `CompiledKernel::compile` in `cubecl-server` refuses a
///   mismatch, so CUDA C++ handed to a wgpu client is a
///   [`CompilationError`](crate::compiler::CompilationError), not a naga
///   parse error at first launch.
/// - The kernel's [`id`](crate::kernel::KernelMetadata::id) must cover the
///   text, for instance through [`KernelId::info`](crate::id::KernelId::info)
///   with a hash of it. Every compilation cache, in memory and on disk, is
///   keyed by that id and never sees the source, so two kernels with the
///   same id and different text would share one compiled artifact.
///
/// There is no representation to read a dynamic shared memory size from, so
/// a precompiled kernel is launched with none: what it needs, it declares
/// statically in the text.
pub struct PrecompiledSource {
    /// The compiled source, in the target language.
    pub source: String,
    /// The name of the entrypoint within `source`.
    pub entrypoint_name: String,
    /// The language `source` is written in, as the target compiler tags it.
    pub lang: &'static str,
}

/// Kernel that can be defined
pub trait CubeKernel: KernelMetadata {
    /// Define the kernel for compilation
    ///
    /// A backend calls [`define_kernel`] rather than this, so a panic while expanding fails the
    /// launch instead of leaving its outputs unwritten.
    fn define(&self) -> KernelDefinition;

    /// The kernel's own compiled source, for a hand-written kernel that
    /// carries target-language text rather than IR to compile.
    ///
    /// `None`, the default, compiles what [`define`](Self::define) returns.
    fn source(&self) -> Option<PrecompiledSource> {
        None
    }
}

/// A kernel whose execution mode the configured bounds-check policy overrides.
///
/// The id and the expanded settings name the same overriding mode: every compilation cache is
/// keyed by the id, while the compiler reads the settings. Everything else is answered by the
/// kernel being launched, so the artifact remains the one of that kernel in another mode rather
/// than one of this wrapper.
pub(crate) struct CheckModeKernel {
    kernel: Box<dyn CubeKernel>,
    id: KernelId,
}

impl CheckModeKernel {
    /// `kernel` with its execution mode overridden by `mode`.
    pub(crate) fn new(kernel: Box<dyn CubeKernel>, mode: ExecutionMode) -> Self {
        let id = kernel.id().with_mode(mode);
        Self { kernel, id }
    }
}

impl KernelMetadata for CheckModeKernel {
    fn name(&self) -> &'static str {
        self.kernel.name()
    }

    fn id(&self) -> KernelId {
        self.id.clone()
    }

    fn address_type(&self) -> ElemType {
        self.kernel.address_type()
    }
}

impl CubeKernel for CheckModeKernel {
    fn define(&self) -> KernelDefinition {
        let mut definition = self.kernel.define();
        definition.settings.execution_mode = self.id.mode();
        definition
    }

    fn source(&self) -> Option<PrecompiledSource> {
        self.kernel.source()
    }
}

/// `kernel`'s [definition](CubeKernel::define), or the panic its expansion raised, as a
/// [`CompilationError`].
///
/// Expansion runs the kernel's own code, every assertion in it included, and a backend runs it
/// on the device thread inside a launch nobody waits on. A panic there is caught by the device
/// channel and only logged: the launch returns, its outputs are never written, and nothing marks
/// them, so a later read hands back whatever the memory held before. As a [`CompilationError`]
/// the panic takes the path a compiler's refusal takes, and the outputs carry the failure to
/// whoever reads them; as [`ExpansionPanicked`](CompilationError::ExpansionPanicked) it is not
/// a refusal, so a harness that skips refused kernels reports it instead.
///
/// In debug builds, it also checks that the kernel's [id](KernelMetadata::id) names the float
/// contraction and the narrow bindings its definition compiles with: the id is the cache key, so
/// an id that missed either would hand a kernel that turned contraction off the binary of one
/// that allows it, or a binding over 4 GiB the binary that addresses it with 32-bit offsets.
pub fn define_kernel<K: CubeKernel + ?Sized>(
    kernel: &K,
) -> Result<KernelDefinition, CompilationError> {
    let definition = expand_kernel(kernel)?;
    debug_assert_eq!(
        kernel.id().float_contraction(),
        definition.settings.float_contraction,
        "the id of kernel `{}` must name the float contraction its settings ask for, with \
         `KernelId::with_float_contraction`",
        kernel.name(),
    );
    debug_assert_eq!(
        kernel.id().narrow_bindings(),
        definition.settings.narrow_bindings,
        "the id of kernel `{}` must name the narrow bindings its settings mark, with \
         `KernelId::with_narrow_bindings`",
        kernel.name(),
    );
    Ok(definition)
}

/// `kernel`'s definition, or its expansion's panic, as [`define_kernel`] describes.
fn expand_kernel<K: CubeKernel + ?Sized>(kernel: &K) -> Result<KernelDefinition, CompilationError> {
    #[cfg(feature = "std")]
    {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel.define())).map_err(
            |payload| CompilationError::ExpansionPanicked {
                kernel: kernel.name().into(),
                message: crate::panic_message::panic_message(&*payload),
                backtrace: BackTrace::capture(),
            },
        )
    }
    #[cfg(not(feature = "std"))]
    {
        Ok(kernel.define())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_ir::{AddressType, UIntKind, settings::Dim3};

    struct UncheckedKernel;

    impl KernelMetadata for UncheckedKernel {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>().with_mode(ExecutionMode::Unchecked)
        }

        fn address_type(&self) -> ElemType {
            ElemType::UInt(UIntKind::U32)
        }
    }

    impl CubeKernel for UncheckedKernel {
        fn define(&self) -> KernelDefinition {
            let settings = KernelSettings::new(
                Dim3::new_single(),
                ExecutionMode::Unchecked,
                AddressType::U32,
            );
            KernelDefinition {
                body: Scope::root(settings.clone()),
                info: Info::default(),
                settings,
            }
        }
    }

    #[test]
    fn a_check_mode_kernel_rewrites_its_id_and_definition() {
        let kernel = CheckModeKernel::new(Box::new(UncheckedKernel), ExecutionMode::Validate);

        assert_eq!(kernel.id().mode(), ExecutionMode::Validate);
        assert_eq!(
            kernel.define().settings.execution_mode,
            ExecutionMode::Validate
        );
    }

    #[test]
    fn a_check_mode_kernel_answers_as_the_kernel_it_wraps() {
        let expected_id = UncheckedKernel.id().with_mode(ExecutionMode::Checked);
        let kernel = CheckModeKernel::new(Box::new(UncheckedKernel), ExecutionMode::Checked);

        assert_eq!(kernel.id(), expected_id);
        assert_eq!(kernel.name(), UncheckedKernel.name());
        assert_eq!(kernel.address_type(), UncheckedKernel.address_type());
    }
}
