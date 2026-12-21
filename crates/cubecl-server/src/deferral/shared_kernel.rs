//! One kernel reached from two places: the loader's queue, which compiles it, and the launch
//! waiting for it, which runs it.

use alloc::{boxed::Box, sync::Arc};
use cubecl_ir::ElemType;

use crate::id::KernelId;
use crate::kernel::{CubeKernel, KernelDefinition, KernelMetadata, PrecompiledSource};

/// A kernel shared by every clone, answering as the kernel it was built from.
///
/// A launch hands its kernel over as a box, and the loader's queue takes a box of its own, so a
/// launch that waits for its kernel to compile keeps the same kernel through a clone.
///
/// # Guarantees
///
/// Every clone answers [`id`](KernelMetadata::id), [`name`](KernelMetadata::name),
/// [`define`](CubeKernel::define) and [`source`](CubeKernel::source) as the kernel it was built
/// from.
#[derive(Clone)]
pub struct SharedKernel {
    kernel: Arc<dyn CubeKernel>,
}

impl SharedKernel {
    /// A box of another clone, for a caller that takes the kernel by value.
    pub fn to_boxed(&self) -> Box<dyn CubeKernel> {
        Box::new(self.clone())
    }

    /// The kernel, for a caller that only borrows it.
    pub fn as_kernel(&self) -> &dyn CubeKernel {
        self
    }
}

impl From<Box<dyn CubeKernel>> for SharedKernel {
    fn from(kernel: Box<dyn CubeKernel>) -> Self {
        Self {
            kernel: Arc::from(kernel),
        }
    }
}

impl KernelMetadata for SharedKernel {
    fn name(&self) -> &'static str {
        self.kernel.name()
    }

    fn id(&self) -> KernelId {
        self.kernel.id()
    }

    fn address_type(&self) -> ElemType {
        self.kernel.address_type()
    }
}

impl CubeKernel for SharedKernel {
    fn define(&self) -> KernelDefinition {
        self.kernel.define()
    }

    fn source(&self) -> Option<PrecompiledSource> {
        self.kernel.source()
    }
}

impl core::fmt::Debug for SharedKernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SharedKernel")
            .field("name", &self.kernel.name())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kernel only asked who it is.
    struct Named;

    impl KernelMetadata for Named {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>()
        }

        fn address_type(&self) -> ElemType {
            ElemType::UInt(cubecl_ir::UIntKind::U32)
        }
    }

    impl CubeKernel for Named {
        fn define(&self) -> KernelDefinition {
            unreachable!("the test should never define the kernel")
        }
    }

    #[test]
    fn clones_answer_as_their_kernel() {
        let shared = SharedKernel::from(Box::new(Named) as Box<dyn CubeKernel>);
        let boxed = shared.to_boxed();

        assert_eq!(boxed.id(), Named.id());
        assert_eq!(boxed.name(), Named.name());
        assert_eq!(boxed.address_type(), Named.address_type());
        assert!(boxed.source().is_none());
    }

    #[test]
    fn as_kernel_answers_as_the_wrapped_kernel() {
        let shared = SharedKernel::from(Box::new(Named) as Box<dyn CubeKernel>);
        let kernel = shared.as_kernel();

        assert_eq!(kernel.id(), Named.id());
        assert_eq!(kernel.name(), Named.name());
        assert_eq!(kernel.address_type(), Named.address_type());
        assert!(kernel.source().is_none());
    }
}
