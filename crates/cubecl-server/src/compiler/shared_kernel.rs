//! Reference-counted handle to a [`CubeKernel`] shared between queues, deferred launches, and
//! worker tasks.

use alloc::{boxed::Box, sync::Arc};
use cubecl_ir::ElemType;

use crate::id::KernelId;
use crate::kernel::{CubeKernel, KernelDefinition, KernelMetadata, PrecompiledSource};

/// A kernel shared by every clone, answering as the kernel it was built from.
///
/// # Guarantees
///
/// Every clone answers [`id`](KernelMetadata::id), [`name`](KernelMetadata::name),
/// [`address_type`](KernelMetadata::address_type), [`define`](CubeKernel::define), and
/// [`source`](CubeKernel::source) as the kernel it was built from.
#[derive(Clone)]
pub struct SharedKernel {
    kernel: Arc<dyn CubeKernel>,
}

impl SharedKernel {
    /// Wraps an already reference-counted kernel.
    pub fn from_arc(kernel: Arc<dyn CubeKernel>) -> Self {
        Self { kernel }
    }

    /// Borrows the underlying kernel.
    pub fn as_kernel(&self) -> &dyn CubeKernel {
        self.kernel.as_ref()
    }

    /// Wraps a clone of this handle in a `Box` for callers taking an owned trait object.
    pub fn to_boxed(&self) -> Box<dyn CubeKernel> {
        Box::new(self.clone())
    }
}

impl From<Box<dyn CubeKernel>> for SharedKernel {
    fn from(kernel: Box<dyn CubeKernel>) -> Self {
        Self {
            kernel: Arc::from(kernel),
        }
    }
}

impl From<Arc<dyn CubeKernel>> for SharedKernel {
    fn from(kernel: Arc<dyn CubeKernel>) -> Self {
        Self::from_arc(kernel)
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
        let shared = SharedKernel::from_arc(Arc::new(Named));
        let kernel = shared.as_kernel();

        assert_eq!(kernel.id(), Named.id());
        assert_eq!(kernel.name(), Named.name());
        assert_eq!(kernel.address_type(), Named.address_type());
        assert!(kernel.source().is_none());
    }
}
