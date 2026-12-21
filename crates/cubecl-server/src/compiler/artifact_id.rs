//! Identifier pairing a kernel with the backend-specific specialization variant a launch needs.

use crate::id::KernelId;

/// Which artifact a launch needs: its kernel, and what the launch adds to it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArtifactId<V> {
    /// The kernel.
    pub kernel: KernelId,
    /// What the launch decides about the artifact that the kernel id does not: the buffer
    /// alignment the code is specialized for, or the binding layout a pipeline is built with.
    /// `()` when the kernel id says everything.
    pub variant: V,
}
