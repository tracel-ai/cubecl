//! Crate-private deduplicated queue of unloaded kernels waiting for batch compilation.

use alloc::vec::Drain;
use core::hash::Hash;

use cubecl_environment::collections::HashMap;
use cubecl_runtime::execution::{KernelRegistration, LaunchPurpose};

use super::{ArtifactId, SharedKernel};

/// One queued kernel request awaiting compilation.
pub struct QueuedKernel<V> {
    /// Artifact identifier to compile.
    pub id: ArtifactId<V>,
    /// Owned kernel shared with any deferred launch waiting on it.
    pub kernel: SharedKernel,
    /// Statistics registration captured when the kernel entered the queue.
    pub registration: Option<KernelRegistration>,
    /// Joined launch purpose of every caller that queued this kernel.
    pub purpose: LaunchPurpose,
}

/// Deduplicated queue of unloaded kernels waiting to be compiled in one batch.
pub struct KernelQueuer<V> {
    /// Queued kernels in arrival order. Arrival Usage: pushed at back and drained in full;
    /// Position Usage: indexed via `indices` on purpose join.
    kernels: alloc::vec::Vec<QueuedKernel<V>>,
    /// Maps queued artifact ids to their index in `kernels`. Keyed Usage: O(1) lookup on enqueue.
    indices: HashMap<ArtifactId<V>, usize>,
}

impl<V: Clone + Eq + Hash> KernelQueuer<V> {
    /// Creates an empty kernel queue.
    pub fn new() -> Self {
        Self {
            kernels: alloc::vec::Vec::new(),
            indices: HashMap::new(),
        }
    }

    /// Number of unique unloaded kernels currently queued.
    pub fn queued_count(&self) -> usize {
        self.kernels.len()
    }

    /// Enqueues `item`, assuming its artifact id is absent from this queue.
    pub fn queue(&mut self, item: QueuedKernel<V>) {
        self.indices.insert(item.id.clone(), self.kernels.len());
        self.kernels.push(item);
    }

    /// Joins `purpose` onto an already-queued entry for `id`, returning `true` when `id` was
    /// already queued.
    pub fn join_purpose(&mut self, id: &ArtifactId<V>, purpose: LaunchPurpose) -> bool {
        let Some(&index) = self.indices.get(id) else {
            return false;
        };
        self.kernels[index].purpose = self.kernels[index].purpose.joined(purpose);
        true
    }

    /// Drains all queued kernels in arrival order while retaining backing allocation capacity.
    pub fn drain_all(&mut self) -> Drain<'_, QueuedKernel<V>> {
        self.indices.clear();
        self.kernels.drain(..)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id::KernelId;
    use crate::kernel::{CubeKernel, KernelDefinition, KernelMetadata};
    use alloc::boxed::Box;

    struct Tagged(u32);

    impl KernelMetadata for Tagged {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>().with_info(self.0)
        }

        fn address_type(&self) -> cubecl_ir::ElemType {
            cubecl_ir::ElemType::UInt(cubecl_ir::UIntKind::U32)
        }
    }

    impl CubeKernel for Tagged {
        fn define(&self) -> KernelDefinition {
            unreachable!("the test should never define Tagged")
        }
    }

    fn item(tag: u32, purpose: LaunchPurpose) -> QueuedKernel<()> {
        let kernel = SharedKernel::from(Box::new(Tagged(tag)) as Box<dyn CubeKernel>);
        QueuedKernel {
            id: ArtifactId {
                kernel: kernel.id(),
                variant: (),
            },
            kernel,
            registration: None,
            purpose,
        }
    }

    #[test]
    fn kernel_queuer_deduplicates_and_joins_launch_purpose() {
        let mut queuer = KernelQueuer::new();
        let first = item(1, LaunchPurpose::Race);
        let first_id = first.id.clone();

        assert!(!queuer.join_purpose(&first_id, LaunchPurpose::Work));
        queuer.queue(first);
        queuer.queue(item(2, LaunchPurpose::Race));
        assert_eq!(queuer.queued_count(), 2);

        assert!(queuer.join_purpose(&first_id, LaunchPurpose::Work));
        assert_eq!(queuer.queued_count(), 2);

        let drained: alloc::vec::Vec<_> = queuer.drain_all().collect();
        assert_eq!(queuer.queued_count(), 0);
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].purpose, LaunchPurpose::Work);
        assert_eq!(drained[1].purpose, LaunchPurpose::Race);
    }
}
