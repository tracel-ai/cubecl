//! Launches waiting for their kernels to compile, so that the kernels of every stream compile
//! together in one batch.

use std::collections::HashSet;

use cubecl_core::{
    CubeCount,
    server::{BufferBinding, KernelArguments},
};
use cubecl_environment::stream::StreamId;
use cubecl_server::{compiler::ArtifactId, memory_management::ManagedMemoryId};

use crate::compute::{kernel_compiler::BufferAlignment, shared_kernel::SharedKernel};

/// How many launches wait before they resolve without a call asking for their work.
pub const MAX_PENDING_LAUNCHES: usize = 16;

/// One launch, as it arrived, waiting for its kernel.
#[derive(Debug)]
pub struct PendingLaunch {
    /// The kernel, also queued in the loader.
    pub kernel: SharedKernel,
    /// The artifact the launch runs.
    pub id: ArtifactId<BufferAlignment>,
    /// The cubes it runs over.
    pub count: CubeCount,
    /// Its buffers and scalars.
    pub bindings: KernelArguments,
    /// The stream it was issued on.
    pub stream: StreamId,
}

/// How full the deferrer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backlog {
    /// No launch waits.
    Empty,
    /// Launches wait, fewer than [`MAX_PENDING_LAUNCHES`].
    Waiting,
    /// [`MAX_PENDING_LAUNCHES`] launches or more wait.
    Full,
}

/// Keeps the launches waiting for their kernels, in the order they arrived, and answers which
/// calls must resolve them first.
///
/// # Guarantees
///
/// - [`drain_into`](Self::drain_into) yields the launches in the order
///   [`defer`](Self::defer) received them, and leaves the deferrer [`Backlog::Empty`].
/// - [`binds`](Self::binds) is true for every binding whose allocation a waiting launch binds,
///   whatever range of it either names.
#[derive(Debug, Default)]
pub struct LaunchDeferrer {
    /// The waiting launches. Arrival Usage: drained in the order they arrived.
    launches: Vec<PendingLaunch>,
    /// The allocations the waiting launches bind. Membership Usage: asked whether a binding's
    /// allocation is among them.
    bound: HashSet<ManagedMemoryId>,
}

impl LaunchDeferrer {
    /// A deferrer with no launch waiting.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps `launch` waiting, behind every launch already waiting.
    pub fn defer(&mut self, launch: PendingLaunch) {
        self.bound.extend(
            launch
                .bindings
                .resources
                .iter()
                .filter_map(|resource| resource.local_binding())
                .map(|binding| binding.memory.id()),
        );
        self.launches.push(launch);
    }

    /// How many launches wait, against [`MAX_PENDING_LAUNCHES`].
    pub fn backlog(&self) -> Backlog {
        match self.launches.len() {
            0 => Backlog::Empty,
            len if len < MAX_PENDING_LAUNCHES => Backlog::Waiting,
            _ => Backlog::Full,
        }
    }

    /// Whether a waiting launch binds the allocation `binding` names.
    pub fn binds(&self, binding: &BufferBinding) -> bool {
        self.bound.contains(&binding.memory.id())
    }

    /// The artifacts the waiting launches run, in the order they arrived.
    pub fn ids(&self) -> impl Iterator<Item = &ArtifactId<BufferAlignment>> {
        self.launches.iter().map(|launch| &launch.id)
    }

    /// Moves every waiting launch to the end of `resolving`, in the order they arrived.
    pub fn drain_into(&mut self, resolving: &mut Vec<PendingLaunch>) {
        resolving.append(&mut self.launches);
        self.bound.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::shared_kernel::SharedKernel;
    use cubecl_common::device::{DeviceId, ServiceId};
    use cubecl_core::ir::ElemType;
    use cubecl_server::{
        id::KernelId,
        kernel::{CubeKernel, KernelDefinition, KernelMetadata},
        server::{Handle, KernelResource},
    };

    struct Noop;

    impl KernelMetadata for Noop {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>()
        }

        fn address_type(&self) -> ElemType {
            ElemType::UInt(cubecl_core::ir::UIntKind::U32)
        }
    }

    impl CubeKernel for Noop {
        fn define(&self) -> KernelDefinition {
            unreachable!("the test should never define the kernel")
        }
    }

    fn handle() -> Handle {
        Handle::new(
            ServiceId::of::<()>(DeviceId::new(0, 0)),
            StreamId::current(),
            64,
        )
    }

    /// A launch tagged by its cube count, binding `buffers`.
    fn launch(tag: u32, buffers: &[&Handle]) -> PendingLaunch {
        let mut bindings = KernelArguments::default();
        bindings.resources.extend(
            buffers
                .iter()
                .map(|handle| KernelResource::Buffer(handle.to_binding())),
        );
        let kernel = SharedKernel::from(Box::new(Noop) as Box<dyn CubeKernel>);
        PendingLaunch {
            id: ArtifactId {
                kernel: kernel.id(),
                variant: BufferAlignment(64),
            },
            kernel,
            count: CubeCount::Static(tag, 1, 1),
            bindings,
            stream: StreamId::current(),
        }
    }

    fn tag(launch: &PendingLaunch) -> u32 {
        match launch.count {
            CubeCount::Static(tag, _, _) => tag,
            CubeCount::Dynamic(_) => unreachable!("the test should only defer static counts"),
        }
    }

    #[test]
    fn drain_yields_arrival_order() {
        let mut deferrer = LaunchDeferrer::new();
        for index in 0..3 {
            deferrer.defer(launch(index, &[]));
        }

        let mut resolving = Vec::new();
        deferrer.drain_into(&mut resolving);

        assert_eq!(resolving.iter().map(tag).collect::<Vec<_>>(), [0, 1, 2]);
    }

    #[test]
    fn drain_leaves_it_empty() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::new();
        deferrer.defer(launch(0, &[&buffer]));

        deferrer.drain_into(&mut Vec::new());

        assert_eq!(deferrer.backlog(), Backlog::Empty);
        assert!(!deferrer.binds(&buffer.to_binding()));
    }

    #[test]
    fn full_at_the_bound() {
        let mut deferrer = LaunchDeferrer::new();
        for index in 1..MAX_PENDING_LAUNCHES {
            deferrer.defer(launch(index as u32, &[]));
        }
        assert_eq!(deferrer.backlog(), Backlog::Waiting);

        deferrer.defer(launch(0, &[]));

        assert_eq!(deferrer.backlog(), Backlog::Full);
    }

    #[test]
    fn binds_another_view_of_the_same_allocation() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::new();
        deferrer.defer(launch(0, &[&buffer]));

        let view = buffer.clone().offset_start(16).to_binding();

        assert!(deferrer.binds(&view));
    }

    #[test]
    fn binds_ignores_an_unrelated_buffer() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::new();
        deferrer.defer(launch(0, &[&buffer]));

        assert!(!deferrer.binds(&handle().to_binding()));
    }
}
