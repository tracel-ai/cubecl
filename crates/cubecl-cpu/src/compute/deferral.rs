//! Launches waiting for their kernels to compile, so that the kernels of every stream compile
//! together in one batch.

use std::collections::HashSet;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

use cubecl_common::bytes::Bytes;
use cubecl_core::{
    CubeCount,
    server::{BufferBinding, CopyDescriptor, KernelArguments, ServerError},
};
use cubecl_environment::{future::DynFut, stream::StreamId};
use cubecl_server::{compiler::ArtifactId, memory_management::ManagedMemoryId};

use crate::compute::{kernel_compiler::BufferAlignment, shared_kernel::SharedKernel};

/// How many launches wait before they resolve without a call asking for their work.
pub const MAX_PENDING_LAUNCHES: usize = 16;

/// How many waiters, one per stream blocked on a read or a sync, park before the launches
/// resolve. Never more than [`MAX_PENDING_LAUNCHES`].
pub const PARKED_STREAMS_TRIGGER: usize = 16;

/// How long a waiter stays parked before the launches resolve without more waiters joining.
pub const PARK_DELAY: Duration = Duration::from_millis(5);

/// Whether the parked waiters resolve now: enough of them, or the first has waited long enough.
pub fn parked_due(parked_count: usize, waited: Duration) -> bool {
    parked_count >= PARKED_STREAMS_TRIGGER.min(MAX_PENDING_LAUNCHES) || waited >= PARK_DELAY
}

/// A read or a sync waiting for launches to resolve, and where its answer goes.
#[derive(Debug)]
pub struct ParkedWaiter {
    /// The stream that asked.
    pub stream: StreamId,
    /// What it asked for.
    pub wait: ParkedWait,
}

/// What a parked waiter asked for, with the channel its answer goes through.
#[derive(Debug)]
pub enum ParkedWait {
    /// A read of `descriptors`.
    Read {
        descriptors: Vec<CopyDescriptor>,
        answer: Sender<DynFut<Result<Vec<Bytes>, ServerError>>>,
    },
    /// A sync, with the claim check of `handles`.
    Sync {
        handles: Vec<BufferBinding>,
        answer: Sender<DynFut<Result<(), ServerError>>>,
    },
}

impl ParkedWaiter {
    /// The buffers the waiter reads or checks.
    pub fn bindings(&self) -> impl Iterator<Item = &BufferBinding> {
        let (read, checked) = match &self.wait {
            ParkedWait::Read { descriptors, .. } => (descriptors.as_slice(), [].as_slice()),
            ParkedWait::Sync { handles, .. } => ([].as_slice(), handles.as_slice()),
        };
        read.iter()
            .map(|descriptor| &descriptor.handle)
            .chain(checked)
    }
}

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

/// Keeps the launches waiting for their kernels, and the reads and syncs parked behind them, in
/// the order they arrived, and answers which calls must resolve them first.
///
/// # Guarantees
///
/// - [`drain_into`](Self::drain_into) yields the launches in the order
///   [`defer`](Self::defer) received them, each waiter with the number of launches that arrived
///   before it, and leaves the deferrer [`Backlog::Empty`] with no waiter parked.
/// - [`binds`](Self::binds) is true for every binding whose allocation a waiting launch or a
///   parked waiter binds, whatever range of it either names.
#[derive(Debug, Default)]
pub struct LaunchDeferrer {
    /// The waiting launches. Arrival Usage: drained in the order they arrived.
    launches: Vec<PendingLaunch>,
    /// The parked waiters, each with how many launches arrived before it. Arrival Usage:
    /// drained in the order they parked.
    waiters: Vec<(usize, ParkedWaiter)>,
    /// The allocations the waiting launches and waiters bind. Membership Usage: asked whether a
    /// binding's allocation is among them.
    bound: HashSet<ManagedMemoryId>,
    /// When the first waiter parked, while one is parked.
    first_parked: Option<Instant>,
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

    /// Parks `waiter` behind every launch already waiting, at `now`.
    pub fn park(&mut self, waiter: ParkedWaiter, now: Instant) {
        self.bound
            .extend(waiter.bindings().map(|binding| binding.memory.id()));
        self.first_parked.get_or_insert(now);
        self.waiters.push((self.launches.len(), waiter));
    }

    /// How many waiters are parked.
    pub fn parked_count(&self) -> usize {
        self.waiters.len()
    }

    /// How long the first waiter parked has waited at `now`, zero when none is parked.
    pub fn parked_for(&self, now: Instant) -> Duration {
        self.first_parked
            .map_or(Duration::ZERO, |first| now.saturating_duration_since(first))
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

    /// Moves every waiting launch to the end of `resolving` and every waiter to the end of
    /// `answering`, in the order they arrived, each waiter with the number of launches that
    /// arrived before it.
    pub fn drain_into(
        &mut self,
        resolving: &mut Vec<PendingLaunch>,
        answering: &mut Vec<(usize, ParkedWaiter)>,
    ) {
        resolving.append(&mut self.launches);
        answering.append(&mut self.waiters);
        self.bound.clear();
        self.first_parked = None;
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
        deferrer.drain_into(&mut resolving, &mut Vec::new());

        assert_eq!(resolving.iter().map(tag).collect::<Vec<_>>(), [0, 1, 2]);
    }

    #[test]
    fn drain_leaves_it_empty() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::new();
        deferrer.defer(launch(0, &[&buffer]));

        deferrer.drain_into(&mut Vec::new(), &mut Vec::new());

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

    /// A read of `handle` parked on the current stream, whose answer nobody waits for.
    fn parked_read(handle: &Handle) -> ParkedWaiter {
        let (answer, _) = std::sync::mpsc::channel();
        ParkedWaiter {
            stream: StreamId::current(),
            wait: ParkedWait::Read {
                descriptors: vec![CopyDescriptor::new(
                    handle.to_binding(),
                    [4].into(),
                    [1].into(),
                    1,
                )],
                answer,
            },
        }
    }

    #[test]
    fn parked_due_when_the_count_is_reached() {
        assert!(parked_due(PARKED_STREAMS_TRIGGER, Duration::ZERO));
    }

    #[test]
    fn parked_due_when_the_delay_passed() {
        assert!(parked_due(1, PARK_DELAY));
    }

    #[test]
    fn not_parked_due_otherwise() {
        assert!(!parked_due(1, PARK_DELAY / 2));
    }

    #[test]
    fn drain_orders_waiters_among_launches() {
        let buffer = handle();
        let now = Instant::now();
        let mut deferrer = LaunchDeferrer::new();
        deferrer.park(parked_read(&buffer), now);
        deferrer.defer(launch(0, &[]));
        deferrer.defer(launch(1, &[]));
        deferrer.park(parked_read(&buffer), now);

        let mut answering = Vec::new();
        deferrer.drain_into(&mut Vec::new(), &mut answering);

        assert_eq!(
            answering
                .iter()
                .map(|(after, _)| *after)
                .collect::<Vec<_>>(),
            [0, 2]
        );
        assert_eq!(deferrer.parked_count(), 0);
        assert_eq!(deferrer.parked_for(now + PARK_DELAY), Duration::ZERO);
    }

    #[test]
    fn a_parked_read_binds_its_buffer() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::new();
        deferrer.park(parked_read(&buffer), Instant::now());

        assert!(deferrer.binds(&buffer.to_binding()));
    }
}
