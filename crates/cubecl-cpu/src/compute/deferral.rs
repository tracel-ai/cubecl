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

/// How long a waiter stays parked before the launches resolve without the streams still
/// expected.
pub const PARK_DELAY: Duration = Duration::from_millis(5);

/// Why waiting launches resolve, which decides the streams the next batch expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    /// Every expected stream parked: the next batch expects every stream this one answered.
    Expected,
    /// The first waiter waited [`PARK_DELAY`]: the next batch expects only the streams that
    /// parked, so a stream that went quiet is not waited for again.
    Delayed,
    /// A call that observes work, or the bound on held launches: the next batch expects every
    /// stream this one answered.
    Forced,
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
/// - [`due`](Self::due) answers [`Resolution::Expected`] once every stream the last resolution
///   answered, and every stream that launched since, has a parked waiter.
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
    /// The streams the last resolution answered, which this batch waits for. Membership Usage.
    expected: HashSet<StreamId>,
    /// The streams that launched since the last resolution, which this batch also waits for.
    /// Membership Usage.
    launched: HashSet<StreamId>,
    /// The streams with a parked waiter. Membership Usage.
    parked_streams: HashSet<StreamId>,
}

impl LaunchDeferrer {
    /// A deferrer with no launch waiting.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that `stream` launched, whether its launch waits or runs, so the batch waits for
    /// it to park too.
    pub fn note_launch(&mut self, stream: StreamId) {
        self.launched.insert(stream);
    }

    /// Keeps `launch` waiting, behind every launch already waiting.
    pub fn defer(&mut self, launch: PendingLaunch) {
        self.launched.insert(launch.stream);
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
        self.parked_streams.insert(waiter.stream);
        self.waiters.push((self.launches.len(), waiter));
    }

    /// Whether the parked waiters resolve at `now`, and why: every expected or launched stream
    /// parked, or the first waiter waited [`PARK_DELAY`]. `None` while no waiter is parked.
    pub fn due(&self, now: Instant) -> Option<Resolution> {
        if self.parked_streams.is_empty() {
            return None;
        }
        if self
            .expected
            .union(&self.launched)
            .all(|stream| self.parked_streams.contains(stream))
        {
            return Some(Resolution::Expected);
        }
        (self.parked_for(now) >= PARK_DELAY).then_some(Resolution::Delayed)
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
            len if len < self.launch_bound() => Backlog::Waiting,
            _ => Backlog::Full,
        }
    }

    /// Whether a waiting launch binds the allocation `binding` names.
    pub fn binds(&self, binding: &BufferBinding) -> bool {
        self.bound.contains(&binding.memory.id())
    }

    /// How many launches may wait: [`MAX_PENDING_LAUNCHES`], or two for each expected stream when
    /// more streams are expected.
    pub fn launch_bound(&self) -> usize {
        MAX_PENDING_LAUNCHES.max(2 * self.expected.len())
    }

    /// The artifacts the waiting launches run, in the order they arrived.
    pub fn ids(&self) -> impl Iterator<Item = &ArtifactId<BufferAlignment>> {
        self.launches.iter().map(|launch| &launch.id)
    }

    /// Moves every waiting launch to the end of `resolving` and every waiter to the end of
    /// `answering`, in the order they arrived, each waiter with the number of launches that
    /// arrived before it, and sets the streams the next batch expects from `resolution`.
    pub fn drain_into(
        &mut self,
        resolving: &mut Vec<PendingLaunch>,
        answering: &mut Vec<(usize, ParkedWaiter)>,
        resolution: Resolution,
    ) {
        self.expected.clear();
        self.expected.extend(self.parked_streams.drain());
        self.expected.extend(
            self.launches
                .iter()
                .map(|launch| launch.stream)
                .filter(|_| resolution != Resolution::Delayed),
        );
        resolving.append(&mut self.launches);
        answering.append(&mut self.waiters);
        self.bound.clear();
        self.launched.clear();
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
        deferrer.drain_into(&mut resolving, &mut Vec::new(), Resolution::Forced);

        assert_eq!(resolving.iter().map(tag).collect::<Vec<_>>(), [0, 1, 2]);
    }

    #[test]
    fn drain_leaves_it_empty() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::new();
        deferrer.defer(launch(0, &[&buffer]));

        deferrer.drain_into(&mut Vec::new(), &mut Vec::new(), Resolution::Forced);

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

    /// A read parked on `stream`, of a buffer of its own.
    fn parked_on(stream: StreamId) -> ParkedWaiter {
        let mut waiter = parked_read(&handle());
        waiter.stream = stream;
        waiter
    }

    /// A deferrer whose last resolution answered `streams`.
    fn expecting(streams: &[StreamId]) -> LaunchDeferrer {
        let mut deferrer = LaunchDeferrer::new();
        let now = Instant::now();
        for stream in streams {
            deferrer.park(parked_on(*stream), now);
        }
        deferrer.drain_into(&mut Vec::new(), &mut Vec::new(), Resolution::Expected);
        deferrer
    }

    fn stream(value: u64) -> StreamId {
        StreamId { value }
    }

    #[test]
    fn due_once_every_expected_stream_parked() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(parked_on(stream(1)), now);
        deferrer.park(parked_on(stream(2)), now);

        assert_eq!(deferrer.due(now), Some(Resolution::Expected));
    }

    #[test]
    fn waits_for_an_expected_stream_missing() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(parked_on(stream(1)), now);

        assert_eq!(deferrer.due(now), None);
    }

    #[test]
    fn the_delay_drops_a_quiet_stream() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(parked_on(stream(1)), now);
        assert_eq!(deferrer.due(now + PARK_DELAY), Some(Resolution::Delayed));

        deferrer.drain_into(&mut Vec::new(), &mut Vec::new(), Resolution::Delayed);
        deferrer.park(parked_on(stream(1)), now);

        assert_eq!(deferrer.due(now), Some(Resolution::Expected));
    }

    #[test]
    fn a_new_stream_joins_the_batch() {
        let mut deferrer = expecting(&[stream(1)]);
        let now = Instant::now();
        deferrer.note_launch(stream(3));
        deferrer.park(parked_on(stream(1)), now);
        assert_eq!(deferrer.due(now), None);

        deferrer.park(parked_on(stream(3)), now);

        assert_eq!(deferrer.due(now), Some(Resolution::Expected));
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
        deferrer.drain_into(&mut Vec::new(), &mut answering, Resolution::Forced);

        assert_eq!(
            answering
                .iter()
                .map(|(after, _)| *after)
                .collect::<Vec<_>>(),
            [0, 2]
        );
        assert_eq!(deferrer.due(now), None);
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
