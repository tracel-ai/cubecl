//! A runner that dispatches nothing to a device and records what it was asked, behind a real
//! [`KernelLoader`], for the tests of the deferral.

use alloc::{boxed::Box, sync::Arc, vec::Vec};

use cubecl_common::bytes::Bytes;
use cubecl_common::device::{DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId};
use cubecl_common::profile::{Instant as ProfileInstant, ProfileDuration, TimingMethod};
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::collections::HashSet;
use cubecl_environment::{future::DynFut, stream::StreamId};
use cubecl_ir::{
    DeviceIdentity, DeviceProperties, ElemType, HardwareProperties, MemoryDeviceProperties,
    TargetProperties, UIntKind, features::Features,
};

use super::{DeferredRunner, DeferredServer, LoadedOf};
use crate::allocator::ContiguousMemoryLayoutPolicy;
use crate::compiler::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationRecording, CompilationTarget,
    KernelLoader,
};
use crate::execution::{LaunchMode, LaunchPurpose, StatisticsRecorder};
use crate::id::KernelId;
use crate::kernel::{CubeKernel, KernelDefinition, KernelMetadata};
use crate::logging::ServerLogger;
use crate::memory_management::{
    AllocationFailure, AllocationRetry, ManagedMemoryHandle, ManagedMemoryId, MemoryAllocationMode,
    StreamMemoryReport,
};
use crate::server::{
    BufferBinding, CopyDescriptor, CubeCount, DeviceCaptures, IoError, KernelArguments,
    LaunchError, ProfileError, ProfilingToken, Server, ServerCommunication, ServerError,
    ServerStorage, ServerStreamInterop, ServerUtilities,
};
use crate::storage::{BytesResource, BytesStorage, ManagedResource};
use crate::stream::Placement;

/// The variant every fake launch compiles for.
pub const VARIANT: u32 = 64;

/// A kernel named by a number, which lowers to nothing.
pub struct Noop(pub u32);

impl KernelMetadata for Noop {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().with_info(self.0)
    }

    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for Noop {
    fn define(&self) -> KernelDefinition {
        unreachable!("the fake compiler should never define a kernel")
    }
}

/// A kernel the fake compiler refuses to lower.
pub struct Refused;

impl KernelMetadata for Refused {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
    }

    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for Refused {
    fn define(&self) -> KernelDefinition {
        unreachable!("the fake compiler should never define a kernel")
    }
}

/// [`Noop`] `tag`, boxed as a launch hands it over.
pub fn kernel(tag: u32) -> Box<dyn CubeKernel> {
    Box::new(Noop(tag))
}

/// [`Refused`], boxed as a launch hands it over.
pub fn failing_kernel() -> Box<dyn CubeKernel> {
    Box::new(Refused)
}

/// Lowers every kernel but [`Refused`] to nothing.
#[derive(Debug)]
pub struct FakeCompiler;

impl ArtifactCompiler for FakeCompiler {
    type Variant = u32;
    type Lowered = ();
    type Artifact = ();

    fn lower(
        &self,
        kernel: &dyn CubeKernel,
        _id: &ArtifactId<u32>,
        _recording: &mut CompilationRecording,
        _logger: &ServerLogger,
    ) -> Result<(), LaunchError> {
        match kernel.id() == Refused.id() {
            true => Err(LaunchError::Unknown {
                reason: "the fake compiler refuses this kernel".into(),
                backtrace: BackTrace::capture(),
            }),
            false => Ok(()),
        }
    }

    fn finalize(&self, _id: &ArtifactId<u32>, _lowered: ()) -> Result<(), LaunchError> {
        Ok(())
    }
}

/// A device that loads every artifact and stores none.
#[derive(Debug)]
pub struct FakeTarget;

impl CompilationTarget for FakeTarget {
    type Compiler = FakeCompiler;
    type Loaded = ();

    fn info(&self) -> crate::compiler::TargetInfo<'_, FakeCompiler> {
        crate::compiler::TargetInfo {
            compiler: &FakeCompiler,
            persists: false,
            compilation_scope: None,
        }
    }

    fn stored(&mut self, _id: &ArtifactId<u32>) -> Option<()> {
        None
    }

    fn load(&mut self, _id: &ArtifactId<u32>, _artifact: &()) -> Result<(), CompilationError> {
        Ok(())
    }

    fn store(&mut self, _id: &ArtifactId<u32>, _artifact: (), _source: Option<&str>) -> bool {
        false
    }
}

/// What the fake server was asked to do, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// A launch over `CubeCount::Static(tag, ..)`, with the purpose it ran for and whether it
    /// counted into a collector.
    Launch(u32, LaunchPurpose, bool),
    /// A launch that failed, leaving these outputs carrying why.
    Failed(Vec<ManagedMemoryId>),
    /// A read on the stream.
    Read(StreamId),
    /// A sync on the stream.
    Sync(StreamId),
    /// A check on the stream.
    Check(StreamId),
    /// A host write on the stream.
    Write(StreamId),
    /// A launch forwarded with a mode other than `Execute`.
    NonExecute(LaunchMode),
    /// Room made for a refused allocation, retried.
    Reclaim,
    /// A stream-ordered external callback on the stream with `(inputs, outputs)` counts.
    External(StreamId, usize, usize),
}

/// The fake server: records [`Event`]s, loads through a real [`KernelLoader`], and refuses the
/// allocations and panics in the launches its tests ask for.
#[derive(Debug)]
pub struct FakeServer {
    utilities: Arc<ServerUtilities>,
    /// The device's captures, for a test to open one.
    pub captures: DeviceCaptures,
    kernels: KernelLoader<FakeTarget>,
    next_profile_id: u64,
    /// How many times the queued kernels were compiled.
    pub compile_queued_count: usize,
    /// Everything asked, in order.
    pub events: Vec<Event>,
    /// How the next allocation is refused, if it is.
    pub refusal: Option<AllocationRefusal>,
    /// The tag of the launch whose dispatch panics, if any.
    pub panicking: Option<u32>,
    /// Whether a read panics.
    pub panicking_read: bool,
    /// Allocations left unwritten by a failed launch. Membership Usage: checked by `check`.
    failed_buffers: HashSet<ManagedMemoryId>,
}

/// How the fake server refuses its next allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationRefusal {
    /// A refusal that making room fixes.
    Reclaimable,
    /// A refusal no room fixes.
    Final,
}

impl FakeServer {
    /// A fake server whose allocated handles carry `service`.
    pub fn new(service: ServiceId) -> Self {
        let mem_props = MemoryDeviceProperties::new(1024, 4);
        let hardware_props = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: None,
            plane_size_min: 1,
            plane_size_max: 1,
            max_bindings: 16,
            max_shared_memory_size: 0,
            max_cube_count: (1, 1, 1),
            max_units_per_cube: 1,
            max_cube_dim: (1, 1, 1),
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: 4,
            cube_mma_reserved_shared_memory: 0,
        };
        let device_props = DeviceProperties::new(
            Features::default(),
            mem_props,
            hardware_props,
            TimingMethod::System,
            DeviceIdentity::default(),
        );
        let (utilities, captures) = ServerUtilities::init(
            service,
            "fake",
            device_props,
            TargetProperties::default(),
            Arc::new(ServerLogger::default()),
            ContiguousMemoryLayoutPolicy::new(4),
        );
        Self {
            utilities: Arc::new(utilities),
            captures,
            kernels: KernelLoader::new(FakeTarget),
            next_profile_id: 1,
            compile_queued_count: 0,
            events: Vec::new(),
            refusal: None,
            panicking: None,
            panicking_read: false,
            failed_buffers: HashSet::new(),
        }
    }

    /// The service the server's handles carry.
    pub fn service(&self) -> ServiceId {
        self.utilities.service
    }
}

impl DeviceService for FakeServer {
    fn init(device_id: DeviceId) -> Self {
        Self::new(ServiceId::of::<DeferredServer<Self>>(device_id))
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities.clone() as ServerUtilitiesHandle
    }
}

impl ServerCommunication for FakeServer {}

impl ServerStorage for FakeServer {
    type Storage = BytesStorage;

    fn get_resource(
        &mut self,
        _binding: BufferBinding,
        _stream_id: StreamId,
    ) -> Result<ManagedResource<BytesResource>, ServerError> {
        unreachable!("the deferral tests should never read a storage resource")
    }
}

impl Server for FakeServer {
    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.initialize_memory_eagerly(memory, size, stream_id)
    }

    fn logger(&self) -> Arc<ServerLogger> {
        self.utilities.logger.clone()
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    fn read(
        &mut self,
        _descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        assert!(!self.panicking_read, "the read should panic in this test");
        self.events.push(Event::Read(stream_id));
        Box::pin(async { Ok(Vec::new()) })
    }

    fn write(&mut self, _descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        self.events.push(Event::Write(stream_id));
    }

    fn sync(
        &mut self,
        _handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        self.events.push(Event::Sync(stream_id));
        Box::pin(async { Ok(()) })
    }

    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.events.push(Event::Check(stream_id));
        if handles
            .iter()
            .any(|binding| self.failed_buffers.contains(&binding.memory.id()))
        {
            return Err(ServerError::Generic {
                reason: "a launch writing this buffer failed in this test".into(),
                backtrace: BackTrace::capture(),
            });
        }
        Ok(())
    }

    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        // SAFETY: the fake server dispatches nothing to a device.
        unsafe { self.launch_eager(kernel, count, bindings, stream_id, launch_mode) }
    }

    fn flush(&mut self, _stream_id: StreamId) -> Result<(), ServerError> {
        Ok(())
    }

    fn compile_queued(&mut self) {
        self.compile_queued_count += 1;
        let logger = self.utilities.logger.clone();
        self.kernels.compile_queued(&logger);
    }

    fn memory_report(&mut self, _stream_id: StreamId) -> Option<StreamMemoryReport> {
        None
    }

    fn memory_cleanup(&mut self, _stream_id: StreamId) -> Result<(), ServerError> {
        Ok(())
    }

    fn start_profile(&mut self, _stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        let id = self.next_profile_id;
        self.next_profile_id += 1;
        Ok(ProfilingToken { id })
    }

    fn end_profile(
        &mut self,
        _stream_id: StreamId,
        _token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        let now = ProfileInstant::now();
        Ok(ProfileDuration::new_system_time(now, now))
    }

    fn allocation_mode(&mut self, _mode: MemoryAllocationMode, _stream_id: StreamId) {}
}

impl DeferredRunner for FakeServer {
    type Target = FakeTarget;

    fn kernels(&mut self) -> &mut KernelLoader<FakeTarget> {
        &mut self.kernels
    }

    fn variant_for(&self, _bindings: &KernelArguments) -> u32 {
        VARIANT
    }

    fn load_kernel(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<u32>,
    ) -> Result<LoadedOf<Self>, LaunchError> {
        let logger = self.utilities.logger.clone();
        self.kernels.load(kernel, id, &logger)
    }

    unsafe fn dispatch_loaded(
        &mut self,
        _loaded: (),
        _kernel_id: KernelId,
        count: CubeCount,
        _bindings: KernelArguments,
        _stream_id: StreamId,
    ) {
        let tag = match count {
            CubeCount::Static(tag, _, _) => tag,
            CubeCount::Dynamic(_) => u32::MAX,
        };
        assert_ne!(
            self.panicking,
            Some(tag),
            "launch {tag} should panic in this test"
        );
        self.events.push(Event::Launch(
            tag,
            LaunchPurpose::running(),
            StatisticsRecorder::is_current(),
        ));
    }

    fn fail_launch(
        &mut self,
        _error: LaunchError,
        bindings: &KernelArguments,
        _stream_id: StreamId,
    ) {
        let outputs: Vec<ManagedMemoryId> = bindings
            .buffers_written(None)
            .map(|binding| binding.memory.id())
            .collect();
        self.failed_buffers.extend(outputs.iter().copied());
        self.events.push(Event::Failed(outputs));
    }

    fn run_non_execute(
        &mut self,
        _kernel: Box<dyn CubeKernel>,
        _id: ArtifactId<u32>,
        _bindings: KernelArguments,
        _stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        self.events.push(Event::NonExecute(launch_mode));
    }

    fn try_initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), AllocationFailure> {
        let error = || IoError::OutOfMemory {
            size,
            backtrace: BackTrace::capture(),
        };
        match self.refusal.take() {
            None => Ok(()),
            Some(AllocationRefusal::Reclaimable) => {
                Err(AllocationFailure::Reclaimable(AllocationRetry {
                    memory,
                    size_bytes: size,
                    placement: Placement::Pools,
                    stream_id,
                    error: error(),
                }))
            }
            Some(AllocationRefusal::Final) => Err(AllocationFailure::Failed(error().into())),
        }
    }

    fn reclaim_and_initialize(&mut self, _retry: AllocationRetry) -> Result<(), ServerError> {
        self.events.push(Event::Reclaim);
        Ok(())
    }
}

impl ServerStreamInterop for FakeServer {
    type RawStream = StreamId;
    type RawBuffer = BufferBinding;

    unsafe fn enqueue_external<R>(
        &mut self,
        inputs: Vec<BufferBinding>,
        outputs: Vec<BufferBinding>,
        stream_id: StreamId,
        f: impl FnOnce(
            Self::RawStream,
            &[Self::RawBuffer],
            &[Self::RawBuffer],
            bool,
        ) -> Result<R, ServerError>,
    ) -> Result<R, ServerError> {
        self.events
            .push(Event::External(stream_id, inputs.len(), outputs.len()));
        f(stream_id, &inputs, &outputs, false)
    }
}
