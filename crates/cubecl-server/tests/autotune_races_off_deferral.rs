//! Alone in its binary: the configuration is loaded once per process.
//!
//! Validates that with `autotune.disable_races = true`, concurrent threads hitting different
//! autotune keys defer their winning kernel launches into [`DeferredServer`] and compile them in
//! parallel in one batch instead of serializing under `exclusive()`, `flush()`, profiling, or
//! `LaunchPurpose::RaceWarmup`.
//!
//! Excluded under `autotune-checks`, which intentionally runs every candidate eagerly under
//! `LaunchPurpose::Race` to cross-check outputs.

#![cfg(all(multi_threading, not(feature = "autotune-checks")))]

use core::time::Duration;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock};

use cubecl_common::bytes::Bytes;
use cubecl_common::device::{DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId};
use cubecl_common::profile::{Instant as ProfileInstant, ProfileDuration, TimingMethod};
use cubecl_environment::future::{DynFut, block_on};
use cubecl_environment::stream::StreamId;
use cubecl_ir::{
    DeviceIdentity, DeviceProperties, ElemType, HardwareProperties, MemoryDeviceProperties,
    TargetProperties, UIntKind, features::Features,
};
use cubecl_server::allocator::ContiguousMemoryLayoutPolicy;
use cubecl_server::client::Client;
use cubecl_server::compiler::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationRecording, DeviceLoader,
    DirectPreparation, KernelLoader, SharedKernel, TargetDescriptor,
};
use cubecl_server::config::{
    CubeClRuntimeConfig, RuntimeConfig, autotune::AutotuneConfig, compilation::CompilationConfig,
};
use cubecl_server::deferral::{DeferredRunner, DeferredServer, LoadedOf};
use cubecl_server::execution::LaunchMode;
use cubecl_server::id::KernelId;
use cubecl_server::kernel::{CubeKernel, KernelDefinition, KernelMetadata};
use cubecl_server::logging::ServerLogger;
use cubecl_server::memory_management::{
    AllocationFailure, AllocationRetry, ManagedMemoryHandle, MemoryAllocationMode,
    StreamMemoryReport,
};
use cubecl_server::server::{
    BufferBinding, CopyDescriptor, CubeCount, KernelArguments, LaunchError, ProfileError,
    ProfilingToken, Server, ServerCommunication, ServerError, ServerStorage, ServerUtilities,
};
use cubecl_server::storage::{BytesResource, BytesStorage, ManagedResource};
use cubecl_server::tune::{LocalTuner, Tunable, TunableSet, TuneGroup};

const WATCHDOG: Duration = Duration::from_secs(5);
const VARIANT: u32 = 1;
const MAX_PAGE_SIZE_BYTES: u64 = 1024;
const MEMORY_ALIGNMENT_BYTES: u64 = 4;

/// Tracks concurrent lowering calls across worker threads so the test can assert parallel batch
/// compilation without deadlocking if a regression serializes compilation.
struct CompileTracker {
    active: AtomicUsize,
    max_concurrent: AtomicUsize,
    lowered: AtomicUsize,
    arrived: Mutex<usize>,
    ready: Condvar,
}

impl CompileTracker {
    pub fn new() -> Self {
        Self {
            active: AtomicUsize::new(0),
            max_concurrent: AtomicUsize::new(0),
            lowered: AtomicUsize::new(0),
            arrived: Mutex::new(0),
            ready: Condvar::new(),
        }
    }

    pub fn track_lower(&self) {
        let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_concurrent.fetch_max(now, Ordering::SeqCst);

        let mut arrived = self.arrived.lock().expect("lock should not be poisoned");
        *arrived += 1;
        if *arrived >= 2 {
            self.ready.notify_all();
        } else {
            drop(
                self.ready
                    .wait_timeout_while(arrived, WATCHDOG, |count| *count < 2)
                    .expect("condvar wait should not fail"),
            );
        }

        self.active.fetch_sub(1, Ordering::SeqCst);
        self.lowered.fetch_add(1, Ordering::SeqCst);
    }
}

fn tracker() -> &'static CompileTracker {
    static TRACKER: OnceLock<CompileTracker> = OnceLock::new();
    TRACKER.get_or_init(CompileTracker::new)
}

struct TaggedKernel(u32);

impl KernelMetadata for TaggedKernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().with_info(self.0)
    }

    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for TaggedKernel {
    fn define(&self) -> KernelDefinition {
        unreachable!("the test compiler should never define a kernel")
    }
}

#[derive(Debug)]
struct ParallelArtifactCompiler;

impl ArtifactCompiler for ParallelArtifactCompiler {
    type Variant = u32;
    type Lowered = ();
    type Artifact = ();
    type Stored = ();

    fn compile_ir(
        &self,
        _kernel: &dyn CubeKernel,
        _id: &ArtifactId<u32>,
        _recording: &mut CompilationRecording,
        _logger: &ServerLogger,
    ) -> Result<(), LaunchError> {
        tracker().track_lower();
        Ok(())
    }

    fn compile_artifact(&self, _id: &ArtifactId<u32>, _lowered: ()) -> Result<(), LaunchError> {
        Ok(())
    }
}

#[derive(Debug)]
struct ParallelDeviceLoader;

impl DeviceLoader for ParallelDeviceLoader {
    type Compiler = ParallelArtifactCompiler;
    type Preparer = DirectPreparation<u32, ()>;
    type Loaded = ();

    fn load(
        &mut self,
        _id: &ArtifactId<u32>,
        _prepared: (),
        _artifact: &(),
    ) -> Result<(), CompilationError> {
        Ok(())
    }
}

#[derive(Debug)]
struct DeferralTestServer {
    utilities: Arc<ServerUtilities>,
    kernels: KernelLoader<ParallelDeviceLoader>,
    next_profile_id: u64,
}

impl DeferralTestServer {
    fn new(service: ServiceId) -> Self {
        let mem_props = MemoryDeviceProperties::new(MAX_PAGE_SIZE_BYTES, MEMORY_ALIGNMENT_BYTES);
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
        let logger = Arc::new(ServerLogger::default());
        let (utilities, _captures) = ServerUtilities::init(
            service,
            "deferral-test",
            device_props,
            TargetProperties::default(),
            Arc::clone(&logger),
            ContiguousMemoryLayoutPolicy::new(MEMORY_ALIGNMENT_BYTES as usize),
        );
        Self {
            utilities: Arc::new(utilities),
            kernels: KernelLoader::open(
                Arc::new(ParallelArtifactCompiler),
                Arc::new(DirectPreparation::new()),
                ParallelDeviceLoader,
                TargetDescriptor::unshared(),
                logger,
            ),
            next_profile_id: 1,
        }
    }
}

impl DeviceService for DeferralTestServer {
    fn init(device_id: DeviceId) -> Self {
        Self::new(ServiceId::of::<DeferredServer<Self>>(device_id))
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities.clone() as ServerUtilitiesHandle
    }
}

impl ServerCommunication for DeferralTestServer {}

impl ServerStorage for DeferralTestServer {
    type Storage = BytesStorage;

    fn get_resource(
        &mut self,
        _binding: BufferBinding,
        _stream_id: StreamId,
    ) -> Result<ManagedResource<BytesResource>, ServerError> {
        unreachable!("this test should never read a storage resource")
    }
}

impl Server for DeferralTestServer {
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
        _stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn write(&mut self, _descriptors: Vec<(CopyDescriptor, Bytes)>, _stream_id: StreamId) {}

    fn sync(
        &mut self,
        _handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        Box::pin(async { Ok(()) })
    }

    fn check(
        &mut self,
        _handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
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
        // SAFETY: this test server dispatches nothing to a device.
        unsafe { self.launch_eager(kernel, count, bindings, stream_id, launch_mode) }
    }

    fn flush(&mut self, _stream_id: StreamId) -> Result<(), ServerError> {
        Ok(())
    }

    fn compile_queued(&mut self) {
        self.kernels.compile_queued();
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

impl DeferredRunner for DeferralTestServer {
    type Target = ParallelDeviceLoader;

    fn kernels(&mut self) -> &mut KernelLoader<ParallelDeviceLoader> {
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
        self.kernels.load(kernel, id)
    }

    fn load_owned_kernel(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<u32>,
    ) -> Result<LoadedOf<Self>, LaunchError> {
        self.kernels.load_owned(kernel, id)
    }

    unsafe fn dispatch_loaded(
        &mut self,
        _loaded: (),
        _kernel_id: KernelId,
        _count: CubeCount,
        _bindings: KernelArguments,
        _stream_id: StreamId,
    ) {
    }

    fn fail_launch(
        &mut self,
        _error: LaunchError,
        _bindings: &KernelArguments,
        _stream_id: StreamId,
    ) {
    }

    fn run_non_execute(
        &mut self,
        _kernel: Box<dyn CubeKernel>,
        _id: ArtifactId<u32>,
        _bindings: KernelArguments,
        _stream_id: StreamId,
        _launch_mode: LaunchMode,
    ) {
    }

    fn try_initialize_memory(
        &mut self,
        _memory: ManagedMemoryHandle,
        _size: u64,
        _stream_id: StreamId,
    ) -> Result<(), AllocationFailure> {
        Ok(())
    }

    fn reclaim_and_initialize(&mut self, _retry: AllocationRetry) -> Result<(), ServerError> {
        Ok(())
    }
}

#[test]
fn with_races_off_concurrent_autotune_keys_compile_in_one_parallel_deferred_batch() {
    CubeClRuntimeConfig::set(CubeClRuntimeConfig {
        autotune: AutotuneConfig {
            disable_cache: true,
            disable_races: true,
            ..Default::default()
        },
        compilation: CompilationConfig {
            parallelism: Some(2),
            ..Default::default()
        },
        ..Default::default()
    });

    let device_id = DeviceId::new(u16::MAX - 2, 0);
    let client = Client::load::<DeferredServer<DeferralTestServer>>(device_id);
    let tuner = Arc::new(LocalTuner::<String, u8>::new("races-off-deferral"));
    let failed_tries = Arc::new(AtomicUsize::new(0));

    let failed_tries_init = failed_tries.clone();
    let group = TuneGroup::<String>::new("ordered", |_| 1);
    let set = tuner.init(&0, move || {
        let failed_tries = failed_tries_init.clone();
        TunableSet::<String, (u32, Client), ()>::new_cloning_inputs(|&(tag, _): &(u32, Client)| {
            tag.to_string()
        })
        .with(
            Tunable::new("declining-first", move |_: (u32, Client)| {
                failed_tries.fetch_add(1, Ordering::Relaxed);
                Err::<(), String>("unsupported".into())
            })
            .group(&group, |_| 2),
        )
        .with(
            Tunable::new("launching-winner", |(tag, client): (u32, Client)| {
                client.launch(
                    Box::new(TaggedKernel(tag)),
                    CubeCount::Static(1, 1, 1),
                    KernelArguments::default(),
                );
                Ok::<(), String>(())
            })
            .group(&group, |_| 1),
        )
    });

    let both_deferred = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        for tag in [10u32, 20u32] {
            let client = client.clone();
            let tuner = tuner.clone();
            let set = set.clone();
            let both_deferred = both_deferred.clone();
            scope.spawn(move || {
                tuner.execute(&0, &client, set.clone(), (tag, client.clone()));
                // Round-trip through the runner without resolving pending launches so both
                // deferred launches are queued before either thread syncs.
                let _ = client.memory_available();
                assert_eq!(tracker().lowered.load(Ordering::SeqCst), 0);
                both_deferred.wait();

                block_on(client.sync()).expect("deferred batch sync should succeed");
            });
        }
    });

    assert_eq!(tracker().max_concurrent.load(Ordering::SeqCst), 2);
    assert_eq!(tracker().lowered.load(Ordering::SeqCst), 2);
    assert_eq!(failed_tries.load(Ordering::Relaxed), 2);
}
