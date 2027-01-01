use crate::compute::context::RetainedContext;
use crate::compute::cuda_module::CudaModule;
use crate::compute::{
    events::{Fence, driver_error},
    storage::{cpu::PinnedMemoryStorage, gpu::GpuStorage},
};
use cubecl_core::{
    MemoryConfiguration,
    ir::MemoryDeviceProperties,
    server::{BufferBinding, DeviceCaptures, ServerError},
};
use cubecl_server::driver::DriverError;
use cubecl_server::storage::PINNED_MEMORY_ALIGNMENT;
use cubecl_server::{
    config::streaming::StreamPriority,
    info_memory::{InfoMemory, SlotReuse},
    logging::ServerLogger,
    memory_management::{
        ErrorGraph, FailureId, MemoryManagement, MemoryManagementOptions, drop_queue,
    },
    stream::{EventStreamSyncer, StreamCapture, Tainter},
};
use std::{mem::MaybeUninit, sync::Arc};

#[derive(Debug)]
pub struct Stream {
    pub sys: cudarc::driver::sys::CUstream,
    pub memory_management_gpu: MemoryManagement<GpuStorage>,
    pub memory_management_cpu: MemoryManagement<PinnedMemoryStorage>,
    pub drop_queue: drop_queue::PendingDropQueue<Fence>,
    /// This stream's graph capture (see [`StreamCapture`]): its position in
    /// the lifecycle, and the memory its recorded launches were given. Enforces
    /// the ordered `graph_prepare` → `begin_capture` → `end_capture`
    /// transitions and gates the deferral of fenced drop-queue flushes while a
    /// capture is recording.
    pub capturing: StreamCapture,
    /// The device memory launches read their info from (shapes, strides,
    /// scalars), on a storage of its own, apart from the memory tensors are
    /// carved from.
    pub info_memory: InfoMemory<GpuStorage>,
    /// Loaded CUDA modules launched while this physical stream records a graph, drained into the
    /// server's graph table when capture ends. Arrival Usage: pushed on recording launch, drained
    /// in place on capture end.
    pub capturing_modules: Vec<Arc<CudaModule>>,
}

impl Stream {
    /// Retains `module` for the active capture on this physical stream if it is currently
    /// recording and does not already hold this module.
    pub fn retain_capturing_module(&mut self, module: &Arc<CudaModule>) {
        if !self.capturing.is_recording() {
            return;
        }
        if !self
            .capturing_modules
            .iter()
            .any(|held| Arc::ptr_eq(held, module))
        {
            self.capturing_modules.push(Arc::clone(module));
        }
    }

    /// Moves every module retained during the active capture out of this stream in place.
    pub fn drain_capturing_modules(&mut self) -> Box<[Arc<CudaModule>]> {
        self.capturing_modules.drain(..).collect()
    }
}

impl Tainter for Stream {
    fn failure(&self, binding: &BufferBinding) -> Option<FailureId> {
        self.memory_management_gpu
            .failure(&binding.memory, binding.range())
    }

    fn taint(&mut self, binding: &BufferBinding, failure: FailureId, failures: &mut ErrorGraph) {
        self.memory_management_gpu
            .taint(&binding.memory, binding.range(), failure, failures)
    }

    fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph) {
        self.memory_management_gpu
            .written(&binding.memory, binding.range(), failures)
    }
}

#[derive(new, Debug)]
pub struct CudaEventStreamSyncer {
    mem_props: MemoryDeviceProperties,
    mem_config: MemoryConfiguration,
    logger: Arc<ServerLogger>,
    priority: StreamPriority,
    /// The device's captures, which every stream this creates takes its capture state from.
    captures: DeviceCaptures,
    /// The context every stream's pinned allocations keep alive.
    context: Arc<RetainedContext>,
}

/// Create a non-blocking CUDA stream, applying the requested priority hint.
///
/// `StreamPriority::Default` preserves the historical `cuStreamCreate` path so
/// existing users see no change. `Low`/`High` go through
/// `cuStreamCreateWithPriority` using the device's range as queried via
/// `cuCtxGetStreamPriorityRange`. CUDA convention: lower number = higher
/// priority, so the queried `greatest` is numerically smallest (most
/// aggressive) and `least` is numerically largest (least aggressive). On
/// devices without priority support both values are 0 and CUDA silently
/// ignores the priority argument — equivalent to the default path.
///
/// Both calls require a current CUDA context; callers in this crate always
/// set the context before invoking stream creation.
///
/// # Errors
///
/// Returns a [`DriverError`] when the driver refuses to create the stream, flagged as poisoning
/// the device when the context is poisoned.
pub(crate) fn create_cuda_stream(
    priority: StreamPriority,
) -> Result<cudarc::driver::sys::CUstream, DriverError> {
    use cudarc::driver::sys::{self, CUstream_flags};

    let use_greatest = match priority {
        StreamPriority::Default => {
            return cudarc::driver::result::stream::create(
                cudarc::driver::result::stream::StreamKind::NonBlocking,
            )
            .map_err(|err| driver_error("cuStreamCreate", err));
        }
        StreamPriority::High => true,
        StreamPriority::Low => false,
    };

    // SAFETY: `cuCtxGetStreamPriorityRange` writes through both pointers on
    // success; we only read the locals after `?` confirms success.
    let value = unsafe {
        let mut least: i32 = 0;
        let mut greatest: i32 = 0;
        sys::cuCtxGetStreamPriorityRange(&mut least, &mut greatest)
            .result()
            .map_err(|err| driver_error("cuCtxGetStreamPriorityRange", err))?;
        if use_greatest { greatest } else { least }
    };

    // SAFETY: `cuStreamCreateWithPriority` writes the new stream handle through
    // the out pointer on success; `?` ensures we only `assume_init` on
    // success.
    unsafe {
        let mut stream = MaybeUninit::uninit();
        sys::cuStreamCreateWithPriority(
            stream.as_mut_ptr(),
            CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
            value,
        )
        .result()
        .map_err(|err| driver_error("cuStreamCreateWithPriority", err))?;
        Ok(stream.assume_init())
    }
}

impl EventStreamSyncer for CudaEventStreamSyncer {
    type Stream = Stream;
    type Event = Fence;

    fn create_stream(&self) -> Result<Self::Stream, ServerError> {
        let stream = create_cuda_stream(self.priority)?;

        // SAFETY: the backend never destroys a stream it created, so `stream` outlives the storage.
        let storage = unsafe { GpuStorage::on_stream(stream) };

        let memory_management_gpu = MemoryManagement::from_configuration(
            storage,
            &self.mem_props,
            self.mem_config.clone(),
            self.logger.clone(),
            MemoryManagementOptions::new("Main GPU Memory"),
        );
        // The host was never measured, so this pool states no capacity.
        let memory_management_cpu = MemoryManagement::staging(
            PinnedMemoryStorage::new(self.context.clone()),
            &MemoryDeviceProperties::new(
                self.mem_props.max_page_size,
                PINNED_MEMORY_ALIGNMENT as u64,
            ),
            self.logger.clone(),
            "Pinned CPU Memory",
        );

        Ok(Stream {
            sys: stream,
            memory_management_gpu,
            memory_management_cpu,
            drop_queue: Default::default(),
            capturing: StreamCapture::new(&self.captures),
            // SAFETY: the backend never destroys a stream it created, so `stream` outlives the
            // storage.
            info_memory: InfoMemory::new(
                unsafe { GpuStorage::on_stream(stream) },
                &self.mem_props,
                SlotReuse::StreamOrdered,
            ),
            capturing_modules: Vec::new(),
        })
    }

    fn flush(stream: &mut Self::Stream) -> Self::Event {
        Fence::new(stream.sys)
    }

    fn sync_device(stream: &mut Self::Stream, event: Self::Event) -> Result<(), ServerError> {
        event.sync_device(stream.sys)
    }

    fn sync_host(event: Self::Event) -> Result<(), ServerError> {
        event.sync_host()
    }

    fn capturing_mut(stream: &mut Self::Stream) -> &mut StreamCapture {
        &mut stream.capturing
    }

    fn handle_cursor(stream: &Self::Stream, binding: &BufferBinding) -> u64 {
        // The slice cursor the sync logic compares against the origin stream's `last_synced`
        // to decide whether to wait. A binding never placed falls back to `u64::MAX`,
        // which conservatively forces a wait.
        stream
            .memory_management_gpu
            .get_cursor(binding.memory.clone())
            .unwrap_or(u64::MAX)
    }
}
