//! One backend stream, and everything that hangs off it.
//!
//! A stream owns its own memory: allocations are per stream, not per device,
//! so a buffer resolves to the stream that created it and nowhere else. What
//! it carries beside the driver handle is the state that has to move in step
//! with the work queued on it — the deferred frees, the capture window, and
//! the per-launch info buffers a capture may not allocate inside.

use cubecl_core::{
    MemoryConfiguration,
    ir::MemoryDeviceProperties,
    server::{BufferBinding, DeviceCaptures, ServerError},
};
use cubecl_server::storage::PINNED_MEMORY_ALIGNMENT;
use cubecl_server::{
    info_memory::{InfoMemory, SlotReuse},
    logging::ServerLogger,
    memory_management::{
        ErrorGraph, FailureId, MemoryAllocationMode, MemoryManagement, MemoryManagementOptions,
        drop_queue::{self, FlushingPolicy, PendingDropQueue},
    },
    stream::{EventStreamSyncer, StreamCapture, Tainter},
};
use std::sync::Arc;

use crate::compute::status::checked;

use crate::compute::{cpu::PinnedMemoryStorage, events::Fence, gpu::GpuStorage};

#[derive(Debug)]
pub struct Stream {
    pub(crate) sys: cubecl_hip_sys::hipStream_t,
    pub memory_management_gpu: MemoryManagement<GpuStorage>,
    pub memory_management_cpu: MemoryManagement<PinnedMemoryStorage>,
    pub drop_queue: drop_queue::PendingDropQueue<Fence>,
    /// This stream's graph capture (see [`StreamCapture`]): its position in
    /// the lifecycle, and the memory its recorded launches were given. Enforces
    /// the ordered `graph_prepare` → `begin_capture` → `end_capture`
    /// transitions and gates the deferral of fenced drop-queue flushes while a
    /// capture is actively recording.
    pub capturing: StreamCapture,
    /// The device memory launches read their info from (shapes, strides,
    /// scalars), on a storage of its own, apart from the memory tensors are
    /// carved from.
    pub info_memory: InfoMemory<GpuStorage>,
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
pub struct HipEventStreamSyncer {
    mem_props: MemoryDeviceProperties,
    mem_config: MemoryConfiguration,
    is_integrated: bool,
    logger: Arc<ServerLogger>,
    /// The device's captures, which every stream this creates takes its capture state from.
    captures: DeviceCaptures,
}

impl EventStreamSyncer for HipEventStreamSyncer {
    type Stream = Stream;
    type Event = Fence;

    fn create_stream(&self) -> Result<Self::Stream, ServerError> {
        // SAFETY: Calling HIP FFI to create a non-blocking stream. The stream handle is
        // initialized by HIP on success (checked below) and stored for the lifetime of
        // this `Stream`.
        let stream = unsafe {
            let mut stream: cubecl_hip_sys::hipStream_t = std::ptr::null_mut();
            let stream_status = cubecl_hip_sys::hipStreamCreateWithFlags(
                &mut stream,
                cubecl_hip_sys::hipStreamNonBlocking,
            );
            checked("hipStreamCreateWithFlags", stream_status)?;
            stream
        };
        // SAFETY: the backend never destroys a stream it created, so `stream` outlives the storage.
        let storage = unsafe { GpuStorage::on_stream(stream) };

        let memory_management_gpu = MemoryManagement::from_configuration(
            storage,
            &self.mem_props,
            self.mem_config.clone(),
            self.logger.clone(),
            MemoryManagementOptions::new("Main GPU Memory"),
        );
        // Pinned CPU memory is a staging pool: under `Adaptive`, periodic cleanup never releases
        // idle arena pages, and a large host-staged transfer leaves the arena page size grown
        // whenever any page stays live across cleanup, causing later small staging reservations
        // to allocate multi-GiB pinned pages via `hipHostMalloc`. `ExclusivePages` sizes each
        // staging page to its own bucket and releases idle pages periodically.
        // The host was never measured, so this pool states no capacity.
        let memory_management_cpu = MemoryManagement::from_configuration(
            PinnedMemoryStorage::new(),
            &MemoryDeviceProperties::new(
                self.mem_props.max_page_size,
                PINNED_MEMORY_ALIGNMENT as u64,
            ),
            MemoryConfiguration::ExclusivePages,
            self.logger.clone(),
            MemoryManagementOptions::new("Pinned CPU Memory").mode(MemoryAllocationMode::Auto),
        );

        Ok(Stream {
            sys: stream,
            memory_management_gpu,
            memory_management_cpu,
            capturing: StreamCapture::new(&self.captures),
            // SAFETY: the backend never destroys a stream it created, so `stream` outlives the
            // storage.
            info_memory: InfoMemory::new(
                unsafe { GpuStorage::on_stream(stream) },
                &self.mem_props,
                SlotReuse::StreamOrdered,
            ),
            drop_queue: PendingDropQueue::new(FlushingPolicy {
                max_staged_count: match self.is_integrated {
                    // Integrated GPUs (APUs) share memory and IOMMU with the CPU.
                    // Flushing more frequently prevents the GPU from reaching 100%
                    // utilization, which avoids transient voltage droops and IOMMU
                    // TLB invalidation races that cause GPU hangs on 0→100% transitions.
                    //
                    // 16 was found empirically to be a good balance between stability
                    // and performance, 32 still exhibited intermittent hangs.
                    //
                    // In practice the performance difference is negligible since integrated
                    // GPUs are typically thermally constrained anyway.
                    true => 16,
                    false => 64,
                },
                // The count above was found stable with flushes that wait on
                // the device, so an integrated GPU keeps waiting on every one.
                max_held_bytes: match self.is_integrated {
                    true => 0,
                    false => FlushingPolicy::default().max_held_bytes,
                },
                ..Default::default()
            }),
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
