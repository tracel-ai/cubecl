//! Metal's half of graph capture: a window's dispatches are recorded instead
//! of encoded, encoded once into an indirect command buffer when it closes,
//! and replayed with a single call.
//!
//! Everything around that — arming the pools, draining the drop queue,
//! pinning what the window touched, claiming what a refused recording would
//! have written — is the shared
//! [`Window`](cubecl_server::command::Window)'s.

use crate::compute::driver::{Metal, MetalBindings};
use crate::compute::pipelines::MetalCompiledKernel;
use crate::compute::stream::{MetalEvent, MetalStream};
use cubecl_server::command::GraphDriver;
use cubecl_server::server::ServerError;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType,
    MTLIndirectComputeCommand, MTLResource, MTLResourceOptions, MTLResourceUsage, MTLSize,
};
use std::cell::Cell;
use std::collections::HashSet;
use std::ptr::NonNull;

/// Where each recorded dispatch's metadata starts in the graph's metadata
/// buffer. Metal binds a buffer at an offset aligned this far whatever the
/// address space the kernel reads it from.
const INFO_ALIGNMENT: usize = 256;

/// Indirect dispatch arguments (`MTLDispatchThreadgroupsIndirectArguments`) for
/// a zero-threadgroup dispatch used to prime the compute encoder.
const ZERO_GRID_ARGUMENTS: [u32; 3] = [0; 3];

/// A dispatch a capture window recorded instead of encoding.
pub struct RecordedDispatch {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    threadgroups: MTLSize,
    threads_per_threadgroup: MTLSize,
    bindings: MetalBindings,
}

impl RecordedDispatch {
    /// The dispatch of `kernel` over `count` threadgroups, given `bindings`.
    pub fn new(
        kernel: &MetalCompiledKernel,
        count: (u32, u32, u32),
        bindings: MetalBindings,
    ) -> Self {
        Self {
            pipeline: kernel.pipeline.clone(),
            threadgroups: MTLSize {
                width: count.0 as usize,
                height: count.1 as usize,
                depth: count.2 as usize,
            },
            threads_per_threadgroup: kernel.threads_per_threadgroup(),
            bindings,
        }
    }

    /// The buffer slots the dispatch binds: its buffers, then its metadata.
    fn bind_count(&self) -> usize {
        self.bindings.buffers.len() + usize::from(!self.bindings.info.is_empty())
    }

    /// The bytes the dispatch's metadata takes in the graph's metadata
    /// buffer: its size, up to the next [`INFO_ALIGNMENT`] boundary.
    fn info_span(&self) -> usize {
        size_of_val(self.bindings.info.as_slice()).next_multiple_of(INFO_ALIGNMENT)
    }

    /// Identity of the `(pipeline, threads_per_threadgroup)` configuration
    /// that must be primed on the compute encoder before replay.
    fn primer_key(
        &self,
    ) -> (
        *const ProtocolObject<dyn MTLComputePipelineState>,
        usize,
        usize,
        usize,
    ) {
        (
            Retained::as_ptr(&self.pipeline),
            self.threads_per_threadgroup.width,
            self.threads_per_threadgroup.height,
            self.threads_per_threadgroup.depth,
        )
    }
}

/// A zero-grid indirect dispatch that primes the compute encoder for one
/// `(pipeline, threads_per_threadgroup)` pair before the indirect command
/// buffer runs.
struct PrimingDispatch {
    pub pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub threads_per_threadgroup: MTLSize,
    /// Representative buffer bindings `(buffer, byte_offset)` indexed by
    /// kernel buffer slot (position usage), bound on the zero-grid dispatch so
    /// Metal API validation sees every slot populated.
    pub buffers: Vec<(Retained<ProtocolObject<dyn MTLBuffer>>, usize)>,
}

impl PrimingDispatch {
    /// Build a priming dispatch from `dispatch` and its optional metadata
    /// buffer binding.
    fn from_dispatch(
        dispatch: &RecordedDispatch,
        info: Option<(&Retained<ProtocolObject<dyn MTLBuffer>>, usize)>,
    ) -> Self {
        let mut buffers: Vec<_> = dispatch
            .bindings
            .buffers
            .iter()
            .map(|resource| (resource.retained(), resource.offset()))
            .collect();
        if let Some((buffer, offset)) = info {
            buffers.push((buffer.clone(), offset));
        }
        Self {
            pipeline: dispatch.pipeline.clone(),
            threads_per_threadgroup: dispatch.threads_per_threadgroup,
            buffers,
        }
    }
}

/// An instantiated graph: its commands, or `None` for a window that recorded
/// no dispatch, whose replay does nothing.
pub struct Executable(Option<Commands>);

/// A graph's commands, in the indirect command buffer they were encoded into
/// and in the one a replay runs, with what running them needs.
///
/// A replay first copies the encoded commands over the ones it runs. Apple's
/// driver runs an indirect command buffer slower the more often it runs it
/// unchanged — a 1.7B model's decode step went from 10 to 23 ms of GPU time
/// over 20 replays — and runs one rewritten before each replay at its first
/// speed. The copy is a blit of the commands alone, a few microseconds.
struct Commands {
    /// Encoded on the host when the graph is instantiated, and never run.
    encoded: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    /// Rewritten from `encoded` by every replay, then run.
    replayed: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    /// Signalled once the last replay has run. A replay on another stream
    /// waits on it: Metal orders work on one queue only, and the next replay
    /// rewrites `replayed` while the last may still be running it — the
    /// order CUDA gives the launches of one graph on any stream.
    last_replay: Cell<Option<MetalEvent>>,
    dispatches: usize,
    /// The bytes the dispatches bind, counted toward the batch a replay
    /// lands in as a launch's are.
    bytes: usize,
    /// Every buffer the commands bind, each once, alive for as long as the
    /// graph can replay.
    _resident: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// The same buffers, as the list a replay declares resident: an encoder
    /// that executes an indirect command buffer sees none of the buffers in
    /// it. Built once; `_resident` keeps every pointer valid.
    declared: Vec<NonNull<ProtocolObject<dyn MTLResource>>>,
    /// One zero-grid priming dispatch per unique
    /// `(pipeline, threads_per_threadgroup)` in the graph (arrival usage);
    /// also keeps every pipeline alive for as long as the commands can run.
    primers: Vec<PrimingDispatch>,
    /// Shared buffer holding [`ZERO_GRID_ARGUMENTS`] for zero-grid indirect
    /// priming dispatches.
    zero_grid: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl Commands {
    /// Encode `recording`, which holds at least one dispatch, into an
    /// indirect command buffer on `device`.
    ///
    /// Each command sets its own pipeline and buffers, and waits on the one
    /// before it: a kernel reads what the previous one wrote, as the stream
    /// it was recorded on would have had it.
    ///
    /// # Errors
    ///
    /// The device's refusal of the command buffer or of the buffer holding
    /// the dispatches' metadata.
    fn encode(
        device: &ProtocolObject<dyn MTLDevice>,
        recording: Vec<RecordedDispatch>,
    ) -> Result<Self, ServerError> {
        objc2::rc::autoreleasepool(|_| Self::encode_inner(device, recording))
    }

    fn encode_inner(
        device: &ProtocolObject<dyn MTLDevice>,
        recording: Vec<RecordedDispatch>,
    ) -> Result<Self, ServerError> {
        let dispatches = recording.len();
        let info = Self::info_buffer(device, &recording)?;
        let zero_grid = Self::zero_grid_buffer(device)?;
        let descriptor = MTLIndirectCommandBufferDescriptor::new();
        descriptor.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
        descriptor.setInheritPipelineState(false);
        descriptor.setInheritBuffers(false);
        descriptor.setMaxKernelBufferBindCount(
            recording
                .iter()
                .map(RecordedDispatch::bind_count)
                .max()
                .unwrap_or(0),
        );
        let new_commands = |storage| {
            // SAFETY: the descriptor describes compute commands only, and the
            // count is the number of commands encoded below.
            unsafe {
                device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                    &descriptor,
                    dispatches,
                    storage,
                )
            }
            .ok_or_else(|| {
                ServerError::graph_state(format!(
                    "Metal refused an indirect command buffer of {dispatches} dispatches"
                ))
            })
        };
        let encoded = new_commands(MTLResourceOptions::StorageModeShared)?;
        let replayed = new_commands(MTLResourceOptions::StorageModePrivate)?;

        let mut bytes = 0;
        let mut resident = Vec::new();
        let mut seen_primers = HashSet::new();
        let mut primers = Vec::new();
        let mut info_offset = 0;
        for (index, dispatch) in recording.iter().enumerate() {
            // SAFETY: `index` is below the command count the buffer was made
            // with.
            let command = unsafe { encoded.indirectComputeCommandAtIndex(index) };
            command.setComputePipelineState(&dispatch.pipeline);
            for (slot, resource) in dispatch.bindings.buffers.iter().enumerate() {
                // SAFETY: the resource is a live slice of its buffer, which
                // `resident` retains.
                unsafe {
                    command.setKernelBuffer_offset_atIndex(
                        resource.buffer(),
                        resource.offset(),
                        slot,
                    )
                };
                bytes += resource.size();
                resident.push(resource.retained());
            }
            let info_binding = info
                .as_ref()
                .filter(|_| !dispatch.bindings.info.is_empty())
                .map(|buffer| {
                    let offset = info_offset;
                    info_offset += dispatch.info_span();
                    (buffer, offset)
                });
            if let Some((buffer, offset)) = info_binding {
                // SAFETY: the offset is where `info_buffer` wrote this
                // dispatch's metadata, and `resident` retains the buffer.
                unsafe {
                    command.setKernelBuffer_offset_atIndex(
                        buffer,
                        offset,
                        dispatch.bindings.buffers.len(),
                    )
                };
            }
            command.concurrentDispatchThreadgroups_threadsPerThreadgroup(
                dispatch.threadgroups,
                dispatch.threads_per_threadgroup,
            );
            command.setBarrier();
            if seen_primers.insert(dispatch.primer_key()) {
                primers.push(PrimingDispatch::from_dispatch(dispatch, info_binding));
            }
        }

        resident.extend(info);
        resident.sort_unstable_by_key(Retained::as_ptr);
        resident.dedup_by_key(|buffer| Retained::as_ptr(buffer));
        let declared = resident
            .iter()
            .map(|buffer| NonNull::from(ProtocolObject::<dyn MTLResource>::from_ref(&**buffer)))
            .collect();
        Ok(Self {
            encoded,
            replayed,
            last_replay: Cell::new(None),
            dispatches,
            bytes,
            _resident: resident,
            declared,
            primers,
            zero_grid,
        })
    }

    /// Prime `encoder` with one zero-grid indirect dispatch per unique
    /// `(pipeline, threads_per_threadgroup)` before executing the indirect
    /// command buffer.
    ///
    /// Because the indirect command buffer sets `inheritPipelineState = false`,
    /// the compute command encoder never observes the pipelines or threadgroup
    /// dimensions encoded inside it. On Apple Silicon, high-register-pressure
    /// kernels dispatched at large threadgroup sizes inside an indirect command
    /// buffer can fault with `kIOGPUCommandBufferCallbackErrorHang` unless the
    /// encoder has first seen each `(pipeline, threads_per_threadgroup)` pair
    /// on the current command buffer. An indirect dispatch over
    /// [`ZERO_GRID_ARGUMENTS`] runs zero threadgroups while still passing Metal
    /// API validation.
    fn prime(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        for primer in &self.primers {
            encoder.setComputePipelineState(&primer.pipeline);
            for (slot, (buffer, offset)) in primer.buffers.iter().enumerate() {
                // SAFETY: `buffer` is retained by `primer` and `offset` is the
                // same valid slice offset encoded into the indirect command
                // buffer.
                unsafe {
                    encoder.setBuffer_offset_atIndex(Some(buffer), *offset, slot);
                }
            }
            // SAFETY: `zero_grid` holds `ZERO_GRID_ARGUMENTS` (`[0, 0, 0]`),
            // and every buffer slot required by `primer.pipeline` is bound
            // above.
            unsafe {
                encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &self.zero_grid,
                    0,
                    primer.threads_per_threadgroup,
                );
            }
        }
    }

    /// A buffer holding [`ZERO_GRID_ARGUMENTS`] for zero-grid indirect priming
    /// dispatches.
    fn zero_grid_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, ServerError> {
        let bytes: &[u8] = bytemuck::cast_slice(&ZERO_GRID_ARGUMENTS);
        // SAFETY: the pointer and length are a live slice, which the device
        // copies into the new buffer.
        unsafe {
            device.newBufferWithBytes_length_options(
                NonNull::from(bytes).cast(),
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| {
            ServerError::graph_state(format!(
                "Metal refused a {} B buffer for indirect command buffer priming",
                bytes.len()
            ))
        })
    }

    /// One buffer holding every dispatch's metadata in recording order, each
    /// at an [`INFO_ALIGNMENT`] boundary; `None` when no dispatch has any.
    ///
    /// The metadata is the graph's own: a launch hands it to the encoder by
    /// value, and an indirect command can only bind a buffer.
    fn info_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
        recording: &[RecordedDispatch],
    ) -> Result<Option<Retained<ProtocolObject<dyn MTLBuffer>>>, ServerError> {
        let size: usize = recording.iter().map(RecordedDispatch::info_span).sum();
        if size == 0 {
            return Ok(None);
        }
        let buffer = device
            .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                ServerError::graph_state(format!(
                    "Metal refused a {size} B buffer for the graph's metadata"
                ))
            })?;
        let base = buffer.contents().as_ptr() as *mut u8;
        let mut offset = 0;
        for dispatch in recording {
            let info: &[u8] = bytemuck::cast_slice(&dispatch.bindings.info);
            // SAFETY: the buffer is fresh, so nothing else reads or writes
            // it, and it was sized for every dispatch's aligned metadata.
            unsafe { std::ptr::copy_nonoverlapping(info.as_ptr(), base.add(offset), info.len()) };
            offset += dispatch.info_span();
        }
        Ok(Some(buffer))
    }
}

impl GraphDriver for Metal {
    type Executable = Executable;

    const HOST_WAIT_VOIDS_CAPTURE: bool = false;

    fn begin(_stream: &mut MetalStream) -> Result<(), ServerError> {
        // Nothing to open on the device: a stream whose capture is recording
        // records its dispatches rather than encoding them.
        Ok(())
    }

    fn instantiate(
        stream: &mut MetalStream,
        doomed: Option<ServerError>,
    ) -> Result<Executable, ServerError> {
        let recording = core::mem::take(&mut stream.recording);
        if let Some(doomed) = doomed {
            return Err(doomed);
        }
        if recording.is_empty() {
            return Ok(Executable(None));
        }
        let device = stream.queue().device();
        Commands::encode(&device, recording).map(|commands| Executable(Some(commands)))
    }

    fn upload(_exec: &Executable, _stream: &mut MetalStream) {
        // Nothing to stage: a replay copies the commands it runs itself.
    }

    fn replay(exec: &Executable, stream: &mut MetalStream) -> Result<(), ServerError> {
        stream.reject_while_recording("replay")?;
        let Some(commands) = &exec.0 else {
            return Ok(());
        };
        let range = NSRange::new(0, commands.dispatches);

        let mut queue = stream.queue();
        if let Some(last) = commands.last_replay.take() {
            last.sync_device(&mut queue);
        }
        let batch = queue.batch();
        // SAFETY: both command buffers were made from the same descriptor for
        // `commands.dispatches` commands, which the range spans.
        unsafe {
            batch
                .blit()
                .copyIndirectCommandBuffer_sourceRange_destination_destinationIndex(
                    &commands.encoded,
                    range,
                    &commands.replayed,
                    0,
                )
        };
        let encoder = batch.compute();
        commands.prime(encoder);
        // SAFETY: every pointer is a buffer the commands retain, and the count
        // is the list's length.
        unsafe {
            encoder.useResources_count_usage(
                NonNull::from(commands.declared.as_slice()).cast(),
                commands.declared.len(),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
        }
        // Declared read so the commands run after the copy that rewrote them.
        encoder.useResource_usage(
            ProtocolObject::from_ref(&*commands.replayed),
            MTLResourceUsage::Read,
        );
        // SAFETY: the commands bind only buffers declared resident above.
        unsafe { encoder.executeCommandsInBuffer_withRange(&commands.replayed, range) };
        // Committed now, as a graph launch is, so the event says when this
        // replay has run.
        commands
            .last_replay
            .set(Some(queue.submit(commands.dispatches, commands.bytes)));
        Ok(())
    }
}
