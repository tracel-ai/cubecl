//! What the shared [`Command`](cubecl_server::command::Command) cannot do
//! itself: CUDA's four device calls, and where a CUDA stream keeps the state
//! they move in step with.

use crate::compute::context::CudaContext;
use crate::compute::events::{Fence, driver_error, poisons_device};
use crate::compute::modules::CudaCompiledKernel;
use crate::compute::storage::cpu::PinnedMemoryStorage;
use crate::compute::storage::gpu::{GpuResource, GpuStorage};
use crate::compute::stream::{CudaEventStreamSyncer, Stream};
use cubecl_common::bytes::Bytes;
use cubecl_environment::backtrace::BackTrace;
use cubecl_server::command::{CopyLayout, DeviceStream, Driver};
use cubecl_server::id::KernelId;
use cubecl_server::info_memory::InfoMemory;
use cubecl_server::memory_management::drop_queue::PendingDropQueue;
use cubecl_server::memory_management::{ManagedMemoryBinding, MemoryManagement};
use cubecl_server::server::{IoError, LaunchError, ServerError};
use cubecl_server::storage::{PinnedMemoryProvider, StorageAllocator};
use cubecl_server::stream::StreamCapture;
use cudarc::driver::sys::{CUDA_MEMCPY2D_st, CUmemorytype, CUstream_st, cuMemcpy2DAsync_v2};
use std::ffi::c_void;

impl DeviceStream for Stream {
    type Fence = Fence;
    type DeviceStorage = GpuStorage;
    type HostStorage = PinnedMemoryStorage;
    type Signal = *mut CUstream_st;

    fn device_memory(&self) -> &MemoryManagement<GpuStorage> {
        &self.memory_management_gpu
    }

    fn device_memory_mut(&mut self) -> &mut MemoryManagement<GpuStorage> {
        &mut self.memory_management_gpu
    }

    fn host_memory(&mut self) -> &mut MemoryManagement<PinnedMemoryStorage> {
        &mut self.memory_management_cpu
    }

    fn drop_queue(&mut self) -> &mut PendingDropQueue<Fence> {
        &mut self.drop_queue
    }

    fn capturing(&self) -> &StreamCapture {
        &self.capturing
    }

    fn capturing_mut(&mut self) -> &mut StreamCapture {
        &mut self.capturing
    }

    fn info_memory(&self) -> &InfoMemory<GpuStorage> {
        &self.info_memory
    }

    fn info_memory_mut(&mut self) -> &mut InfoMemory<GpuStorage> {
        &mut self.info_memory
    }

    fn signal(&self) -> Self::Signal {
        self.sys
    }

    fn fence(signal: Self::Signal) -> Fence {
        Fence::new(signal)
    }
}

/// CUDA, as the shared command sees it.
pub struct Cuda;

impl Driver for Cuda {
    type Backend = CudaEventStreamSyncer;
    type Stream = Stream;
    type Context = CudaContext;
    /// The driver takes an array of pointers to the arguments, so a tensor-map
    /// descriptor sits in it beside a buffer's device pointer.
    type LaunchArgs = [*mut c_void];
    type Loaded = CudaCompiledKernel;

    unsafe fn pinned_bytes(
        binding: ManagedMemoryBinding,
        resource: <PinnedMemoryStorage as StorageAllocator>::Resource,
        size: usize,
    ) -> Bytes {
        let provider = Box::new(PinnedMemoryProvider::init_owned(
            binding,
            resource.memory,
            resource.context,
        ));
        // SAFETY: the caller guarantees `binding` names initialized memory of
        // at least `size` bytes, within the resource, and the provider never
        // hands it over.
        unsafe { Bytes::from_provider(provider, size) }
    }

    unsafe fn copy_to_host(
        resource: &GpuResource,
        layout: &CopyLayout<'_>,
        bytes: &mut Bytes,
        stream: &Stream,
    ) -> Result<(), IoError> {
        let Some(pitch) = layout.pitch else {
            // SAFETY: the source is contiguous, so one linear copy of exactly
            // the bytes the destination was sized for.
            return unsafe {
                cudarc::driver::result::memcpy_dtoh_async(bytes, resource.ptr, stream.sys)
                    .map_err(|err| copy_failed("memcpy_dtoh_async", err, layout))
            };
        };

        let copy = CUDA_MEMCPY2D_st {
            srcMemoryType: CUmemorytype::CU_MEMORYTYPE_DEVICE,
            srcDevice: resource.ptr,
            srcPitch: pitch.stride_bytes,
            dstMemoryType: CUmemorytype::CU_MEMORYTYPE_HOST,
            dstHost: bytes.as_mut_ptr() as *mut c_void,
            dstPitch: pitch.width_bytes,
            WidthInBytes: pitch.width_bytes,
            Height: pitch.height,
            srcXInBytes: Default::default(),
            srcY: Default::default(),
            srcHost: Default::default(),
            srcArray: Default::default(),
            dstXInBytes: Default::default(),
            dstY: Default::default(),
            dstDevice: Default::default(),
            dstArray: Default::default(),
        };
        // SAFETY: the descriptor is fully initialized from a validated layout,
        // and both sides point at live allocations of the size it names.
        unsafe {
            cuMemcpy2DAsync_v2(&copy, stream.sys)
                .result()
                .map_err(|err| copy_failed("cuMemcpy2DAsync_v2", err, layout))
        }
    }

    unsafe fn copy_to_device(
        resource: &GpuResource,
        layout: &CopyLayout<'_>,
        data: &[u8],
        stream: &Stream,
    ) -> Result<(), IoError> {
        let Some(pitch) = layout.pitch else {
            // The one write the taint bookkeeping cannot record: an oversized
            // copy corrupts whatever pool slice sits past the target, memory
            // no failure ever claimed. Same check as the HIP twin.
            if resource.size < data.len() as u64 {
                return Err(IoError::Unknown {
                    description: alloc::format!(
                        "write of {} bytes exceeds the target buffer of {} bytes",
                        data.len(),
                        resource.size
                    ),
                    backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                });
            }
            // SAFETY: the destination is contiguous, the bound check above
            // covers it, and `data` is a live host slice the caller keeps
            // alive until the stream is synchronized.
            return unsafe {
                cudarc::driver::result::memcpy_htod_async(resource.ptr, data, stream.sys)
                    .map_err(|err| copy_failed("memcpy_htod_async", err, layout))
            };
        };

        let copy = CUDA_MEMCPY2D_st {
            srcMemoryType: CUmemorytype::CU_MEMORYTYPE_HOST,
            srcHost: data.as_ptr() as *const c_void,
            srcPitch: pitch.width_bytes,
            dstMemoryType: CUmemorytype::CU_MEMORYTYPE_DEVICE,
            dstDevice: resource.ptr,
            dstPitch: pitch.stride_bytes,
            WidthInBytes: pitch.width_bytes,
            Height: pitch.height,
            srcXInBytes: Default::default(),
            srcY: Default::default(),
            srcDevice: Default::default(),
            srcArray: Default::default(),
            dstXInBytes: Default::default(),
            dstY: Default::default(),
            dstHost: Default::default(),
            dstArray: Default::default(),
        };
        // SAFETY: the descriptor is fully initialized from a validated layout,
        // and both sides point at live allocations of the size it names.
        unsafe {
            cuMemcpy2DAsync_v2(&copy, stream.sys)
                .result()
                .map_err(|err| copy_failed("cuMemcpy2DAsync_v2", err, layout))
        }
    }

    unsafe fn copy_on_device(
        source: &GpuResource,
        target: &GpuResource,
        queue: <Stream as DeviceStream>::Signal,
    ) -> Result<(), IoError> {
        debug_assert_eq!(source.size, target.size);
        // Empty storage has a null device pointer and nothing to copy.
        if source.size == 0 {
            return Ok(());
        }
        // SAFETY: the caller guarantees two live, same-sized, disjoint device
        // allocations left alone until the stream is synchronized.
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                target.ptr,
                source.ptr,
                source.size as usize,
                queue,
            )
        }
        .map_err(|err| match poisons_device(err.0) {
            true => driver_error("memcpy_dtod_async", err).into(),
            false => IoError::Unknown {
                description: alloc::format!("memcpy_dtod_async failed: {err}"),
                backtrace: BackTrace::capture(),
            },
        })
    }

    fn launch(
        ctx: &mut CudaContext,
        stream: &mut Stream,
        id: &KernelId,
        kernel: &CudaCompiledKernel,
        count: (u32, u32, u32),
        args: &mut [*mut c_void],
    ) -> Result<(), LaunchError> {
        ctx.execute_task(stream, id, kernel, count, args)
    }

    fn wait_outside_streams(ctx: &mut CudaContext) -> Result<(), ServerError> {
        // Collectives and transfers run on streams of their own: one still
        // reading or writing an allocation has to finish before it moves.
        Fence::new(ctx.comm_stream).sync_host()?;
        Fence::new(ctx.transfer_stream).sync_host()
    }
}

/// A driver copy that failed, named alongside the layout it was given.
///
/// The geometry is what makes one of these diagnosable: a refusal on a shape
/// the driver will not take reads very differently from one on a shape it
/// should have.
fn copy_failed(
    op: &'static str,
    err: cudarc::driver::DriverError,
    layout: &CopyLayout<'_>,
) -> IoError {
    // A copy on a poisoned device fails, not because of its layout: report the poisoning,
    // which is what the caller acts on.
    if poisons_device(err.0) {
        return driver_error(op, err).into();
    }
    IoError::Unknown {
        description: format!(
            "CUDA {op} failed: {err}; shape {:?}, strides {:?}, elem_size {}, pitch {:?}",
            layout.shape, layout.strides, layout.elem_size, layout.pitch
        ),
        backtrace: BackTrace::capture(),
    }
}
