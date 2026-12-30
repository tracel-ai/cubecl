use crate::compiler::{CudaBackend, CudaCompilationOptions};
use crate::compute::artifact::CudaArtifactCompiler;
use crate::compute::events::{EventProfiler, driver_error, poisons_device};
use crate::compute::modules::{CudaCompiledKernel, CudaDeviceLoader};
use crate::compute::storage::gpu::GpuResource;
use crate::compute::stream::Stream;
use cubecl_core::{
    ir::{DeviceProperties, nvidia::SmArch},
    prelude::*,
};
use cubecl_environment::backtrace::BackTrace;
use cubecl_server::command::CONNECT_ELEMENT_SIZE;
use cubecl_server::compiler::{ArtifactId, DirectPreparation, KernelLoader, SharedKernel};
use cubecl_server::kernel::CubeKernel;
use cubecl_server::logging::ServerLogger;
use cudarc::driver::DriverError;
use cudarc::driver::result::primary_ctx;
use cudarc::driver::sys::{CUctx_st, CUdevice, CUfunction_attribute, CUresult, CUstream};
use std::os::raw::c_void;
use std::sync::Arc;

#[derive(Debug)]
pub struct CudaContext {
    /// The device's context, shared with every pinned allocation handed out.
    retained: Arc<RetainedContext>,
    /// The stream collectives run on. Kept on the context so a relocation —
    /// which reaches the context, not the server — can wait on it.
    pub comm_stream: CUstream,
    /// The stream transfers between devices run on, apart from the collectives', so neither
    /// queues behind the other.
    pub transfer_stream: CUstream,
    /// One element for a communicator's first `all_reduce`, allocated with the context so that
    /// setting a group up never fails to allocate on one device after joining on the others.
    pub connect_element: GpuResource,
    /// The modules loaded on the device, and how to load another.
    kernels: KernelLoader<CudaDeviceLoader>,
    /// The options kernels are compiled with.
    compilation_options: CudaCompilationOptions,
    pub profiler: EventProfiler,
}

impl CudaContext {
    /// `backend` is which one compiles here; see [`CudaDeviceLoader::target_descriptor`].
    ///
    /// An environment switch drops every loaded kernel, so the new
    /// environment's PTX store is filled rather than bypassed. The modules
    /// those kernels named stay resident: nothing calls `cuModuleUnload`, here
    /// or anywhere else in this context, and unloading one a stream still has
    /// queued work against would be unsound. A process that switches
    /// environments a handful of times at startup pays a bounded price; one
    /// that switches repeatedly grows its resident modules without bound — see
    /// [`cubecl_environment::environment::activate`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        compilation_options: CudaCompilationOptions,
        properties: DeviceProperties,
        retained: Arc<RetainedContext>,
        arch: SmArch,
        backend: CudaBackend,
        comm_stream: CUstream,
        transfer_stream: CUstream,
        logger: Arc<ServerLogger>,
    ) -> Self {
        let compiler = Arc::new(CudaArtifactCompiler::new(
            properties,
            compilation_options.clone(),
            arch,
            Arc::clone(&retained),
        ));
        let target = CudaDeviceLoader::target_descriptor(compiler.target(), backend);
        let loader = CudaDeviceLoader::new(Arc::clone(&compiler));
        let kernels = KernelLoader::open(
            compiler,
            Arc::new(DirectPreparation::new()),
            loader,
            target,
            logger,
        );

        Self {
            retained,
            comm_stream,
            transfer_stream,
            // SAFETY: the context is current. The element is only ever reduced into itself, and
            // nothing reads what that leaves in it.
            connect_element: unsafe {
                cudarc::driver::result::malloc_sync(CONNECT_ELEMENT_SIZE as usize)
            }
            .map(|ptr| GpuResource::new(ptr, core::ptr::null_mut(), CONNECT_ELEMENT_SIZE))
            .expect("the element communicators connect over should allocate"),
            kernels,
            compilation_options,
            profiler: EventProfiler::default(),
        }
    }

    /// The options kernels are compiled with, which the launch path reads
    /// to pass arguments the way the compiled code expects them.
    pub fn compilation_options(&self) -> &CudaCompilationOptions {
        &self.compilation_options
    }

    /// The retain this context is held by, for an allocation that must keep it alive.
    pub fn retained(&self) -> Arc<RetainedContext> {
        self.retained.clone()
    }

    /// Makes this context the calling thread's current CUDA context.
    ///
    /// The server calls it before every command, so a thread already on it
    /// skips the switch. The driver is asked rather than a flag kept here:
    /// code outside the runtime can change the thread's context between two
    /// commands.
    pub fn unsafe_set_current(&self) -> Result<(), DriverError> {
        if cudarc::driver::result::ctx::get_current()? == Some(self.retained.context()) {
            return Ok(());
        }
        // SAFETY: `self.retained` keeps the context alive for as long as `self` is.
        unsafe { cudarc::driver::result::ctx::set_current(self.retained.context()) }
    }

    /// The loader every kernel of the device loads through.
    pub fn kernels_mut(&mut self) -> &mut KernelLoader<CudaDeviceLoader> {
        &mut self.kernels
    }

    /// Loads `kernel`, whose id is `id`, on the device, compiling it first
    /// when no store holds it. A kernel already loaded costs a map lookup.
    pub fn load_kernel(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
    ) -> Result<CudaCompiledKernel, LaunchError> {
        self.kernels.load(kernel, id)
    }

    /// Loads an owned `kernel`, whose id is `id`, on the device, compiling it on the compilation
    /// service when no store holds it.
    pub fn load_owned_kernel(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<()>,
    ) -> Result<CudaCompiledKernel, LaunchError> {
        self.kernels.load_owned(kernel, id)
    }

    /// Compiles every queued kernel now, rather than inside the next launch.
    pub fn compile_queued(&mut self) {
        self.kernels.compile_queued();
    }

    pub fn execute_task(
        &mut self,
        stream: &mut Stream,
        kernel_id: &KernelId,
        kernel: &CudaCompiledKernel,
        dispatch_count: (u32, u32, u32),
        resources: &mut [*mut c_void],
    ) -> Result<(), LaunchError> {
        let cube_dim = kernel.cube_dim;
        // SAFETY: `kernel.func` is a valid function handle from a loaded module.
        // `stream.sys` is a valid CUDA stream. `bindings` contains valid device pointers
        // for all kernel arguments. The dispatch and cube dimensions are validated by
        // the caller.
        unsafe {
            cudarc::driver::result::function::set_function_attribute(
                kernel.func,
                CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                kernel.shared_mem_bytes as i32,
            )
            .map_err(|err| launch_failed("cuFuncSetAttribute", kernel_id, kernel, err))?;
            // Every argument is ready: a window waiting for this launch starts here.
            self.profiler.launching(stream.sys);
            cudarc::driver::result::launch_kernel(
                kernel.func,
                dispatch_count,
                (cube_dim.x, cube_dim.y, cube_dim.z),
                // Shared memory is collected into a single buffer, with each shared memory being
                // an offset pointer
                kernel.shared_mem_bytes as u32,
                stream.sys,
                resources,
            )
            .map_err(|err| launch_failed("cuLaunchKernel", kernel_id, kernel, err))?;
        };

        Ok(())
    }
}

/// Maps a failed CUDA launch call to [`LaunchError`], preserving the driver call name, kernel
/// identity, and loaded resource attributes (and distinguishing out-of-memory from other launch
/// refusals, as HIP does).
fn launch_failed(
    op: &'static str,
    kernel_id: &KernelId,
    kernel: &CudaCompiledKernel,
    err: cudarc::driver::DriverError,
) -> LaunchError {
    if poisons_device(err.0) {
        return driver_error(op, err).into();
    }
    let detail = format!(
        "{op} failed ({err}) launching kernel `{}` ({kernel_id:?}, cube_dim={:?}, \
         dynamic_shared_bytes={}, {})",
        kernel.entrypoint_name, kernel.cube_dim, kernel.shared_mem_bytes, kernel.resources
    );
    if err.0 == CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        LaunchError::OutOfMemory {
            reason: detail,
            backtrace: BackTrace::capture(),
        }
    } else {
        LaunchError::Unknown {
            reason: detail,
            backtrace: BackTrace::capture(),
        }
    }
}

impl Drop for CudaContext {
    /// Destroys the profiler's events and stream before `retained` can release the context they
    /// live in.
    fn drop(&mut self) {
        self.profiler = EventProfiler::default();
    }
}

/// The process's one retain of a device's primary context. Held by the server and pinned
/// allocations. The context is released when the last reference drops. Releasing it destroys
/// everything allocated in it: device and pinned host memory, loaded kernels, streams, etc.
#[derive(Debug)]
pub struct RetainedContext {
    device: CUdevice,
    context: *mut CUctx_st,
}

// SAFETY: a context handle is the driver's, valid on any thread, and nothing here reads through
// it.
unsafe impl Send for RetainedContext {}
// SAFETY: as above; the handle is never written after `retain`.
unsafe impl Sync for RetainedContext {}

impl RetainedContext {
    /// Retains `device`'s primary context, which the driver creates when nothing holds it.
    ///
    /// # Errors
    ///
    /// The driver's, when it refuses the retain.
    pub fn retain(device: CUdevice) -> Result<Self, DriverError> {
        // SAFETY: the retain is released once, when this drops.
        let context = unsafe { primary_ctx::retain(device) }?;
        Ok(Self { device, context })
    }

    /// The context retained.
    pub fn context(&self) -> *mut CUctx_st {
        self.context
    }
}

impl Drop for RetainedContext {
    fn drop(&mut self) {
        // SAFETY: `retain` made one retain of this device's primary context, released here only.
        if let Err(err) = unsafe { primary_ctx::release(self.device) } {
            log::warn!(
                "releasing the primary context of CUDA device {}: {err}",
                self.device
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_server::compiler::KernelResourceAttributes;

    fn dummy_compiled_kernel() -> CudaCompiledKernel {
        CudaCompiledKernel {
            entrypoint_name: "oversized_stack_kernel".to_string(),
            cube_dim: CubeDim::new_1d(256),
            shared_mem_bytes: 1024,
            func: core::ptr::null_mut(),
            resources: KernelResourceAttributes {
                num_regs: 40,
                local_size_bytes: 777_400,
                shared_size_bytes: 0,
                max_threads_per_block: 1024,
            },
            io: None,
        }
    }

    #[test]
    fn launch_failed_names_the_driver_call_kernel_and_resources() {
        let id = KernelId::new::<()>();
        let kernel = dummy_compiled_kernel();
        let err = launch_failed(
            "cuLaunchKernel",
            &id,
            &kernel,
            cudarc::driver::DriverError(CUresult::CUDA_ERROR_INVALID_VALUE),
        );
        let LaunchError::Unknown { reason, .. } = err else {
            panic!("expected LaunchError::Unknown, got {err:?}");
        };
        assert!(reason.contains("cuLaunchKernel"), "{reason}");
        assert!(reason.contains("oversized_stack_kernel"), "{reason}");
        assert!(reason.contains("regs=40"), "{reason}");
        assert!(reason.contains("local_bytes=777400"), "{reason}");
    }

    #[test]
    fn launch_failed_maps_out_of_memory_to_launch_oom() {
        let id = KernelId::new::<()>();
        let kernel = dummy_compiled_kernel();
        let err = launch_failed(
            "cuLaunchKernel",
            &id,
            &kernel,
            cudarc::driver::DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY),
        );
        let LaunchError::OutOfMemory { reason, .. } = err else {
            panic!("expected LaunchError::OutOfMemory, got {err:?}");
        };
        assert!(reason.contains("cuLaunchKernel"), "{reason}");
        assert!(reason.contains("local_bytes=777400"), "{reason}");
    }
}
