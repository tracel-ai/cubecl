use crate::compiler::{CudaBackend, CudaCompilationOptions};
use crate::compute::artifact::CudaArtifactCompiler;
use crate::compute::events::{EventProfiler, driver_error, poisons_device};
use crate::compute::modules::{CudaCompiledKernel, CudaModules};
use crate::compute::storage::gpu::GpuResource;
use crate::compute::stream::Stream;
use cubecl_core::{ir::DeviceProperties, prelude::*};
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_environment::backtrace::BackTrace;
use cubecl_server::command::CONNECT_ELEMENT_SIZE;
use cubecl_server::compiler::{ArtifactId, KernelLoader};
use cubecl_server::kernel::CubeKernel;
use cubecl_server::logging::ServerLogger;
use cudarc::driver::DriverError;
use cudarc::driver::result::ctx;
use cudarc::driver::sys::{CUctx_st, CUfunction_attribute, CUlimit, CUstream};
use std::os::raw::c_void;

#[derive(Debug)]
pub struct CudaContext {
    pub context: *mut CUctx_st,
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
    kernels: KernelLoader<CudaModules>,
    /// The options kernels are compiled with.
    compilation_options: CudaCompilationOptions,
    pub profiler: EventProfiler,
    /// The per-thread stack the context was created with, which an explicit cleanup sets back.
    stack_bytes_at_creation: usize,
}

impl CudaContext {
    /// `backend` is which one compiles here; see [`CudaModules::new`].
    ///
    /// An environment switch drops every loaded kernel, so the new
    /// environment's PTX store is filled rather than bypassed. The modules
    /// those kernels named stay resident: nothing calls `cuModuleUnload`, here
    /// or anywhere else in this context, and unloading one a stream still has
    /// queued work against would be unsound. A process that switches
    /// environments a handful of times at startup pays a bounded price; one
    /// that switches repeatedly grows its resident modules without bound — see
    /// [`cubecl_environment::environment::activate`].
    pub fn new(
        compilation_options: CudaCompilationOptions,
        properties: DeviceProperties,
        context: *mut CUctx_st,
        arch: CudaArchitecture,
        backend: CudaBackend,
        comm_stream: CUstream,
        transfer_stream: CUstream,
    ) -> Self {
        let compiler =
            CudaArtifactCompiler::new(properties, compilation_options.clone(), arch, context);

        Self {
            context,
            comm_stream,
            transfer_stream,
            // SAFETY: the context is current. The element is only ever reduced into itself, and
            // nothing reads what that leaves in it.
            connect_element: unsafe {
                cudarc::driver::result::malloc_sync(CONNECT_ELEMENT_SIZE as usize)
            }
            .map(|ptr| GpuResource::new(ptr, core::ptr::null_mut(), CONNECT_ELEMENT_SIZE))
            .expect("Can allocate the element communicators connect over."),
            kernels: KernelLoader::new(CudaModules::new(compiler, backend)),
            compilation_options,
            profiler: EventProfiler::default(),
            stack_bytes_at_creation: ctx::get_limit(CUlimit::CU_LIMIT_STACK_SIZE)
                .expect("A current context should answer its own stack limit."),
        }
    }

    /// The options kernels are compiled with, which the launch path reads
    /// to pass arguments the way the compiled code expects them.
    pub fn compilation_options(&self) -> &CudaCompilationOptions {
        &self.compilation_options
    }

    /// Gives back the local memory launches grew the per-thread stack to.
    ///
    /// A launch that needs a deeper stack than the context holds grows it for every thread the
    /// device keeps resident, and the driver never shrinks it again: one kernel that spills
    /// registers leaves that memory held for the life of the context. Set back, the stack grows
    /// again on the next launch that needs it.
    ///
    /// # Assumptions
    ///
    /// This context is current on the calling thread, and no stream records a graph.
    ///
    /// # Errors
    ///
    /// The driver's, when it refuses to read or set the limit.
    pub fn release_grown_stack(&self) -> Result<(), cubecl_server::driver::DriverError> {
        let stack_bytes = ctx::get_limit(CUlimit::CU_LIMIT_STACK_SIZE)
            .map_err(|err| driver_error("cuCtxGetLimit", err))?;
        if stack_bytes <= self.stack_bytes_at_creation {
            return Ok(());
        }
        ctx::set_limit(CUlimit::CU_LIMIT_STACK_SIZE, self.stack_bytes_at_creation)
            .map_err(|err| driver_error("cuCtxSetLimit", err))
    }

    /// Switches the current CUDA context to this context.
    pub fn unsafe_set_current(&self) -> Result<(), DriverError> {
        // SAFETY: `self.context` is a valid CUDA context obtained from `primary_ctx::retain`
        // during server initialization and remains valid for the server's lifetime.
        unsafe { cudarc::driver::result::ctx::set_current(self.context) }
    }

    /// Loads `kernel`, whose id is `id`, on the device, compiling it first
    /// when no store holds it. A kernel already loaded costs a map lookup.
    pub fn load_kernel(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
        logger: &ServerLogger,
    ) -> Result<CudaCompiledKernel, LaunchError> {
        self.kernels.load(kernel, id, logger)
    }

    /// Compiles every queued kernel now, rather than inside the next launch.
    pub fn compile_queued(&mut self, logger: &ServerLogger) {
        self.kernels.compile_queued(logger);
    }

    /// Queues `kernel` to be compiled with others, by the next kernel
    /// loaded for a launch.
    pub fn queue_kernel(&mut self, kernel: Box<dyn CubeKernel>) {
        self.kernels.enqueue(kernel, ());
    }

    pub fn execute_task(
        &mut self,
        stream: &mut Stream,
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
            .map_err(|err| launch_failed("cuFuncSetAttribute", err))?;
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
            .map_err(|err| launch_failed("cuLaunchKernel", err))?;
        };

        Ok(())
    }
}

/// A refused launch error : maps to a poisoned-device error if that call happened right after
/// a fault.
fn launch_failed(op: &'static str, err: cudarc::driver::DriverError) -> LaunchError {
    match poisons_device(err.0) {
        true => driver_error(op, err).into(),
        false => LaunchError::Unknown {
            reason: format!("{err}"),
            backtrace: BackTrace::capture(),
        },
    }
}
