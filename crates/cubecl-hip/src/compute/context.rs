//! The device context: its loaded kernels, its open profiles, and the streams collectives and
//! transfers between devices run on.
//!
//! Compilation is memoized here rather than per stream, because a module is
//! loaded into the context and every stream sharing it can launch from the
//! same one. What a compiled kernel answers for beyond its entry point is
//! which of its bindings it writes, which is what a launch stages its write
//! scope from.

use super::storage::gpu::GpuResource;
use crate::compiler::{HipBackend, HipCompilationOptions};
use crate::compute::artifact::HipArtifactCompiler;
use crate::compute::events::{EventProfiler, Hip};
use crate::compute::modules::{HipCompiledKernel, HipDeviceLoader};
use crate::compute::status::checked;
use crate::compute::stream::Stream;
use cubecl_core::{ir::DeviceProperties, prelude::*};
use cubecl_environment::backtrace::BackTrace;
use cubecl_hip_sys::hipStream_t;
use cubecl_server::command::CONNECT_ELEMENT_SIZE;
use cubecl_server::compiler::{ArtifactId, DirectPreparation, KernelLoader, SharedKernel};
use cubecl_server::device_events::EventApi;
use cubecl_server::kernel::CubeKernel;
use cubecl_server::logging::ServerLogger;
use std::sync::Arc;

#[derive(Debug)]
pub struct HipContext {
    /// The stream collectives run on. Kept on the context so a relocation, which reaches the
    /// context and not the server, can wait on it.
    pub comm_stream: hipStream_t,
    /// The stream transfers between devices run on, apart from the collectives', so neither
    /// queues behind the other.
    pub transfer_stream: hipStream_t,
    /// See [`CollectiveServer::connect_element`](cubecl_server::command::CollectiveServer::connect_element).
    pub connect_element: GpuResource,
    /// The modules loaded on the device, and how to load another.
    kernels: KernelLoader<HipDeviceLoader>,
    pub profiler: EventProfiler,
}

impl HipContext {
    /// `fingerprint` and `backend` name where compiled kernels are stored; see
    /// [`HipDeviceLoader::target_descriptor`].
    ///
    /// An environment switch drops every loaded kernel, so the new
    /// environment's store is filled rather than bypassed. The modules those
    /// kernels named stay resident: nothing calls `hipModuleUnload`, here or
    /// anywhere else in this context, and unloading one a stream still has
    /// queued work against would be unsound. A process that switches
    /// environments a handful of times at startup pays a bounded price; one
    /// that switches repeatedly grows its resident modules without bound — see
    /// [`cubecl_environment::environment::activate`].
    pub fn new(
        compilation_options: HipCompilationOptions,
        properties: DeviceProperties,
        fingerprint: String,
        backend: HipBackend,
        logger: Arc<ServerLogger>,
    ) -> Self {
        let compiler = Arc::new(HipArtifactCompiler::new(properties, compilation_options));
        let target =
            HipDeviceLoader::target_descriptor(&fingerprint, backend, compiler.options().opt_level);
        let kernels = KernelLoader::open(
            compiler,
            Arc::new(DirectPreparation::new()),
            HipDeviceLoader::new(),
            target,
            logger,
        );
        Self {
            comm_stream: Hip::stream_create_non_blocking()
                .expect("the communication stream should be created"),
            transfer_stream: Hip::stream_create_non_blocking()
                .expect("the transfer stream should be created"),
            connect_element: connect_element().expect("the connect element should allocate"),
            kernels,
            profiler: EventProfiler::default(),
        }
    }

    /// The loader every kernel of the device loads through.
    pub fn kernels_mut(&mut self) -> &mut KernelLoader<HipDeviceLoader> {
        &mut self.kernels
    }

    /// Loads `kernel`, whose id is `id`, on the device, compiling it first
    /// when no store holds it. A kernel already loaded costs a map lookup.
    pub fn load_kernel(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
    ) -> Result<HipCompiledKernel, LaunchError> {
        self.kernels.load(kernel, id)
    }

    /// Loads an owned `kernel`, whose id is `id`, on the device, compiling it on the compilation
    /// service when no store holds it.
    pub fn load_owned_kernel(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<()>,
    ) -> Result<HipCompiledKernel, LaunchError> {
        self.kernels.load_owned(kernel, id)
    }

    /// Compiles every queued kernel now, rather than inside the next launch.
    pub fn compile_queued(&mut self) {
        self.kernels.compile_queued();
    }

    /// Executes a task on the given stream.
    pub fn execute_task(
        &mut self,
        stream: &mut Stream,
        kernel_id: &KernelId,
        kernel: &HipCompiledKernel,
        dispatch_count: (u32, u32, u32),
        resources: &[GpuResource],
    ) -> Result<(), LaunchError> {
        let mut bindings = resources
            .iter()
            .map(|memory| memory.binding)
            .collect::<Vec<_>>();

        let cube_dim = kernel.cube_dim;

        // Every argument is ready: a window waiting for this launch starts here.
        self.profiler.launching(stream.sys);

        // SAFETY: `kernel.func` is a valid function handle from a loaded module.
        // `stream.sys` is a valid HIP stream. `bindings` contains valid device pointers
        // for all kernel arguments. The dispatch and cube dimensions are validated by
        // the caller.
        unsafe {
            let status = cubecl_hip_sys::hipModuleLaunchKernel(
                kernel.func,
                dispatch_count.0,
                dispatch_count.1,
                dispatch_count.2,
                cube_dim.x,
                cube_dim.y,
                cube_dim.z,
                // Shared memory is collected into a single buffer, with each shared memory being
                // an offset pointer
                kernel.shared_mem_bytes as u32,
                stream.sys,
                bindings.as_mut_ptr(),
                std::ptr::null_mut(),
            );

            // Out of memory is told apart from the rest because the caller
            // can act on it — reclaim and relaunch — where nothing else here
            // is worth retrying.
            match checked("hipModuleLaunchKernel", status) {
                Ok(()) => Ok(()),
                Err(err) if status == cubecl_hip_sys::hipError_t_hipErrorOutOfMemory => {
                    Err(LaunchError::OutOfMemory {
                        reason: format!(
                            "{err}, launching kernel `{}` ({kernel_id:?}, cube_dim={cube_dim:?}, \
                             dynamic_shared_bytes={}, {})",
                            kernel.entrypoint_name, kernel.shared_mem_bytes, kernel.resources
                        ),
                        backtrace: BackTrace::capture(),
                    })
                }
                Err(err) => Err(LaunchError::Unknown {
                    reason: format!(
                        "{err}, launching kernel `{}` ({kernel_id:?}, cube_dim={cube_dim:?}, \
                         dynamic_shared_bytes={}, {})",
                        kernel.entrypoint_name, kernel.shared_mem_bytes, kernel.resources
                    ),
                    backtrace: BackTrace::capture(),
                }),
            }
        }
    }
}

/// Allocated on the device that is current, which is this context's.
fn connect_element() -> Result<GpuResource, cubecl_server::driver::DriverError> {
    let mut ptr = core::ptr::null_mut();
    // SAFETY: `ptr` is a valid out-pointer. The element is only ever reduced into itself, and
    // nothing reads what that leaves in it.
    let status = unsafe { cubecl_hip_sys::hipMalloc(&mut ptr, CONNECT_ELEMENT_SIZE as usize) };
    checked("hipMalloc", status)?;
    Ok(GpuResource::new(
        ptr,
        core::ptr::null_mut(),
        CONNECT_ELEMENT_SIZE,
    ))
}
