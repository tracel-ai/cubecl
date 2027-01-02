use crate::compiler::{CudaBackend, CudaCompilationOptions};
use crate::compute::artifact::CudaArtifactCompiler;
use crate::compute::events::{EventProfiler, driver_error, poisons_device};
use crate::compute::module_retirer::ModuleRetirer;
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
use cudarc::driver::sys::{CUctx_st, CUdevice, CUfunction_attribute, CUmodule, CUstream};
use std::os::raw::c_void;
use std::sync::Arc;

#[derive(Debug)]
pub struct CudaContext {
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
    /// Retired `CUmodule` handles whose cache and captured-graph references have dropped,
    /// drained via `cuModuleUnload` once the context has synchronized.
    retired_modules: Arc<ModuleRetirer>,
    /// Reusable scratch buffer drained into during `cuModuleUnload`. Scratch Usage.
    retired_scratch: Vec<CUmodule>,
    /// The options kernels are compiled with.
    compilation_options: CudaCompilationOptions,
    pub profiler: EventProfiler,
    /// The device's context, shared with every pinned allocation handed out. Declared last so it
    /// drops only after all context-owned handles (`kernels`, `retired_modules`, `profiler`).
    retained: Arc<RetainedContext>,
}

impl CudaContext {
    /// `backend` is which one compiles here; see [`CudaDeviceLoader::target_descriptor`].
    ///
    /// An environment switch or unrecorded-kernel eviction drops cached [`CudaCompiledKernel`]
    /// entries, retiring any `CUmodule` no longer referenced by a live captured graph. The server
    /// calls [`drain_retired_modules`](Self::drain_retired_modules) when no stream is capturing to
    /// synchronize the context and `cuModuleUnload` every retired module safely.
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
        let retired_modules = Arc::new(ModuleRetirer::new());
        let loader = CudaDeviceLoader::new(Arc::clone(&compiler), Arc::clone(&retired_modules));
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
            retired_modules,
            retired_scratch: Vec::new(),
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

    /// Synchronizes this CUDA context and unloads every retired `CUmodule` handle whose cache and
    /// captured-graph references have dropped.
    ///
    /// Leaves handles queued if `cuCtxSynchronize` fails without poisoning the device (for
    /// example while an external stream capture is active), and discards them if the context is
    /// poisoned.
    ///
    /// # Assumptions
    ///
    /// - No stream on this device is currently capturing a CUDA graph (`cuCtxSynchronize` is
    ///   forbidden while stream capture is active).
    pub fn drain_retired_modules(&mut self) {
        if !self.retired_modules.has_retired() || self.unsafe_set_current().is_err() {
            return;
        }
        // Wait for all in-flight GPU work across every stream before unloading modules so no
        // queued kernel launch can still reference a retired `CUfunction`.
        match cudarc::driver::result::ctx::synchronize() {
            Ok(()) => self.unload_retired_after_sync(),
            Err(err) => discard_on_sync_failure(&self.retired_modules, err),
        }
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
        if stream.capturing.is_recording() {
            stream.capturing_modules.retain(&kernel.module);
        }

        Ok(())
    }
}

impl CudaContext {
    fn unload_retired_after_sync(&mut self) {
        self.retired_modules.drain_into(&mut self.retired_scratch);
        for module in self.retired_scratch.drain(..) {
            // SAFETY: `module` was loaded in this context, every cache and captured-graph
            // reference to it has dropped, and `cuCtxSynchronize` just succeeded.
            if let Err(err) = unsafe { cudarc::driver::result::module::unload(module) } {
                log::warn!("unloading retired CUDA module failed: {err}");
            }
        }
    }
}

/// Discards retired module handles when `err` poisons the CUDA context, leaving them queued
/// otherwise so a later idle synchronization can still unload them.
fn discard_on_sync_failure(retirer: &ModuleRetirer, err: DriverError) {
    if poisons_device(err.0) {
        retirer.discard_all();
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

impl Drop for CudaContext {
    /// Destroys the profiler's events and stream and unloads every loaded or retired CUDA module
    /// before `retained` can release the context they live in.
    fn drop(&mut self) {
        self.profiler = EventProfiler::default();
        self.kernels.clear();
        self.drain_retired_modules();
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
    use super::discard_on_sync_failure;
    use crate::compute::module_retirer::ModuleRetirer;
    use cudarc::driver::DriverError;
    use cudarc::driver::sys::CUresult;

    #[test]
    fn discard_on_sync_failure_retains_handles_on_non_poisoning_error() {
        let retirer = ModuleRetirer::new();
        let raw = std::ptr::without_provenance_mut(0x5000);
        // SAFETY: Test-only sentinel pointer; never passed to `cuModuleUnload`.
        unsafe {
            retirer.retire_module(raw);
        }

        discard_on_sync_failure(
            &retirer,
            DriverError(CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED),
        );

        assert!(retirer.has_retired());
        let mut drained = Vec::new();
        retirer.drain_into(&mut drained);
        assert_eq!(drained, vec![raw]);
    }

    #[test]
    fn discard_on_sync_failure_clears_handles_on_poisoning_error() {
        let retirer = ModuleRetirer::new();
        // SAFETY: Test-only sentinel pointer; never passed to `cuModuleUnload`.
        unsafe {
            retirer.retire_module(std::ptr::without_provenance_mut(0x6000));
        }

        discard_on_sync_failure(&retirer, DriverError(CUresult::CUDA_ERROR_ILLEGAL_ADDRESS));

        assert!(!retirer.has_retired());
        let mut drained = Vec::new();
        retirer.drain_into(&mut drained);
        assert!(drained.is_empty());
    }
}
