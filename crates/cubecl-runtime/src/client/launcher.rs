use super::{
    Client,
    call::on_stream,
    locality::expect_local,
    peer_binder::PeerBinder,
    profiler::{Profiler, WindowStart},
};
use crate::{
    execution::{IssuedLaunch, LaunchMode, LaunchPurpose},
    kernel::CubeKernel,
    logging::{ExecutionKind, ExecutionPlace, ReportedExecution, StreamRole},
    server::{CubeCount, KernelArguments, LaunchError, ProfileError, Server, ServerError},
};
use alloc::{boxed::Box, sync::Arc};
use cubecl_common::device_handle::{CallResultExt, DeviceHandle};
use cubecl_environment::{stream::StreamId, sync::Mutex};

/// A kernel's arguments on their way to the device, taken by whichever path launches it.
type LaunchSlot = Mutex<Option<(Box<dyn CubeKernel>, CubeCount, KernelArguments)>>;

/// Launches kernels on a client's stream: binds their arguments, decides how the launch runs,
/// and times it when the installed observer asks.
pub struct Launcher<'a> {
    client: &'a Client,
    stream_id: StreamId,
}

impl<'a> Launcher<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self {
            client,
            stream_id: client.stream_id(),
        }
    }

    /// Launches `kernel` over `count` with `bindings`.
    ///
    /// # Safety
    ///
    /// In [`ExecutionMode::Unchecked`](cubecl_ir::settings::ExecutionMode::Unchecked), the kernel
    /// reads and writes only inside its bindings.
    #[track_caller]
    pub unsafe fn launch(
        &self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        mut bindings: KernelArguments,
    ) {
        // No work, and some drivers reject a zero grid dim.
        if is_empty_grid(&count) {
            return;
        }
        Self::refuse_other_grid(kernel.as_ref(), &count, &mut bindings);
        Self::refuse_unvalidated_contract(kernel.as_ref(), &mut bindings);
        self.expect_local_count(&count);
        let _reach_device_now = self.bind_peers(&mut bindings);
        self.expect_local_resources(&bindings);

        // Decided here, where the launch is issued, from the stream it goes
        // out on: the server receives the verdict, not what decided it.
        let launch_mode = self.launch_mode();
        // So are where its kernels count, since the device runs it later and
        // an override closing in between must not change that, and what it is
        // issued for: a race's launch loads a kernel the work may never pick,
        // and the server records only the work's.
        let issued = IssuedLaunch::new(LaunchPurpose::issued());
        match self.issue_timed(kernel.as_ref(), launch_mode) {
            Some(execution) => unsafe {
                self.launch_timed(execution, kernel, count, bindings, issued, launch_mode)
            },
            None => unsafe { self.submit(kernel, count, bindings, issued, launch_mode) },
        }
    }

    /// Flushes the server's commands queued on the client's stream, handing them to the device.
    pub fn flush(&self) -> Result<(), ServerError> {
        on_stream(self.client, move |server, stream_id| {
            server.flush(stream_id)
        })
    }
}

impl Launcher<'_> {
    /// Marks `bindings` as refused when `kernel` is specialized for a static grid and `count` is
    /// not exactly it, so the server never runs a proof on a grid it was not made for.
    fn refuse_other_grid(
        kernel: &dyn CubeKernel,
        count: &CubeCount,
        bindings: &mut KernelArguments,
    ) {
        let checked = LaunchError::check_cube_count(kernel.name(), kernel.id().cube_count(), count);
        if let Err(error) = checked {
            bindings.argument_error.get_or_insert(error);
        }
    }

    /// Marks `bindings` as refused when the contract `kernel`'s id carries is host-checked and no
    /// host validated the launch against it, so the server never runs a proof on facts nobody
    /// checked.
    fn refuse_unvalidated_contract(kernel: &dyn CubeKernel, bindings: &mut KernelArguments) {
        let checked = LaunchError::check_contract_validated(
            kernel.name(),
            kernel.id().contract(),
            bindings.contract_validated,
        );
        if let Err(error) = checked {
            bindings.argument_error.get_or_insert(error);
        }
    }

    /// Checks a dynamic `count` reads the client's own memory.
    #[track_caller]
    fn expect_local_count(&self, count: &CubeCount) {
        if let CubeCount::Dynamic(binding) = count {
            expect_local(self.client.service_id(), binding);
        }
    }

    /// Binds every `Peer` argument of `bindings` on the client's device, and answers the
    /// flusher that hands the launch to the device at once: a kernel with a `Peer` parameter
    /// may wait on another device, and a host blocked on that device would never flush it.
    #[track_caller]
    fn bind_peers(&self, bindings: &mut KernelArguments) -> Option<QueueFlusher<'_>> {
        bindings.peers().next()?;
        let flusher = QueueFlusher {
            device: self.client.device(),
        };
        let binder = PeerBinder::new(self.client);
        for resource in &mut bindings.resources {
            binder.bind(resource);
        }
        Some(flusher)
    }

    /// Checks every buffer of `bindings` is the client's own: another device's memory binds
    /// only through a `Peer` parameter.
    #[track_caller]
    fn expect_local_resources(&self, bindings: &KernelArguments) {
        let service = self.client.service_id();
        for binding in bindings
            .resources
            .iter()
            .filter_map(|resource| resource.local_binding())
        {
            expect_local(service, binding);
        }
    }

    /// How the launch runs on the stream: resolved only, while the stream plans a capture.
    fn launch_mode(&self) -> LaunchMode {
        let stream = self.client.service_stream();
        // Asked as cheaply as possible: every launch asks, and no stream planning answers already,
        // without the capture record's lock.
        let captures = &self.client.utilities().captures;
        match captures.any_planning() && captures.is_planning(self.stream_id) {
            true => LaunchMode::planning(stream),
            false => LaunchMode::new(stream),
        }
    }

    /// Issues the launch of `kernel` to the installed observer, before the submit, on the
    /// issuing thread: the last point at which the caller's own context still exists, and
    /// attributing a launch to what caused it is the whole reason the hook is here. Answers the
    /// execution when the observer wants it timed and the launch runs: a discarded launch runs
    /// nothing to time, and a backend timing windows by the timestamps its passes write reports
    /// a window around one as never measured.
    fn issue_timed(
        &self,
        kernel: &dyn CubeKernel,
        launch_mode: LaunchMode,
    ) -> Option<ReportedExecution> {
        let timed = !launch_mode.discards_launch();
        let execution = crate::logging::issue(|| ExecutionKind::Kernel {
            place: ExecutionPlace {
                service: self.client.service_id(),
                stream: StreamRole::Compute(self.stream_id),
            },
            name: kernel.name(),
        });
        execution.filter(|execution| timed && execution.wants_timing())
    }

    /// Launches `kernel` inside a profile, for `execution`'s observer.
    ///
    /// # Safety
    ///
    /// As [`launch`](Launcher::launch).
    #[track_caller]
    unsafe fn launch_timed(
        &self,
        execution: ReportedExecution,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        issued: IssuedLaunch,
        launch_mode: LaunchMode,
    ) {
        // The arguments travel through a slot the profiled closure empties,
        // because a profile can be refused — a graph capture window refuses one
        // on the spot — and a refusal must hand the launch back: dropping a
        // kernel because its measurement could not start would turn a missing
        // timing into a missing computation.
        let name = kernel.name();
        let slot: Arc<LaunchSlot> = Arc::new(Mutex::new(Some((kernel, count, bindings))));
        let to_launch = slot.clone();
        let device = self.client.device().clone();
        let issued_profiled = issued.clone();
        let stream_id = self.stream_id;
        let profiled = Profiler::new(self.client).profile(
            WindowStart::AtLaunch,
            move || {
                let (kernel, count, bindings) = to_launch
                    .lock()
                    .take()
                    .expect("the slot should be filled above, and emptied only here");
                device
                    .submit_blocking(move |state| {
                        issued_profiled.run(|| unsafe {
                            state.launch(kernel, count, bindings, stream_id, launch_mode)
                        })
                    })
                    .unwrap_or_resume()
            },
            name,
        );
        match profiled {
            Ok(((), profile)) => execution.deliver_profile(profile),
            Err(err) => warn_refused_profile(name, &err),
        }
        // A profile refused before its closure ran left the kernel in the slot, never submitted.
        unsafe { self.launch_unprofiled(&slot, issued, launch_mode) };
    }

    /// Launches the kernel `slot` still holds, with no profile around it, and does nothing once
    /// the slot was emptied.
    ///
    /// # Safety
    ///
    /// As [`launch`](Launcher::launch).
    unsafe fn launch_unprofiled(
        &self,
        slot: &LaunchSlot,
        issued: IssuedLaunch,
        launch_mode: LaunchMode,
    ) {
        let Some((kernel, count, bindings)) = slot.lock().take() else {
            return;
        };
        unsafe { self.submit(kernel, count, bindings, issued, launch_mode) };
    }

    /// Queues `kernel` on the device, counted to `issued`.
    ///
    /// # Safety
    ///
    /// As [`launch`](Launcher::launch).
    unsafe fn submit(
        &self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        issued: IssuedLaunch,
        launch_mode: LaunchMode,
    ) {
        let stream_id = self.stream_id;
        self.client.device().submit(move |state| {
            issued.run(|| unsafe { state.launch(kernel, count, bindings, stream_id, launch_mode) });
        });
    }
}

/// Flushes the device's queue when dropped.
struct QueueFlusher<'a> {
    device: &'a DeviceHandle<dyn Server>,
}

impl QueueFlusher<'_> {
    /// Flushes the device handle's queue, handing every task queued so far to the server
    /// thread.
    pub fn flush(&self) {
        self.device.flush_queue();
    }
}

impl Drop for QueueFlusher<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Whether `count` is a static grid with no cube.
fn is_empty_grid(count: &CubeCount) -> bool {
    matches!(count, CubeCount::Static(x, y, z) if *x == 0 || *y == 0 || *z == 0)
}

/// Says a launch of `name` went untimed: its observer asked for a measurement the device
/// refused, and the launch went ahead without one.
fn warn_refused_profile(name: &str, err: &ProfileError) {
    log::warn!(
        "Skipped timing a launch of `{name}` for its observer: the profile was refused ({err:?})"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::Handle;
    use cubecl_common::device::{DeviceId, ServiceId};

    #[test]
    fn grid_with_a_zero_dimension_is_empty() {
        assert!(is_empty_grid(&CubeCount::Static(4, 0, 1)));
    }

    #[test]
    fn grid_with_every_dimension_is_not_empty() {
        assert!(!is_empty_grid(&CubeCount::Static(4, 2, 1)));
    }

    #[test]
    fn dynamic_grid_is_not_empty() {
        let service = ServiceId::of::<()>(DeviceId::new(0, 0));
        let count = Handle::new(service, StreamId::current(), 12).binding();
        assert!(!is_empty_grid(&CubeCount::Dynamic(count)));
    }
}
