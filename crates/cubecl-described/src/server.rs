use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use cubecl_common::{
    bytes::Bytes,
    device::{Device, DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId},
    future::DynFut,
    profile::ProfileDuration,
};
use cubecl_environment::{backtrace::BackTrace, collections::HashMap, stream::StreamId};
use cubecl_server::{
    allocator::{ContiguousMemoryLayoutPolicy, PitchedMemoryLayoutPolicy},
    command::{
        Captures, CollectiveServer, Collectives, Command, CommandIssuer, DeviceResource,
        PeerLaunch, Refused, Window,
    },
    config::{CubeClRuntimeConfig, RuntimeConfig},
    device::DescribedDevice,
    device_events::EventProfiler,
    execution::LaunchMode,
    id::GraphId,
    kernel::CubeKernel,
    logging::ServerLogger,
    memory_management::{
        AllocationFailure, ManagedMemoryHandle, MemoryAllocationMode, StreamMemoryReport,
    },
    server::{
        BufferBinding, ComputeWait, CopyDescriptor, CubeCount, DeviceTransport, Handle, IoError,
        KernelArguments, LaunchError, PeerAccess, ProfileError, ProfilingToken, Reduction,
        SendOutcome, SendReport, Server, ServerCommunication, ServerError, ServerStorage,
        ServerUtilities,
    },
    storage::{HostImport, ManagedResource},
    stream::{ExecuteScope, MultiStream, ScopedOutcome, ScopedWriter, StreamCapture},
    validation::{validate_cube_dim, validate_units},
};

use crate::{
    card::{Card, InfoUpload},
    driver::{DescribedDriver, NoEvents},
    registry::CardRegistrar,
    storage::{CardBytes, CountingStorage},
    stream::DescribedStreamSyncer,
};

/// The server of one described card: it counts memory and checks launches, and runs nothing.
pub struct DescribedServer {
    utilities: Arc<ServerUtilities>,
    info_upload: InfoUpload,
    metal: bool,
    streams: MultiStream<DescribedStreamSyncer>,
    context: (),
    graphs: Captures<DescribedDriver>,
    reported_capacity_bytes: Option<u64>,
    card_bytes: Arc<CardBytes>,
    collectives: Collectives<DescribedDriver, NoEvents>,
    peer_access: HashMap<DeviceId, PeerAccess>,
    /// Times nothing, since no communication is ever asked to be timed.
    profiler: EventProfiler<NoEvents>,
}

impl core::fmt::Debug for DescribedServer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DescribedServer")
            .field("name", &self.utilities.name)
            .finish()
    }
}

impl DescribedServer {
    fn new(card: Card, service: ServiceId) -> Self {
        let logger = Arc::new(ServerLogger::default());
        let memory_properties = card.properties.memory.clone();
        let alignment = memory_properties.alignment as usize;
        let (mut utilities, captures) = ServerUtilities::init(
            service,
            card.name,
            card.properties,
            card.target_properties,
            logger.clone(),
            PitchedMemoryLayoutPolicy::new(alignment),
        );
        if card.metal {
            utilities.layout_policy = Box::new(ContiguousMemoryLayoutPolicy::new(alignment));
        }
        utilities.runs_kernels = false;
        utilities.stated_throughputs = card.throughputs;
        utilities.device_transport = DeviceTransport::configured(|| card.transport);

        // Apart from every other card's, and never zero.
        let card_bytes = Arc::new(CardBytes {
            next_address: AtomicU64::new((u64::from(service.device.index_id) + 1) << 44),
            ..CardBytes::default()
        });
        let syncer = DescribedStreamSyncer::new(
            card.name,
            memory_properties,
            logger.clone(),
            captures,
            // The whole card, or Metal's recommended working set: no driver reserves any of it.
            card.capacity_bytes.unwrap_or(u64::MAX),
            card_bytes.clone(),
            !card.metal,
        );
        let streams = MultiStream::new(
            logger,
            syncer,
            CubeClRuntimeConfig::get().streaming.max_stream_count,
        );

        Self {
            utilities: Arc::new(utilities),
            info_upload: card.info_upload,
            metal: card.metal,
            streams,
            context: (),
            graphs: Captures::default(),
            reported_capacity_bytes: card.reported_capacity_bytes,
            card_bytes,
            collectives: Collectives::new(service.device),
            peer_access: card.peer_access,
            profiler: EventProfiler::default(),
        }
    }

    fn command<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<Command<'_, DescribedDriver>, ServerError> {
        let streams = self.streams.resolve(stream_id, handles)?;
        Ok(Command::new(
            &mut self.context,
            streams,
            self.utilities.service,
        ))
    }

    fn is_recording(&mut self, stream_id: StreamId) -> bool {
        self.streams
            .get_mut(&stream_id)
            .is_some_and(|stream| stream.capturing.is_recording())
    }

    fn refuse(&mut self, error: ServerError, stream_id: StreamId) {
        log::error!("{}: {error}", self.utilities.name);
        // A recording's refusal dooms its graph, which reports it as the capture ends.
        if !self.dooms_graph(stream_id) {
            self.keep_refusal(error, stream_id);
        }
    }

    fn dooms_graph(&mut self, issuer: StreamId) -> bool {
        self.streams.get_mut(&issuer).is_some_and(|stream| {
            stream.capturing.is_recording() && stream.capturing.is_owned_by(issuer)
        })
    }

    fn keep_refusal(&mut self, error: ServerError, stream_id: StreamId) {
        if let Ok(mut streams) = self.streams.resolve(stream_id, [].into_iter()) {
            streams.current_mut().refusals.push(error);
        }
    }

    fn take_refusals(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut errors: Vec<ServerError> = self
            .streams
            .get_mut(&stream_id)
            .map(|stream| stream.refusals.drain(..).collect())
            .unwrap_or_default();
        match errors.len() {
            0 => Ok(()),
            1 => Err(errors.remove(0)),
            _ => Err(ServerError::Several {
                errors,
                backtrace: BackTrace::capture(),
            }),
        }
    }

    fn never_computed(&self) -> ServerError {
        ServerError::NeverComputed {
            device: self.utilities.name.into(),
            backtrace: BackTrace::capture(),
        }
    }

    /// Accepts a question about no buffer. One about a buffer a failure left unwritten answers
    /// that failure, as on a card, and about any other that nothing computed it.
    fn answer_for<'a>(
        &self,
        handles: impl ExactSizeIterator<Item = &'a BufferBinding>,
    ) -> Result<(), ServerError> {
        let buffer_count = handles.len();
        self.streams.ensure_written(handles)?;
        match buffer_count {
            0 => Ok(()),
            _ => Err(self.never_computed()),
        }
    }

    /// What a launch is refused for before anything is compiled.
    fn check_launch(
        &self,
        kernel: &dyn CubeKernel,
        count: &CubeCount,
        bindings: &KernelArguments,
    ) -> Result<(), ServerError> {
        self.check_grid(kernel, count, bindings)?;
        // No kernel is compiled to answer what it writes, so the caller's declaration stands.
        match bindings
            .forbidden_writes(Some(&bindings.declared_io))
            .next()
        {
            None => Ok(()),
            Some(_) => Err(IoError::HostMemoryRefused {
                reason: "the kernel may write imported host memory, which is read-only".into(),
                backtrace: BackTrace::capture(),
            }
            .into()),
        }
    }

    /// The device's own check of the grid and the cube against the card's.
    fn check_grid(
        &self,
        kernel: &dyn CubeKernel,
        count: &CubeCount,
        bindings: &KernelArguments,
    ) -> Result<(), LaunchError> {
        let properties = &self.utilities.properties;
        let id = kernel.id();
        bindings.check_arguments()?;
        validate_cube_dim(properties, &id)?;
        validate_units(properties, &id)?;

        let (x, y, z) = properties.hardware.max_cube_count;
        match count {
            CubeCount::Static(a, b, c) if *a > x || *b > y || *c > z => Err(LaunchError::Unknown {
                reason: format!(
                    "`{}` asks for {a}x{b}x{c} cubes, past the card's {x}x{y}x{z}",
                    kernel.name()
                ),
                backtrace: BackTrace::capture(),
            }),
            _ => Ok(()),
        }
    }

    /// Backs the destination of a write, and marks its page for the graph a recording seals.
    fn back_destination(
        &mut self,
        destination: BufferBinding,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        let recording = self.is_recording(stream_id);
        let held = [&destination].into_iter().filter(move |_| recording);
        let mut command = self.command(stream_id, held)?;
        command.resource(destination)?;
        Ok(())
    }

    fn dispatch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        let peers = PeerLaunch::new(&bindings, None);
        let written = self.written_buffers(&bindings, None);
        // A peer's input that carries a failure stops the launch, as one of this card would.
        if let Some(error) = peers.input_failure() {
            peers.failed(&error);
            self.fail_writing(stream_id, written, error);
            return;
        }
        let outcome = ExecuteScope::launching(
            self,
            kernel.id(),
            stream_id,
            bindings.buffers_read(None),
            written,
        )
        .execute(|server| server.launch_checked(kernel.as_ref(), count, bindings, stream_id));
        match outcome {
            ScopedOutcome::Executed(()) => peers.enqueued(),
            // A skipped launch reads what an earlier refusal left unwritten, which was reported.
            ScopedOutcome::Skipped(error) => peers.failed(&error),
            ScopedOutcome::Failed(error) => self.refuse_launch(&peers, error, stream_id),
        }
    }

    /// Refuses a launch that failed, whose peer destinations carry the failure to their owners.
    fn refuse_launch(&mut self, peers: &PeerLaunch, error: ServerError, stream_id: StreamId) {
        peers.failed(&error);
        self.refuse(error, stream_id);
    }

    fn launch_checked(
        &mut self,
        kernel: &dyn CubeKernel,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.check_launch(kernel, &count, &bindings)?;
        self.take_launch_memory(bindings, stream_id)
    }

    /// Takes the memory a real server takes to enqueue a launch: its buffers', resolved, and
    /// its info's.
    fn take_launch_memory(
        &mut self,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        bindings.check_arguments()?;
        let info_upload = self.info_upload;
        // Handing over the buffers of other streams pins them until a collector thread lets go,
        // which would leave the counts to timing: only a graph needs them held.
        let recording = self.is_recording(stream_id);
        let held = bindings.buffers().filter(move |_| recording);
        let mut command = self.command(stream_id, held)?;
        for binding in bindings.buffers() {
            command.resource(binding.clone())?;
        }
        let words = info_upload.words(bindings.info);
        if !words.is_empty() {
            command.info_resource(words)?;
        }
        Ok(())
    }
}

impl ScopedWriter for DescribedServer {
    type Streams = MultiStream<DescribedStreamSyncer>;

    fn write_streams(&mut self) -> &mut Self::Streams {
        &mut self.streams
    }

    fn capturing_mut(&mut self, stream: StreamId) -> Option<&mut StreamCapture> {
        self.streams
            .get_mut(&stream)
            .map(|stream| &mut stream.capturing)
    }
}

impl CommandIssuer for DescribedServer {
    type Driver = DescribedDriver;

    fn issue_command(
        &mut self,
        stream_id: StreamId,
    ) -> Result<Command<'_, DescribedDriver>, ServerError> {
        self.command(stream_id, [].into_iter())
    }
}

impl DeviceService for DescribedServer {
    fn init(device_id: DeviceId) -> Self {
        let device = DescribedDevice::from_id(device_id);
        let card = CardRegistrar::card(&device)
            .unwrap_or_else(|| panic!("{device:?} should name a described card"));

        Self::new(card, ServiceId::of::<Self>(device_id))
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities.clone() as ServerUtilitiesHandle
    }
}

impl ServerCommunication for DescribedServer {
    fn sync_collective(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        CollectiveServer::sync_collective(self, stream_id)
    }

    fn comm_init(&mut self, device_ids: Vec<DeviceId>) -> Result<(), ServerError> {
        CollectiveServer::comm_init(self, device_ids)
    }

    fn all_reduce(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        reduction: Reduction,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
        wait: ComputeWait,
    ) -> Result<(), ServerError> {
        CollectiveServer::all_reduce(self, src, dst, reduction, stream_id, device_ids, wait)
    }

    fn all_gather(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::all_gather(self, src, dst, stream_id, device_ids)
    }

    fn reduce_scatter(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        reduction: Reduction,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::reduce_scatter(self, src, dst, reduction, stream_id, device_ids)
    }

    fn broadcast(
        &mut self,
        src: Option<BufferBinding>,
        dst: BufferBinding,
        stream_id: StreamId,
        root: DeviceId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::broadcast(self, src, dst, stream_id, root, device_ids)
    }

    fn all_to_all(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::all_to_all(self, src, dst, stream_id, device_ids)
    }

    fn peer_access(&mut self, peer: DeviceId) -> PeerAccess {
        let access = self.peer_access.get(&peer);
        access.copied().unwrap_or(PeerAccess::None)
    }

    fn peer_address(&mut self, binding: BufferBinding) -> Result<u64, ServerError> {
        // A peer reads these bytes with nothing ordering it behind a failed write here.
        self.streams.ensure_written([&binding].into_iter())?;
        let stream_id = binding.stream;
        Ok(self.issue_command(stream_id)?.resource(binding)?)
    }

    fn peer_wrote(&mut self, written: Vec<BufferBinding>, error: Option<ServerError>) {
        let Some(stream_id) = written.first().map(|binding| binding.stream) else {
            return;
        };
        match error {
            Some(error) => self.fail_writing(stream_id, written, error),
            None => self.streams.written(written.iter()),
        }
    }

    fn send(
        &mut self,
        desc: CopyDescriptor,
        stream_id: StreamId,
        device_id_dst: DeviceId,
        report: SendReport,
    ) -> Result<(), ServerError> {
        CollectiveServer::send(self, desc, stream_id, device_id_dst, report)
    }

    fn recv(
        &mut self,
        handle: Handle,
        stream_id: StreamId,
        device_id_src: DeviceId,
        outcome: SendOutcome,
    ) -> Result<(), ServerError> {
        CollectiveServer::recv(self, handle, stream_id, device_id_src, outcome)
    }
}

impl CollectiveServer for DescribedServer {
    type Driver = DescribedDriver;
    type Events = NoEvents;

    fn device_id(&self) -> DeviceId {
        self.utilities.service.device
    }

    fn collectives(&mut self) -> &mut Collectives<DescribedDriver, NoEvents> {
        &mut self.collectives
    }

    fn profiler(&mut self) -> &mut EventProfiler<NoEvents> {
        &mut self.profiler
    }

    fn streams(&mut self) -> &mut MultiStream<DescribedStreamSyncer> {
        &mut self.streams
    }

    fn command<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<Command<'_, DescribedDriver>, ServerError> {
        DescribedServer::command(self, stream_id, handles)
    }

    fn comm_stream(&self) {}

    fn transfer_stream(&self) {}

    // Nothing is ever read or written there.
    fn connect_element(&self) -> &DeviceResource<DescribedDriver> {
        &0
    }
}

impl Server for DescribedServer {
    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        let initialized = match self.try_initialize_memory(memory, size, stream_id) {
            Ok(()) => Ok(()),
            Err(AllocationFailure::Reclaimable(retry)) => self.reclaim_and_initialize(retry),
            Err(AllocationFailure::Failed(error)) => Err(error),
        };
        initialized.inspect_err(|error| self.refuse(error.clone(), stream_id))
    }

    fn import_host_memory(
        &mut self,
        host: HostImport,
        stream_id: StreamId,
    ) -> Result<Handle, ServerError> {
        Ok(self.issue_command(stream_id)?.import_host_memory(&host)?)
    }

    fn logger(&self) -> Arc<ServerLogger> {
        self.utilities.logger.clone()
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    fn read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        _stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        let result = self
            .answer_for(descriptors.iter().map(|descriptor| &descriptor.handle))
            .map(|()| Vec::new());
        Box::pin(async move { result })
    }

    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        for (descriptor, data) in descriptors {
            let writable = descriptor
                .handle
                .ensure_device_writable()
                .map_err(ServerError::from);
            let mut written = self.write_set();
            written.push(descriptor.handle.clone());
            // Whatever else fails stays on the buffer, for its reads to report, as on a card.
            ExecuteScope::over(self, stream_id, written).execute(|server| {
                writable.clone()?;
                match data.is_empty() {
                    true => Ok(()),
                    false => server.back_destination(descriptor.handle, stream_id),
                }
            });
            if let Err(error) = writable {
                self.refuse(error, stream_id);
            }
        }
    }

    fn sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        let result = match handles.is_empty() {
            true => self.take_refusals(stream_id),
            false => self.answer_for(handles.iter()),
        };
        Box::pin(async move { result })
    }

    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.answer_for(handles.iter())
    }

    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        match launch_mode {
            LaunchMode::Execute => self.dispatch(kernel, count, bindings, stream_id),
            // A planning run's launch claims nothing: what fails here the recorded run reports.
            LaunchMode::Resolve if !self.metal => {
                drop(self.take_launch_memory(bindings, stream_id))
            }
            // A discarded launch touches no buffer and no info, Metal's planning runs included.
            LaunchMode::Resolve | LaunchMode::Compile | LaunchMode::Queue => {}
        }
    }

    fn flush(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.issue_command(stream_id)?;
        command.flush_drops();
        command.flush_storage();
        Ok(())
    }

    fn graph_prepare(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).prepare(stream_id)
    }

    fn graph_prepare_retry(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).prepare_retry(stream_id)
    }

    fn graph_end_run(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).end_run(stream_id)
    }

    fn graph_start_run(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).start_run(stream_id)
    }

    fn begin_capture(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).begin()
    }

    fn end_capture(&mut self, stream_id: StreamId) -> Result<GraphId, ServerError> {
        let id = GraphId::new();
        let instantiated = {
            let mut command = self.issue_command(stream_id)?;
            Window::on(&mut command).instantiate(stream_id, id)
        };
        // A refused recording never runs, so what its launches were to write was never written.
        instantiated
            .map(|graph| {
                self.graphs.insert(id, graph);
                id
            })
            .map_err(|Refused { error, written }| {
                self.streams.taint(error.clone(), written.iter());
                error
            })
    }

    fn replay(&mut self, graph: GraphId, stream_id: StreamId) -> Result<(), ServerError> {
        let mut written = self.write_set();
        self.graphs.extend_written(graph, &mut written);
        ExecuteScope::over(self, stream_id, written)
            .execute(|server| {
                let mut streams = server.streams.resolve(stream_id, [].into_iter())?;
                server.graphs.replay(graph, streams.current_mut())
            })
            .into_result()
    }

    fn graph_destroy(&mut self, graph: GraphId, stream_id: StreamId) {
        // No replay is in flight to wait for, since none runs anything.
        let stream = self.streams.get_mut(&stream_id);
        self.graphs.destroy(graph, stream);
    }

    fn memory_report(&mut self, stream_id: StreamId) -> Option<StreamMemoryReport> {
        self.streams.get_mut(&stream_id)?;
        Some(self.issue_command(stream_id).ok()?.memory_report())
    }

    fn stream_ids(&self) -> Vec<StreamId> {
        // Metal's server keeps the trait's answer, the caller's stream alone.
        match self.metal {
            true => Vec::from([StreamId::current()]),
            false => self.streams.stream_ids().collect(),
        }
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.issue_command(stream_id)?.memory_cleanup()
    }

    fn memory_available(&mut self, _stream_id: StreamId) -> Option<u64> {
        let held_bytes = self.card_bytes.held.load(Ordering::Relaxed);
        self.reported_capacity_bytes
            .map(|capacity_bytes| capacity_bytes.saturating_sub(held_bytes))
    }

    fn take_memory_peak_bytes(&mut self) -> Option<u64> {
        let held_bytes = self.card_bytes.held.load(Ordering::Relaxed);
        Some(self.card_bytes.peak.swap(held_bytes, Ordering::Relaxed))
    }

    fn start_profile(&mut self, _stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        Err(ServerError::Generic {
            reason: format!("{} runs no kernel to profile", self.utilities.name),
            backtrace: BackTrace::capture(),
        })
    }

    fn end_profile(
        &mut self,
        _stream_id: StreamId,
        _token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        Err(ProfileError::NotRegistered {
            backtrace: BackTrace::capture(),
        })
    }

    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream_id: StreamId) {
        if let Ok(mut command) = self.issue_command(stream_id) {
            command.allocation_mode(mode);
        }
    }
}

impl ServerStorage for DescribedServer {
    type Storage = CountingStorage;

    fn get_resource(
        &mut self,
        binding: BufferBinding,
        _stream_id: StreamId,
    ) -> Result<ManagedResource<u64>, ServerError> {
        self.streams.ensure_written([&binding].into_iter())?;
        Err(self.never_computed())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use cubecl_common::bytes::Bytes;
    use cubecl_core::{self as cubecl, prelude::*};
    use cubecl_environment::{future::block_on, stream::StreamId};
    use cubecl_ir::{
        ElemType, FloatKind,
        devices::{Codegen, hip::HipDeviceReport},
    };
    use cubecl_server::{
        runtime::Runtime,
        server::{
            DeviceTransport, Handle, IoError, ReduceOperation, ServerError, TransportProvider,
        },
        storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange},
        throughput::{
            CachedThroughput, LinkKey, LinkRoute, ThroughputError, ThroughputKey, ThroughputMode,
            ThroughputValue,
        },
    };
    use cubecl_std::throughput::{measure_link_throughput, transfer_route};

    use crate::{CardDescription, CardGroup, CardReport, DescribedRuntime};

    #[cube(launch)]
    fn copy(input: &[f32], output: &mut [f32]) {
        if ABSOLUTE_POS < output.len() {
            output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
        }
    }

    fn report() -> HipDeviceReport {
        HipDeviceReport {
            arch_name: "gfx1201".into(),
            name: "AMD Radeon".into(),
            memory_bytes: 1 << 30,
            plane_lane_count: 32,
            multiprocessor_count: None,
            max_shared_memory_bytes: 64 << 10,
            max_cube_count: (65535, 65535, 65535),
            max_cube_unit_count: 1024,
            max_cube_dim: (1024, 1024, 1024),
            alignment_bytes: 256,
            integrated: false,
            host_memory_import: true,
            physical: None,
        }
    }

    /// A client of a new card of 1 GiB.
    fn client() -> Client {
        let device = DescribedRuntime::describe(CardReport::Hip {
            report: report(),
            codegen: Codegen::Llvm,
        })
        .expect("the report should describe a card");
        DescribedRuntime::client(&device)
    }

    fn on_stream(client: &Client, value: u64) -> Client {
        let mut pinned = client.clone();
        // SAFETY: no kernel runs, so no work of one stream can race another's.
        unsafe { pinned.set_stream(StreamId { value }) };
        pinned
    }

    fn launch_copy(client: &Client, input: &Handle, output: &Handle, cube_dim: CubeDim) {
        copy::launch(
            client,
            CubeCount::new_single(),
            cube_dim,
            unsafe { BufferArg::from_raw_parts(input.clone(), 2) },
            unsafe { BufferArg::from_raw_parts(output.clone(), 2) },
        );
    }

    #[cube(launch)]
    fn copy_from_peer(input: &Peer<[f32]>, output: &mut [f32]) {
        if ABSOLUTE_POS < output.len() {
            output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
        }
    }

    /// 600 MiB, in pieces no larger than a page of the card.
    fn hold_most_of_the_card(client: &Client) -> Vec<Handle> {
        (0..3).map(|_| client.empty(200 << 20)).collect()
    }

    fn is_out_of_memory(error: &ServerError) -> bool {
        match error {
            ServerError::Io(IoError::OutOfMemory { .. }) => true,
            ServerError::Several { errors, .. } => errors.iter().all(is_out_of_memory),
            _ => false,
        }
    }

    #[test]
    fn an_allocation_past_the_card_is_out_of_memory() {
        let client = client();

        let held: Vec<_> = (0..10).map(|_| client.empty(200_000_000)).collect();

        let error = block_on(client.sync()).expect_err("2 GB should not fit 1 GiB");
        assert!(is_out_of_memory(&error), "{error}");
        drop(held);
    }

    #[test]
    fn streams_share_the_card_and_hear_their_own_refusals() {
        let client = client();
        let (first, second) = (on_stream(&client, 1), on_stream(&client, 2));
        let held_by_first = hold_most_of_the_card(&first);

        let held_by_second = hold_most_of_the_card(&second);

        block_on(first.sync()).expect("the refusals are the other stream's");
        let error = block_on(second.sync()).expect_err("1200 MiB should not fit 1 GiB");
        assert!(is_out_of_memory(&error), "{error}");
        drop((held_by_first, held_by_second));
    }

    #[test]
    fn every_read_of_a_buffer_fails_as_never_computed() {
        let client = client();
        let buffer = client.create_from_slice(&[1, 2, 3, 4]);

        let read = client.read_one(buffer.clone()).map(|_| ());
        let check = client.check([&buffer]);
        let sync = block_on(client.sync_buffers([&buffer]));

        for result in [read, check, sync] {
            assert!(
                matches!(result, Err(ServerError::NeverComputed { .. })),
                "{result:?}"
            );
        }
    }

    #[test]
    fn a_refused_launch_is_reported_by_the_next_sync() {
        let client = client();
        let input = client.empty(8);
        let output = client.empty(8);

        launch_copy(&client, &input, &output, CubeDim::new_1d(100_000));

        let error = block_on(client.sync()).expect_err("the cube is past the card's");
        assert!(matches!(error, ServerError::Launch(_)), "{error}");
        block_on(client.sync()).expect("a refusal should be reported once");
    }

    fn holds_a_launch_refusal(error: &ServerError) -> bool {
        match error {
            ServerError::Launch(_) => true,
            ServerError::Unwritten { root, .. } => holds_a_launch_refusal(root),
            ServerError::Several { errors, .. } => errors.iter().any(holds_a_launch_refusal),
            _ => false,
        }
    }

    #[test]
    fn a_read_after_a_refused_launch_answers_the_refusal() {
        let client = client();
        let input = client.empty(8);
        let output = client.empty(8);

        launch_copy(&client, &input, &output, CubeDim::new_1d(100_000));

        let error = client
            .read_one(output)
            .map(|_| ())
            .expect_err("the launch that was to write it was refused");
        assert!(
            !matches!(error, ServerError::NeverComputed { .. }),
            "{error}"
        );
        assert!(holds_a_launch_refusal(&error), "{error}");
    }

    #[test]
    fn a_read_after_a_good_launch_answers_never_computed() {
        let client = client();
        let input = client.empty(8);
        let output = client.empty(8);

        launch_copy(&client, &input, &output, CubeDim::new_1d(2));

        let error = client
            .read_one(output)
            .map(|_| ())
            .expect_err("no kernel ran");
        assert!(
            matches!(error, ServerError::NeverComputed { .. }),
            "{error}"
        );
    }

    #[test]
    fn a_capture_that_failed_reports_at_its_end_alone() {
        let client = client();
        let input = client.empty(8);
        let output = client.empty(8);

        let captured =
            client.capture(|| launch_copy(&client, &input, &output, CubeDim::new_1d(100_000)));

        assert!(captured.is_err(), "the recording misses the refused launch");
        block_on(client.sync()).expect("the capture reported the refusal");
    }

    #[test]
    fn a_sync_is_clean_after_a_capture_that_was_retried() {
        let client = client();
        let input = client.empty(1 << 20);
        let mut _kept = None;
        let mut run_count = 0;

        let captured = client.capture(|| {
            run_count += 1;
            let temporary = client.empty(1 << 20);
            launch_copy(&client, &input, &temporary, CubeDim::new_1d(2));
            // The third run is the first recording: keeping its temporary refuses it. The next
            // run lets it go, or it would hold the room the second recording needs.
            _kept = (run_count == 3).then_some(temporary);
        });

        captured.expect("the retry records the work");
        // Two planning runs, a refused recording, one more planning run, a recording.
        assert_eq!(run_count, 5);
        block_on(client.sync()).expect("a retried capture leaves nothing to report");
    }

    #[test]
    fn a_launch_writing_imported_host_memory_is_refused() {
        let client = client();
        let chunk = HOST_MEMORY_ALIGNMENT_BYTES;
        let host = Arc::new(Bytes::zeroed_aligned(chunk, chunk).expect("the host should hold it"));
        let range = HostRange::new(host, 0..chunk as u64).expect("the range is whole and aligned");
        let imported = client
            .import_host_memory(range)
            .expect("the card imports host memory");
        let input = client.empty(8);

        launch_copy(&client, &input, &imported, CubeDim::new_1d(2));

        let error = block_on(client.sync()).expect_err("imported memory is read-only");
        assert!(
            matches!(error, ServerError::Io(IoError::HostMemoryRefused { .. })),
            "{error}"
        );
    }

    #[test]
    fn a_described_card_is_never_probed() {
        assert!(
            !CachedThroughput::probes_disabled(),
            "with probes disabled, this test proves nothing about the card"
        );
        let client = client();
        let probed = AtomicBool::new(false);
        let key = ThroughputKey {
            mode: ThroughputMode::SharedRead,
        };

        let measured = client.measure_throughput(key, || {
            probed.store(true, Ordering::Relaxed);
            Ok(ThroughputValue::ZERO)
        });

        assert!(matches!(measured, Err(ThroughputError::Disabled)));
        assert!(!probed.load(Ordering::Relaxed));
    }

    #[test]
    fn a_link_between_described_cards_is_never_probed() {
        assert!(
            !CachedThroughput::probes_disabled(),
            "with probes disabled, this test proves nothing about the cards"
        );
        let members = [client(), client()];
        let route = LinkRoute::Transfer(transfer_route(&members[0], &members[1]));
        let key = LinkKey { route, bytes: 4096 };

        let measured = measure_link_throughput(&members, key);

        assert!(
            matches!(measured, Err(ThroughputError::Disabled)),
            "{measured:?}"
        );
    }

    fn group_of_two() -> [Client; 2] {
        let card = CardDescription {
            report: CardReport::Hip {
                report: report(),
                codegen: Codegen::Llvm,
            },
            free_bytes: None,
            throughputs: Vec::new(),
        };
        let group = CardGroup {
            cards: vec![card.clone(), card],
            transport: Some(DeviceTransport {
                provider: TransportProvider::Rccl,
                reduces: [ElemType::Float(FloatKind::F32)].into(),
            }),
            peer_access: Default::default(),
        };
        let devices =
            DescribedRuntime::describe_group(group).expect("the reports should describe cards");
        [0, 1].map(|rank| DescribedRuntime::client(&devices[rank]))
    }

    #[test]
    fn a_transferred_buffer_reads_as_never_computed() {
        let [mut first, second] = group_of_two();
        let buffer = first.empty(1 << 20);

        let moved = first.to_client(buffer, &second);

        block_on(second.sync()).expect("nothing was refused");
        let error = second
            .read_one(moved)
            .map(|_| ())
            .expect_err("no kernel ran");
        assert!(
            matches!(error, ServerError::NeverComputed { .. }),
            "{error}"
        );
    }

    #[test]
    fn a_refused_launch_reaches_the_card_its_output_is_sent_to() {
        let [mut first, second] = group_of_two();
        let input = first.empty(8);
        let output = first.empty(8);
        launch_copy(&first, &input, &output, CubeDim::new_1d(100_000));

        let moved = first.to_client(output, &second);

        let error = second
            .read_one(moved)
            .map(|_| ())
            .expect_err("the send was refused");
        assert!(holds_a_launch_refusal(&error), "{error}");
    }

    #[test]
    #[should_panic(expected = "access to the memory of")]
    fn a_pair_without_stated_access_binds_no_peer_buffer() {
        let [first, second] = group_of_two();
        let shared = first
            .share_with_peers(&first.empty(8))
            .expect("the card shares its memory");
        let output = second.empty(8);

        copy_from_peer::launch(
            &second,
            CubeCount::new_single(),
            CubeDim::new_1d(2),
            unsafe { PeerArg::from_raw_parts(&shared, 2) },
            unsafe { BufferArg::from_raw_parts(output, 2) },
        );
    }

    #[test]
    #[should_panic(expected = "cannot reduce")]
    fn a_reduction_the_transport_does_not_state_is_refused() {
        let [mut first, second] = group_of_two();
        let ids = [&first, &second].map(|card| card.service_id().device);
        let (src, dst) = (first.empty(8), first.empty(8));

        first.all_reduce(
            src,
            dst,
            ElemType::Float(FloatKind::F16),
            ids.to_vec(),
            ReduceOperation::Sum,
        );
    }
}
