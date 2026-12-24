use std::sync::Arc;

use cubecl_common::{
    bytes::Bytes,
    device::{Device, DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId},
    future::DynFut,
    profile::ProfileDuration,
};
use cubecl_environment::{backtrace::BackTrace, stream::StreamId};
use cubecl_server::{
    allocator::{ContiguousMemoryLayoutPolicy, PitchedMemoryLayoutPolicy},
    command::{Captures, Command, CommandIssuer, CopyLayout, Refused, Window},
    config::{CubeClRuntimeConfig, RuntimeConfig},
    device::DescribedDevice,
    execution::LaunchMode,
    id::GraphId,
    kernel::CubeKernel,
    logging::ServerLogger,
    memory_management::{
        AllocationFailure, ManagedMemoryHandle, MemoryAllocationMode, StreamMemoryReport,
    },
    server::{
        BufferBinding, CopyDescriptor, CubeCount, Handle, IoError, KernelArguments, ProfileError,
        ProfilingToken, Server, ServerCommunication, ServerError, ServerStorage, ServerUtilities,
    },
    storage::{HostImport, ManagedResource},
    stream::{ExecuteScope, MultiStream, ScopedOutcome, ScopedWriter, StreamCapture},
};

use crate::{
    card::{Card, CardRuntime},
    counter::CardCounter,
    driver::DescribedDriver,
    launch::LaunchChecker,
    registry::CardRegistrar,
    storage::CountingStorageAllocator,
    stream::DescribedEventStreamSyncer,
};

/// The server of one described card: it counts memory and checks launches, and runs nothing.
pub struct DescribedServer {
    utilities: Arc<ServerUtilities>,
    runtime: CardRuntime,
    streams: MultiStream<DescribedEventStreamSyncer>,
    context: (),
    graphs: Captures<DescribedDriver>,
    reported_capacity_bytes: Option<u64>,
    card_counter: Arc<CardCounter>,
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
        let is_metal = card.runtime == CardRuntime::Metal;
        if is_metal {
            utilities.layout_policy = Box::new(ContiguousMemoryLayoutPolicy::new(alignment));
        }
        utilities.runs_kernels = false;

        // The whole card, or Metal's recommended working set: no driver reserves any of it.
        let card_counter = Arc::new(CardCounter::with_capacity_bytes(
            card.capacity_bytes.unwrap_or(u64::MAX),
        ));
        let syncer = DescribedEventStreamSyncer::new(
            card.name,
            memory_properties,
            logger.clone(),
            captures,
            card_counter.clone(),
            !is_metal,
        );
        let streams = MultiStream::new(
            logger,
            syncer,
            CubeClRuntimeConfig::get().streaming.max_stream_count,
        );

        Self {
            utilities: Arc::new(utilities),
            runtime: card.runtime,
            streams,
            context: (),
            graphs: Captures::default(),
            reported_capacity_bytes: card.reported_capacity_bytes,
            card_counter,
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
        let dooms_graph = self.streams.get_mut(&stream_id).is_some_and(|stream| {
            stream.capturing.is_recording() && stream.capturing.is_owned_by(stream_id)
        });
        if !dooms_graph && let Ok(mut streams) = self.streams.resolve(stream_id, [].into_iter()) {
            streams.current_mut().refusals.keep(error);
        }
    }

    fn take_refusals(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.streams
            .get_mut(&stream_id)
            .map_or(Ok(()), |stream| stream.refusals.take())
    }

    fn never_computed(&self) -> ServerError {
        ServerError::NeverComputed {
            device: self.utilities.name.into(),
            backtrace: BackTrace::capture(),
        }
    }

    /// Accepts a question about no buffer. One about a buffer a failure left unwritten answers
    /// that failure, as on a card, and about any other that nothing computed it.
    fn ensure_computed<'a>(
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

    /// Backs the destination of a write, and marks its page for the graph a recording seals.
    fn back_destination(
        &mut self,
        descriptor: CopyDescriptor,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        CopyLayout::of(&descriptor.shape, &descriptor.strides, descriptor.elem_size)?;
        let recording = self.is_recording(stream_id);
        // A Metal graph holds dispatches alone.
        let is_refused = recording && self.runtime == CardRuntime::Metal;
        let held = [&descriptor.handle].into_iter().filter(move |_| recording);
        let mut command = self.command(stream_id, held)?;
        command.resource(descriptor.handle)?;
        match is_refused {
            false => Ok(()),
            true => Err(IoError::Unknown {
                description: ServerError::graph_state(
                    "write: a Metal capture window records dispatches only, so this operation \
                     cannot be part of a graph",
                )
                .to_string(),
                backtrace: BackTrace::capture(),
            }
            .into()),
        }
    }

    fn dispatch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        let checked = LaunchChecker::new(&self.utilities.properties, self.runtime).check(
            kernel.as_ref(),
            &count,
            &bindings,
        );
        let written = self.written_buffers(&bindings, None);
        let outcome = match checked {
            // Over its outputs alone: a launch scope skips on a failed input, hiding the refusal.
            Err(error) => ExecuteScope::over(self, stream_id, written).execute(|_| Err(error)),
            Ok(()) => ExecuteScope::launching(
                self,
                kernel.id(),
                stream_id,
                bindings.buffers_read(None),
                written,
            )
            .execute(|server| server.take_launch_memory(bindings, stream_id)),
        };
        // A skipped launch reads what an earlier refusal left unwritten, which was reported.
        if let ScopedOutcome::Failed(error) = outcome {
            self.refuse(error, stream_id);
        }
    }

    /// Takes the memory a real server takes to enqueue a launch: its buffers', resolved, and
    /// its info's.
    fn take_launch_memory(
        &mut self,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        let runtime = self.runtime;
        // Handing over the buffers of other streams pins them until a collector thread lets go,
        // which would leave the counts to timing: only a graph needs them held.
        let recording = self.is_recording(stream_id);
        let held = bindings.buffers().filter(move |_| recording);
        let mut command = self.command(stream_id, held)?;
        for binding in bindings.buffers() {
            command.resource(binding.clone())?;
        }
        let words = runtime.to_uploaded_words(bindings.info);
        if !words.is_empty() {
            command.info_resource(words)?;
        }
        Ok(())
    }
}

impl ScopedWriter for DescribedServer {
    type Streams = MultiStream<DescribedEventStreamSyncer>;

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
            .ensure_computed(descriptors.iter().map(|descriptor| &descriptor.handle))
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
                    false => server.back_destination(descriptor, stream_id),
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
            false => self.ensure_computed(handles.iter()),
        };
        Box::pin(async move { result })
    }

    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.ensure_computed(handles.iter())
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
            LaunchMode::Resolve
                if self.runtime != CardRuntime::Metal && bindings.check_arguments().is_ok() =>
            {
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
        self.streams.stream_ids().collect()
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.issue_command(stream_id)?.memory_cleanup()
    }

    fn memory_available(&mut self, _stream_id: StreamId) -> Option<u64> {
        let held_bytes = self.card_counter.held_bytes();
        self.reported_capacity_bytes
            .map(|capacity_bytes| capacity_bytes.saturating_sub(held_bytes))
    }

    fn take_memory_peak_bytes(&mut self) -> Option<u64> {
        Some(self.card_counter.take_peak_bytes())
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
    type Storage = CountingStorageAllocator;

    fn get_resource(
        &mut self,
        binding: BufferBinding,
        _stream_id: StreamId,
    ) -> Result<ManagedResource<()>, ServerError> {
        self.streams.ensure_written([&binding].into_iter())?;
        Err(self.never_computed())
    }
}

/// Cards have no transport between them, so every collective is refused.
impl ServerCommunication for DescribedServer {
    fn peer_wrote(&mut self, written: Vec<BufferBinding>, error: Option<ServerError>) {
        // With no transport, only a failed transfer through the host calls this.
        let stream_id = written.first().map(|binding| binding.stream);
        if let (Some(stream_id), Some(error)) = (stream_id, error) {
            self.fail_writing(stream_id, written, error);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use cubecl_common::{
        bytes::Bytes,
        device::{Device, DeviceService},
    };
    use cubecl_core::prelude::*;
    use cubecl_environment::{future::block_on, stream::StreamId};
    use cubecl_ir::{ElemType, FloatKind, UIntKind};
    use cubecl_server::{
        id::KernelId,
        kernel::{CubeKernel, KernelDefinition, KernelMetadata},
        runtime::Runtime,
        server::{
            CopyDescriptor, CubeCount, Handle, IoError, KernelArguments, ReduceOperation, Server,
            ServerError, TensorMapBinding, TensorMapMeta,
        },
        storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange},
        throughput::{
            CachedThroughput, LinkKey, LinkRoute, ThroughputError, ThroughputKey, ThroughputMode,
            ThroughputValue,
        },
        tma::{
            OobFill, TensorMapFormat, TensorMapInterleave, TensorMapPrefetch, TensorMapSwizzle,
            TiledArgs,
        },
    };
    use cubecl_std::throughput::{measure_link_throughput, transfer_route};
    use cubecl_zspace::metadata::Metadata;

    use super::DescribedServer;
    use crate::{
        CardReport, DescribedRuntime,
        cards::{hip_card, launch_copy, metal_report, on_stream},
    };

    /// A client of a new card of 1 GiB.
    fn client() -> Client {
        client_of(hip_card(1 << 30))
    }

    fn client_of(report: CardReport) -> Client {
        let device =
            DescribedRuntime::describe(report, None).expect("the report should describe a card");
        DescribedRuntime::client(&device)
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

    #[test]
    #[should_panic(expected = "no transport between its devices")]
    fn a_collective_is_refused() {
        let mut client = client();
        let device_ids = vec![client.service_id().device];
        let (src, dst) = (client.empty(8), client.empty(8));

        client.all_reduce(
            src,
            dst,
            ElemType::Float(FloatKind::F32),
            device_ids,
            ReduceOperation::Sum,
        );
    }

    #[test]
    fn a_refused_launch_over_a_failed_input_is_reported_too() {
        let client = client();
        let input = client.empty(8);
        let output = client.empty(8);
        launch_copy(&client, &input, &output, CubeDim::new_1d(100_000));
        block_on(client.sync()).expect_err("the cube is past the card's");

        launch_copy(&client, &input, &output, CubeDim::new_1d(100_000));

        let error = block_on(client.sync()).expect_err("this cube is past the card's too");
        assert!(matches!(error, ServerError::Launch(_)), "{error}");
    }

    #[test]
    fn a_metal_card_seals_no_graph_around_a_write() {
        let client = client_of(CardReport::Metal {
            report: metal_report(),
        });
        let target = client.empty(8);

        let captured = client.capture(|| client.write(&target, Bytes::from_bytes_vec(vec![0; 8])));

        assert!(captured.is_err(), "a Metal graph holds dispatches alone");
    }

    #[test]
    fn a_write_no_driver_can_lay_out_leaves_its_buffer_refused() {
        let device = DescribedRuntime::describe(hip_card(1 << 30), None)
            .expect("the report should describe a card");
        let mut server = DescribedServer::init(device.to_id());
        let stream_id = StreamId { value: 1 };
        let handle = Handle::new(server.utilities.service, stream_id, 8);
        server
            .initialize_memory(handle.memory.clone(), 8, stream_id)
            .expect("the card should hold it");
        let column_major = CopyDescriptor {
            handle: handle.to_binding(),
            shape: [4, 2].into(),
            strides: [1, 4].into(),
            elem_size: 1,
        };

        server.write(
            vec![(column_major, Bytes::from_bytes_vec(vec![0; 8]))],
            stream_id,
        );

        let error = server
            .check(vec![handle.to_binding()], stream_id)
            .expect_err("nothing was written");
        assert!(
            !matches!(error, ServerError::NeverComputed { .. }),
            "{error}"
        );
    }

    /// A kernel that is named and never defined.
    struct UndefinedKernel;

    impl KernelMetadata for UndefinedKernel {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>()
        }

        fn address_type(&self) -> ElemType {
            ElemType::UInt(UIntKind::U32)
        }
    }

    impl CubeKernel for UndefinedKernel {
        fn define(&self) -> KernelDefinition {
            unreachable!("a described card should define no kernel")
        }
    }

    #[test]
    fn a_hip_card_refuses_a_tensor_map() {
        let client = client();
        let buffer = client.empty(8);
        let map = TensorMapMeta {
            format: TensorMapFormat::Tiled(TiledArgs::new([2].into())),
            metadata: Metadata::new([2], [1]),
            elem_stride: [1].into(),
            interleave: TensorMapInterleave::None,
            swizzle: TensorMapSwizzle::None,
            prefetch: TensorMapPrefetch::None,
            oob_fill: OobFill::Zero,
            elem_ty: ElemType::Float(FloatKind::F32),
        };
        let bindings = KernelArguments::new().with_tensor_maps(vec![TensorMapBinding {
            binding: buffer.binding(),
            map,
        }]);

        client.launch(Box::new(UndefinedKernel), CubeCount::new_single(), bindings);

        let error = block_on(client.sync()).expect_err("HIP takes no tensor map");
        assert!(matches!(error, ServerError::Launch(_)), "{error}");
    }
}
