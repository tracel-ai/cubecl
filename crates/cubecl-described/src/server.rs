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
    device::DescribedDevice,
    execution::LaunchMode,
    info_memory::StagedInfo,
    kernel::CubeKernel,
    logging::ServerLogger,
    memory_management::{
        Cleanup, ErrorGraph, ManagedMemoryHandle, MemoryAllocationMode, PageUpdate,
        StreamMemoryReport,
        relocation::{DeviceRelocator, RelocationReason},
    },
    metadata_cache::CacheMode,
    server::{
        BufferBinding, CopyDescriptor, CubeCount, Handle, IoError, KernelArguments, LaunchError,
        ProfileError, ProfilingToken, Server, ServerCommunication, ServerError, ServerStorage,
        ServerUtilities,
    },
    storage::{HostImport, ManagedResource, StorageAllocator},
    validation::{validate_cube_dim, validate_units},
};

use crate::{
    card::{Card, InfoUpload},
    registry::CardRegistrar,
    relocator::DescribedRelocator,
    storage::CountingStorage,
    stream::DescribedStreams,
};

/// The server of one described card: it counts memory and checks launches, and runs nothing.
pub struct DescribedServer {
    utilities: Arc<ServerUtilities>,
    service: ServiceId,
    info_upload: InfoUpload,
    streams: DescribedStreams,
    failures: ErrorGraph,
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
        let (mut utilities, _captures) = ServerUtilities::init(
            service,
            card.name,
            card.properties,
            card.target_properties,
            logger.clone(),
            PitchedMemoryLayoutPolicy::new(alignment),
        );
        if card.contiguous {
            utilities.layout_policy = Box::new(ContiguousMemoryLayoutPolicy::new(alignment));
        }
        utilities.runs_kernels = false;

        Self {
            utilities: Arc::new(utilities),
            service,
            info_upload: card.info_upload,
            streams: DescribedStreams::new(card.name, memory_properties, logger),
            failures: ErrorGraph::default(),
        }
    }

    fn refuse(&mut self, error: ServerError, stream_id: StreamId) {
        log::error!("{}: {error}", self.utilities.name);
        self.streams.stream(stream_id).refusals.push(error);
    }

    fn take_refusals(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut errors: Vec<ServerError> = self
            .streams
            .get_mut(stream_id)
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

    /// Accepts a question about no buffer, and refuses one about any.
    fn expect_no_buffer(&self, buffer_count: usize) -> Result<(), ServerError> {
        match buffer_count {
            0 => Ok(()),
            _ => Err(self.never_computed()),
        }
    }

    /// Reserves as a real card's server does.
    fn reserve(&mut self, size: u64, stream_id: StreamId) -> Result<ManagedMemoryHandle, IoError> {
        self.relocator(stream_id).relocate_when_wanted();
        match self.try_reserve(size, stream_id) {
            Err(error) if error.may_succeed_after_reclaim() => self.retry(size, stream_id, &error),
            reserved => reserved,
        }
    }

    fn retry(
        &mut self,
        size: u64,
        stream_id: StreamId,
        error: &IoError,
    ) -> Result<ManagedMemoryHandle, IoError> {
        self.make_room(error, stream_id);
        self.try_reserve(size, stream_id)
    }

    fn try_reserve(
        &mut self,
        size: u64,
        stream_id: StreamId,
    ) -> Result<ManagedMemoryHandle, IoError> {
        self.streams
            .stream(stream_id)
            .memory
            .reserve(size, PageUpdate::Allow, &mut self.failures)
    }

    fn make_room(&mut self, error: &IoError, stream_id: StreamId) {
        match error {
            IoError::PageSizesExhausted { .. } => self
                .relocator(stream_id)
                .relocate(RelocationReason::ArenaFull),
            // The retry reports what is still missing.
            _ => drop(self.clean_up(stream_id)),
        }
    }

    fn clean_up(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.streams.stream(stream_id).info.clear_unpinned();
        self.relocator(stream_id).reclaim()
    }

    fn relocator(&mut self, stream_id: StreamId) -> DescribedRelocator<'_> {
        DescribedRelocator::new(&mut self.streams, stream_id, &mut self.failures)
    }

    fn bind(
        &mut self,
        reserved: ManagedMemoryHandle,
        memory: ManagedMemoryHandle,
        stream_id: StreamId,
    ) {
        self.streams
            .stream(stream_id)
            .memory
            .bind(reserved, memory, 0, &mut self.failures);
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

    /// Counts the card memory a real server uploads a launch's info to.
    fn count_info(&mut self, words: Vec<u64>, stream_id: StreamId) -> Result<(), IoError> {
        if words.is_empty() {
            return Ok(());
        }
        let info = &mut self.streams.stream(stream_id).info;
        match info.stage(&words, CacheMode::Normal, PageUpdate::Allow)? {
            StagedInfo::Hit(_) => {}
            StagedInfo::Miss { slot, keep: true } => info.keep(words, slot),
            StagedInfo::Miss { slot, keep: false } => info.release(slot),
        }
        Ok(())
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

impl ServerCommunication for DescribedServer {}

impl Server for DescribedServer {
    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.reserve(size, stream_id)
            .map(|reserved| self.bind(reserved, memory, stream_id))
            .map_err(ServerError::Io)
            .inspect_err(|error| self.refuse(error.clone(), stream_id))
    }

    fn import_host_memory(
        &mut self,
        host: HostImport,
        stream_id: StreamId,
    ) -> Result<Handle, ServerError> {
        let handle = Handle::new(self.service, stream_id, host.size_bytes());
        let memory = &mut self.streams.stream(stream_id).memory;
        // A reservation is what releases freed imports otherwise, and a loop of imports makes none.
        memory.cleanup(Cleanup::Periodic, &mut self.failures);
        let storage = memory.storage().import_host_memory(&host)?;
        let reserved = memory.adopt_import(storage);
        self.bind(reserved, handle.memory.clone(), stream_id);

        Ok(handle)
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
            .expect_no_buffer(descriptors.len())
            .map(|()| Vec::new());
        Box::pin(async move { result })
    }

    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        for (descriptor, _) in descriptors {
            if let Err(error) = descriptor.handle.ensure_device_writable() {
                self.refuse(error.into(), stream_id);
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
            false => Err(self.never_computed()),
        };
        Box::pin(async move { result })
    }

    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.expect_no_buffer(handles.len())
    }

    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        _launch_mode: LaunchMode,
    ) {
        let launched = self
            .check_launch(kernel.as_ref(), &count, &bindings)
            .and_then(|()| {
                self.count_info(self.info_upload.words(bindings.info), stream_id)
                    .map_err(ServerError::Io)
            });
        if let Err(error) = launched {
            self.refuse(error, stream_id);
        }
    }

    fn flush(&mut self, _stream_id: StreamId) -> Result<(), ServerError> {
        Ok(())
    }

    fn memory_report(&mut self, stream_id: StreamId) -> Option<StreamMemoryReport> {
        let stream = self.streams.stream(stream_id);
        Some(StreamMemoryReport {
            stream: stream_id,
            pools: stream.memory.memory_report(),
            auxiliary: vec![stream.info.report()],
        })
    }

    fn stream_ids(&self) -> Vec<StreamId> {
        self.streams.ids().collect()
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.clean_up(stream_id)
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
        self.streams.stream(stream_id).memory.mode(mode);
    }
}

impl ServerStorage for DescribedServer {
    type Storage = CountingStorage;

    fn get_resource(
        &mut self,
        _binding: BufferBinding,
        _stream_id: StreamId,
    ) -> Result<ManagedResource<()>, ServerError> {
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
    use cubecl_ir::devices::{Codegen, hip::HipDeviceReport};
    use cubecl_server::{
        runtime::Runtime,
        server::{Handle, IoError, ServerError},
        storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange},
        throughput::{
            CachedThroughput, LinkKey, LinkRoute, ThroughputError, ThroughputKey, ThroughputMode,
            ThroughputValue,
        },
    };
    use cubecl_std::throughput::{measure_link_throughput, transfer_route};

    use crate::{CardReport, DescribedRuntime};

    #[cube(launch)]
    fn copy(input: &[f32], output: &mut [f32]) {
        if ABSOLUTE_POS < output.len() {
            output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
        }
    }

    /// A client of a new card of 1 GiB.
    fn client() -> Client {
        let report = HipDeviceReport {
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
        };
        let device = DescribedRuntime::describe(CardReport::Hip {
            report,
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
}
