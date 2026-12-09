//! Test helpers shared across `stream`'s unit tests, plus the [`BytesStorage`]-backed device
//! harness used by the write-scope and pool-tainter tests.

use crate::server::{BufferBinding, Handle};
use cubecl_environment::stream::StreamId;

/// A service for handles that never reach a device.
pub fn service() -> cubecl_common::device::ServiceId {
    cubecl_common::device::ServiceId::of::<()>(cubecl_common::device::DeviceId::new(0, 0))
}

/// A binding of a fresh, unallocated buffer of 10 bytes on `stream`, which never reaches a
/// device.
pub fn binding_on(stream: StreamId) -> BufferBinding {
    Handle::new(service(), stream, 10).binding()
}

#[cfg(feature = "storage-bytes")]
pub use storage_harness::*;

#[cfg(feature = "storage-bytes")]
mod storage_harness {
    use super::service;
    use crate::logging::ServerLogger;
    use crate::memory_management::{
        Cleanup, ErrorGraph, FailureId, MemoryConfiguration, MemoryManagement,
        MemoryManagementOptions, PageUpdate,
    };
    use crate::server::{BufferBinding, Handle, ServerError};
    use crate::storage::BytesStorage;
    use crate::stream::{
        ExecuteScope, PoolTainter, ScopedWriter, StreamCapture, StreamCreator, StreamPool, Tainter,
        TainterLender,
    };
    use alloc::string::String;
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use alloc::{format, vec};
    use cubecl_environment::stream::StreamId;
    use cubecl_ir::MemoryDeviceProperties;
    use cubecl_runtime::server::DeviceCaptures;

    pub const MAX_STREAM_COUNT: u8 = 4;

    pub struct TestStream {
        memory: MemoryManagement<BytesStorage>,
    }

    impl core::fmt::Debug for TestStream {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("TestStream").finish()
        }
    }

    impl Tainter for TestStream {
        fn failure(&self, binding: &BufferBinding) -> Option<FailureId> {
            self.memory.failure(&binding.memory, binding.range())
        }

        fn taint(
            &mut self,
            binding: &BufferBinding,
            failure: FailureId,
            failures: &mut ErrorGraph,
        ) {
            self.memory
                .taint(&binding.memory, binding.range(), failure, failures)
        }

        fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph) {
            self.memory
                .written(&binding.memory, binding.range(), failures)
        }
    }

    #[derive(Debug)]
    pub struct TestStreamCreator {
        config: MemoryConfiguration,
        properties: MemoryDeviceProperties,
        logger: Arc<ServerLogger>,
    }

    impl StreamCreator for TestStreamCreator {
        type Stream = TestStream;
        type Error = ServerError;

        fn create(&mut self) -> Result<Self::Stream, ServerError> {
            Ok(TestStream {
                memory: MemoryManagement::from_configuration(
                    BytesStorage::default(),
                    &self.properties,
                    self.config.clone(),
                    self.logger.clone(),
                    MemoryManagementOptions::new("write scope harness"),
                ),
            })
        }
    }

    /// A server reduced to its streams, its failures and one capture window.
    pub struct Device {
        pub tainter: PoolTainter<TestStreamCreator>,
        /// One capture window for the whole device, so the tests can check what a scope tells it.
        pub capture: StreamCapture,
    }

    impl TainterLender for Device {
        type Creator = TestStreamCreator;

        fn lend_tainter(&mut self) -> &mut PoolTainter<TestStreamCreator> {
            &mut self.tainter
        }
    }

    impl ScopedWriter for Device {
        type Streams = Self;

        fn write_streams(&mut self) -> &mut Self::Streams {
            self
        }

        fn capturing_mut(&mut self, _stream: StreamId) -> Option<&mut StreamCapture> {
            Some(&mut self.capture)
        }
    }

    /// A buffer the harness allocated.
    pub struct Buffer {
        /// Owns the allocation; dropping it frees the slice.
        _handle: Handle,
        pub binding: BufferBinding,
        /// What the model believes, byte by byte: `true` where the last work that was going to
        /// write the byte failed and nothing has written it since.
        pub stale: Vec<bool>,
    }

    impl Buffer {
        /// The binding for `range`, as a caller slicing into the buffer builds one.
        pub fn slice(&self, range: &core::ops::Range<u64>) -> BufferBinding {
            let mut binding = self.binding.clone();
            binding.offset_start = Some(range.start);
            binding.offset_end = Some(binding.size - range.end);
            binding
        }

        pub fn size(&self) -> u64 {
            self.binding.size
        }
    }

    /// A tiny deterministic generator, so a failing seed reproduces exactly.
    pub struct Rng(u64);

    impl Rng {
        pub fn next(&mut self) -> u64 {
            // SplitMix64.
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }

        pub fn below(&mut self, bound: usize) -> usize {
            (self.next() % bound.max(1) as u64) as usize
        }

        pub fn chance(&mut self, percent: u64) -> bool {
            self.next() % 100 < percent
        }
    }

    pub struct Harness {
        pub device: Device,
        pub buffers: Vec<Buffer>,
        pub rng: Rng,
    }

    pub fn error(reason: &str) -> ServerError {
        ServerError::Generic {
            reason: reason.into(),
            backtrace: Default::default(),
        }
    }

    pub fn reason(error: &ServerError) -> String {
        format!("{error}")
    }

    impl Harness {
        pub fn new(config: MemoryConfiguration, seed: u64) -> Self {
            let properties = MemoryDeviceProperties::new(128 * 1024, 32);
            let logger = Arc::new(ServerLogger::default());
            let factory = TestStreamCreator {
                config,
                properties,
                logger: logger.clone(),
            };
            Self {
                device: Device {
                    tainter: PoolTainter::new(
                        StreamPool::new(factory, MAX_STREAM_COUNT, 0),
                        logger,
                    ),
                    capture: StreamCapture::new(&DeviceCaptures::default()),
                },
                buffers: Vec::new(),
                rng: Rng(seed),
            }
        }

        /// The failures the device holds.
        pub fn graph(&self) -> &ErrorGraph {
            self.device.tainter.parts().graph
        }

        /// Fails when the bytes `binding` names carry a failure.
        pub fn read(&self, binding: &BufferBinding) -> Result<(), ServerError> {
            self.device.tainter.ensure_written([binding].into_iter())
        }

        /// Settle a scope over `written`, with `outcome` as the work's result.
        pub fn write(&mut self, written: BufferBinding, outcome: Result<(), ServerError>) {
            let _ = ExecuteScope::over(&mut self.device, StreamId::current(), vec![written])
                .execute(|_| outcome);
        }

        pub fn stream_id(&mut self) -> StreamId {
            StreamId {
                value: self.rng.next() % (MAX_STREAM_COUNT as u64 * 2),
            }
        }

        /// Allocate on a random stream: reserve, then bind, as every server does.
        pub fn alloc(&mut self) -> BufferBinding {
            let id = self.stream_id();
            let size = 32 * (1 + self.rng.below(64)) as u64;
            let handle = Handle::new(service(), id, size);

            let (pool, graph, _) = self.device.tainter.parts_mut();
            let stream = pool.get_or_create(&id).unwrap();
            let reserved = match stream.memory.reserve(size, PageUpdate::Allow, graph) {
                Ok(reserved) => reserved,
                Err(err) => panic!("the harness should never outgrow its pools: {err}"),
            };
            stream
                .memory
                .bind(reserved, handle.memory.clone(), 0, graph);

            let binding = handle.clone().binding();
            self.buffers.push(Buffer {
                binding: binding.clone(),
                _handle: handle,
                stale: vec![false; size as usize],
            });
            binding
        }

        /// A random byte range of a `size`-byte buffer: the whole thing half the time, a proper
        /// slice of it otherwise.
        pub fn pick_range(&mut self, size: u64) -> core::ops::Range<u64> {
            if self.rng.chance(50) {
                return 0..size;
            }
            let start = self.rng.below(size as usize) as u64;
            let end = start + 1 + self.rng.below((size - start) as usize) as u64;
            start..end
        }

        /// Clean up a random stream's memory.
        pub fn cleanup(&mut self) {
            let id = self.stream_id();
            let cleanup = match self.rng.chance(50) {
                true => Cleanup::Explicit,
                false => Cleanup::Periodic,
            };
            let (pool, graph, _) = self.device.tainter.parts_mut();
            if let Some(stream) = pool.get_mut(&id) {
                stream.memory.cleanup(cleanup, graph);
            }
        }

        /// Clean up every stream's memory.
        pub fn sweep(&mut self) {
            let (pool, graph, _) = self.device.tainter.parts_mut();
            for stream in pool.streams_mut() {
                stream.memory.cleanup(Cleanup::Explicit, graph);
            }
        }
    }
}
