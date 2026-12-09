use crate::compute::{cpu_kernel::CpuCompiledKernel, stream::CpuStream};
use cubecl_common::bytes::Bytes;
use cubecl_core::{
    CubeDim, MemoryConfiguration,
    ir::MemoryDeviceProperties,
    server::{DeviceCaptures, MetadataBindingInfo},
};
use cubecl_environment::stream::StreamId;
use cubecl_llvm::PlironEngine;
use cubecl_server::{
    logging::ServerLogger,
    memory_management::ErrorGraph,
    server::ServerError,
    storage::{BytesResource, ManagedResource},
    stream::{StreamFactory, scheduler::SchedulerStreamBackend},
};
use std::sync::Arc;

/// Defines tasks that can be scheduled on a cpu stream.
pub enum ScheduleTask {
    /// Represents a task to write data to a buffer.
    Write {
        data: Bytes,
        buffer: ManagedResource<BytesResource>,
    },
    /// Represents a task to execute a kernel.
    Execute {
        stream_id: StreamId,
        pliron_engine: PlironEngine,
        bindings: BindingsResource,
        cube_dim: CubeDim,
        cube_count: [u32; 3],
    },
}

impl ScheduleTask {
    /// The run of `kernel` over `cube_count` cubes on `bindings`, issued on `stream_id`.
    pub fn execute(
        kernel: &CpuCompiledKernel,
        cube_count: [u32; 3],
        bindings: BindingsResource,
        stream_id: StreamId,
    ) -> Self {
        let pliron_engine = kernel
            .mlir
            .repr
            .clone()
            .expect("the compiler should refuse a kernel without a representation")
            .expect_jit();
        Self::Execute {
            stream_id,
            pliron_engine,
            bindings,
            cube_dim: kernel.mlir.cube_dim,
            cube_count,
        }
    }
}

impl core::fmt::Debug for ScheduleTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Write { data, buffer } => f
                .debug_struct("Write")
                .field("data", data)
                .field("buffer", buffer)
                .finish(),
            Self::Execute {
                stream_id,
                pliron_engine: _,
                bindings: _,
                cube_dim,
                cube_count,
            } => f
                .debug_struct("Execute")
                .field("stream_id", stream_id)
                .field("cube_dim", cube_dim)
                .field("cube_count", cube_count)
                .finish(),
        }
    }
}

/// Represents a collection of resources and bindings for a compute task.
#[derive(Debug)]
pub struct BindingsResource {
    /// List of cpu resources used in the task.
    pub resources: Vec<ManagedResource<BytesResource>>,
    /// Metadata for uniform bindings.
    pub info: MetadataBindingInfo,
}

/// Represents a cpu backend for scheduling tasks on streams.
#[derive(Debug)]
pub struct ScheduledCpuBackend {
    /// Factory for creating cpu streams.
    factory: CpuStreamFactory,
}

/// Factory for creating cpu streams with specific configurations.
#[derive(Debug)]
pub struct CpuStreamFactory {
    memory_properties: MemoryDeviceProperties,
    memory_config: MemoryConfiguration,
    logger: Arc<ServerLogger>,
    captures: DeviceCaptures,
}

impl StreamFactory for CpuStreamFactory {
    type Stream = CpuStream;

    fn create(&mut self) -> Result<Self::Stream, ServerError> {
        Ok(CpuStream::new(
            self.memory_properties.clone(),
            self.memory_config.clone(),
            self.logger.clone(),
            &self.captures,
        ))
    }
}

impl ScheduledCpuBackend {
    /// Creates a new [`ScheduledCpuBackend`] with the given configurations.
    pub fn new(
        memory_properties: MemoryDeviceProperties,
        memory_config: MemoryConfiguration,
        logger: Arc<ServerLogger>,
        captures: DeviceCaptures,
    ) -> Self {
        Self {
            factory: CpuStreamFactory {
                memory_properties,
                memory_config,
                logger,
                captures,
            },
        }
    }
}

impl SchedulerStreamBackend for ScheduledCpuBackend {
    type Task = ScheduleTask;
    type Stream = CpuStream;
    type Factory = CpuStreamFactory;

    fn enqueue(task: Self::Task, stream: &mut Self::Stream, failures: &mut ErrorGraph) {
        stream.enqueue_task(task, failures);
    }

    fn flush(stream: &mut Self::Stream, _failures: &mut ErrorGraph) {
        stream.submit();
    }

    fn factory(&mut self) -> &mut Self::Factory {
        &mut self.factory
    }

    fn requires_isolation(stream: &Self::Stream) -> bool {
        // For the whole prepare → record window: planning runs must prime this
        // stream's own pools, and recording must keep tasks isolated to this
        // stream without interleaving.
        stream.is_capturing()
    }
}
