//! A wgpu stream's memories: the main one every buffer a user allocates lives
//! in, and the ones the stream keeps for its own reads and launches.

use crate::{WgpuResource, WgpuStorage};
use cubecl_core::{MemoryConfiguration, server::IoError};
use cubecl_environment::sync::Arc;
use cubecl_ir::MemoryDeviceProperties;
use cubecl_server::{
    info_memory::{InfoMemory, SlotReuse},
    logging::ServerLogger,
    memory_management::{
        AuxiliaryMemoryReport, ErrorGraph, ManagedMemoryBinding, MemoryAllocationMode,
        MemoryManagement, MemoryManagementOptions, PageUpdate,
    },
};
use wgpu::BufferUsages;

const STAGING: &str = "Staging CPU Memory";

/// The memory every buffer a user allocates lives in, laid out as `config`
/// says.
pub(crate) fn main_memory(
    device: &wgpu::Device,
    properties: &MemoryDeviceProperties,
    config: MemoryConfiguration,
    logger: Arc<ServerLogger>,
    use_vulkan_compiler: bool,
) -> MemoryManagement<WgpuStorage> {
    MemoryManagement::from_configuration(
        WgpuStorage::new(
            device.clone(),
            BufferUsages::STORAGE
                | BufferUsages::COPY_SRC
                | BufferUsages::COPY_DST
                | BufferUsages::INDIRECT,
            use_vulkan_compiler,
        ),
        properties,
        config,
        logger,
        MemoryManagementOptions::new("Main GPU Memory"),
    )
}

/// The memory a stream's launches read their info from: shapes, strides,
/// scalars and Vulkan address buffers, bound as uniforms.
pub(crate) fn info_memory(
    device: &wgpu::Device,
    properties: &MemoryDeviceProperties,
    use_vulkan_compiler: bool,
) -> InfoMemory<WgpuStorage> {
    // TODO: In the future this should not need STORAGE, if cube writes out all
    // uniforms as having <uniform> usage.
    let storage = WgpuStorage::new(
        device.clone(),
        BufferUsages::UNIFORM | BufferUsages::STORAGE | BufferUsages::COPY_DST,
        use_vulkan_compiler,
    );
    // A queued write lands at the next submit, ahead of the launches still
    // waiting in the encoder.
    InfoMemory::new(storage, properties, SlotReuse::AfterSubmit)
}

/// The staging buffers a stream's reads map.
///
/// It never backs a buffer a user holds, so it is never relocated and does
/// not take the main memory's layout: it has one page per allocation.
#[derive(Debug)]
pub struct AuxiliaryMemory {
    staging: MemoryManagement<WgpuStorage>,
    /// The failure store this memory sheds into.
    ///
    /// Only the main memory's allocations back a user's buffer, so only they
    /// can ever carry a failure. This memory still needs a store to shed
    /// into (the signatures are the same), and every decrement it makes is
    /// of `None`, so this one stays empty forever.
    failures: ErrorGraph,
}

impl AuxiliaryMemory {
    pub(crate) fn new(
        device: &wgpu::Device,
        properties: &MemoryDeviceProperties,
        logger: Arc<ServerLogger>,
    ) -> Self {
        let staging = MemoryManagement::from_configuration(
            WgpuStorage::new(
                device.clone(),
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                false,
            ),
            properties,
            // A mapped buffer is mapped whole, so two reads cannot share one.
            MemoryConfiguration::ExclusivePages,
            logger,
            MemoryManagementOptions::new(STAGING).mode(MemoryAllocationMode::Auto),
        );

        Self {
            staging,
            failures: ErrorGraph::default(),
        }
    }

    /// The bytes this memory holds from the device.
    pub(crate) fn bytes_allocated(&self) -> u64 {
        self.staging.bytes_allocated()
    }

    /// What this memory holds.
    pub(crate) fn report(&self) -> AuxiliaryMemoryReport {
        AuxiliaryMemoryReport {
            name: STAGING.to_string(),
            pools: self.staging.memory_report(),
        }
    }

    pub(crate) fn reserve_staging(
        &mut self,
        size: u64,
    ) -> Result<(WgpuResource, ManagedMemoryBinding), IoError> {
        let handle = self
            .staging
            .reserve(size, PageUpdate::Allow, &mut self.failures)?;
        let binding = handle.binding();
        let resource = self
            .staging
            .get_resource(binding.clone(), None, None)
            .unwrap();

        Ok((resource, binding))
    }
}
