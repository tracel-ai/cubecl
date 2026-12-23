use cubecl_common::device::DeviceId;
use cubecl_ir::{TargetProperties, devices::card::CardReport};
use cubecl_server::{
    device::DescribedDevice,
    runtime::{DeviceDescription, Runtime},
};
use cubecl_zspace::{Shape, Strides, striding::has_pitched_row_major_strides};

use crate::{
    registry::{CardRegistrar, DescribeError},
    server::DescribedServer,
};

/// The runtime of described cards.
///
/// # Guarantees
///
/// - Its devices are never enumerated, so never chosen for a caller.
/// - A card stays described after its device is released, and its next client starts with no
///   memory held.
#[derive(Debug, Clone)]
pub struct DescribedRuntime;

impl DescribedRuntime {
    /// A new device standing for the card of `report`, distinct from every other one, a card
    /// of an equal report included.
    ///
    /// # Errors
    ///
    /// [`DescribeError`]
    pub fn describe(report: CardReport) -> Result<DescribedDevice, DescribeError> {
        CardRegistrar::register(report)
    }

    /// [`describe`](Self::describe) for a card with `free_bytes` free: its server holds no
    /// more, and answers what is left of it, on HIP too.
    ///
    /// # Errors
    ///
    /// [`DescribeError`]
    pub fn describe_with_free_bytes(
        report: CardReport,
        free_bytes: u64,
    ) -> Result<DescribedDevice, DescribeError> {
        CardRegistrar::register_with_free_bytes(report, free_bytes)
    }
}

impl Runtime for DescribedRuntime {
    type Server = DescribedServer;
    type Device = DescribedDevice;

    // The answer of the CUDA, HIP and Metal runtimes alike: they differ only on a scalar,
    // which HIP accepts.
    fn can_read_tensor(shape: &Shape, strides: &Strides) -> bool {
        shape.is_empty() || has_pitched_row_major_strides(shape, strides)
    }

    fn target_properties() -> TargetProperties {
        // Each card states its own to its server.
        TargetProperties::default()
    }

    fn description(device: &Self::Device) -> Option<DeviceDescription> {
        CardRegistrar::card(device).map(|card| card.description)
    }

    fn enumerate_devices(_type_id: u16) -> Vec<DeviceId> {
        Vec::new()
    }
}
