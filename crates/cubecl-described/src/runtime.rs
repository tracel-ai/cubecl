use cubecl_common::device::DeviceId;
use cubecl_ir::{TargetProperties, devices::card::CardReport};
use cubecl_server::{
    device::DescribedDevice,
    runtime::{DeviceDescription, Runtime},
    throughput::{ThroughputKey, ThroughputValue},
};
use cubecl_zspace::{Shape, Strides, striding::has_pitched_row_major_strides};

use crate::{
    group::{CardDescription, CardGroup},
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
        Self::describe_alone(CardDescription {
            report,
            free_bytes: None,
            throughputs: Vec::new(),
        })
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
        Self::describe_alone(CardDescription {
            report,
            free_bytes: Some(free_bytes),
            throughputs: Vec::new(),
        })
    }

    /// [`describe`](Self::describe) for a card whose `throughputs` are known: its client
    /// answers them as measured ones, and none for any other key. `free_bytes`, when given, is
    /// as for [`describe_with_free_bytes`](Self::describe_with_free_bytes).
    ///
    /// # Errors
    ///
    /// [`DescribeError`]
    pub fn describe_with_throughputs(
        report: CardReport,
        free_bytes: Option<u64>,
        throughputs: impl IntoIterator<Item = (ThroughputKey, ThroughputValue)>,
    ) -> Result<DescribedDevice, DescribeError> {
        Self::describe_alone(CardDescription {
            report,
            free_bytes,
            throughputs: throughputs.into_iter().collect(),
        })
    }

    /// New devices for the cards of `group`, in its order and ascending, which reach each other
    /// as it states. A card outside the group is reached through the host.
    ///
    /// # Errors
    ///
    /// [`DescribeError`], with none of the cards described.
    pub fn describe_group(group: CardGroup) -> Result<Vec<DescribedDevice>, DescribeError> {
        CardRegistrar::register(group)
    }
}

impl DescribedRuntime {
    fn describe_alone(card: CardDescription) -> Result<DescribedDevice, DescribeError> {
        let devices = Self::describe_group(CardGroup {
            cards: vec![card],
            transport: None,
            peer_access: Default::default(),
        })?;
        Ok(devices[0].clone())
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
