use cubecl_common::device::DeviceId;
use cubecl_environment::collections::HashMap;
use cubecl_ir::{DeviceProperties, TargetProperties};
use cubecl_server::{
    runtime::DeviceDescription,
    server::{DeviceTransport, MetadataBindingInfo, PeerAccess},
    throughput::{ThroughputKey, ThroughputValue},
};

/// What a server of one described card starts from.
#[derive(Clone, Debug)]
pub struct Card {
    /// The runtime name of this card alone, so what is kept under a name is never shared with
    /// the real card or another described one.
    pub name: &'static str,
    pub properties: DeviceProperties,
    pub target_properties: TargetProperties,
    /// Apple's runtime, which departs from HIP and CUDA.
    pub metal: bool,
    pub info_upload: InfoUpload,
    pub description: DeviceDescription,
    /// What its server may hold, `None` where the report bounds nothing.
    pub capacity_bytes: Option<u64>,
    /// What the available memory counts down from, `None` where the card's server answers no
    /// figure.
    pub reported_capacity_bytes: Option<u64>,
    pub throughputs: HashMap<ThroughputKey, ThroughputValue>,
    pub transport: Option<DeviceTransport>,
    /// Its access to the memory of the other cards of its group.
    pub peer_access: HashMap<DeviceId, PeerAccess>,
}

/// Which words of a launch's info the card's runtime uploads to card memory.
#[derive(Clone, Copy, Debug)]
pub enum InfoUpload {
    /// HIP.
    Whole,
    /// CUDA, which passes the rest by value.
    DynamicTail,
    /// Metal, which hands the info to the encoder.
    Nothing,
}

impl InfoUpload {
    pub fn words(self, info: MetadataBindingInfo) -> Vec<u64> {
        match self {
            Self::Whole => info.data,
            Self::DynamicTail => info
                .data
                .into_iter()
                .skip(info.dynamic_metadata_offset)
                .collect(),
            Self::Nothing => Vec::new(),
        }
    }
}
