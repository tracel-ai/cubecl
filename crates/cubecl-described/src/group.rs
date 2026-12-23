use std::collections::BTreeMap;

use cubecl_ir::devices::card::CardReport;
use cubecl_server::{
    server::{DeviceTransport, PeerAccess},
    throughput::{ThroughputKey, ThroughputValue},
};

/// One card of a group.
#[derive(Clone, Debug)]
pub struct CardDescription {
    pub report: CardReport,
    /// As for [`describe_with_free_bytes`](crate::DescribedRuntime::describe_with_free_bytes).
    pub free_bytes: Option<u64>,
    /// As for [`describe_with_throughputs`](crate::DescribedRuntime::describe_with_throughputs).
    pub throughputs: Vec<(ThroughputKey, ThroughputValue)>,
}

/// Cards described together, which reach each other as stated here.
#[derive(Clone, Debug)]
pub struct CardGroup {
    /// The cards, their devices ascending in this order.
    pub cards: Vec<CardDescription>,
    /// What moves data between the cards, `None` where only the host does.
    pub transport: Option<DeviceTransport>,
    /// What the kernels of one card do with the memory of another, keyed by their positions in
    /// `cards`, the launching one first. A pair left out has [`PeerAccess::None`].
    pub peer_access: BTreeMap<(usize, usize), PeerAccess>,
}
