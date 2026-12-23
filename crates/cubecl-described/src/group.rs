use cubecl_ir::devices::card::CardReport;
use cubecl_server::{
    server::DeviceTransport,
    throughput::{ThroughputKey, ThroughputValue},
};

/// One card of a group.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CardDescription {
    pub report: CardReport,
    /// As for [`describe_with_free_bytes`](crate::DescribedRuntime::describe_with_free_bytes).
    pub free_bytes: Option<u64>,
    /// As for [`describe_with_throughputs`](crate::DescribedRuntime::describe_with_throughputs).
    pub throughputs: Vec<(ThroughputKey, ThroughputValue)>,
}

/// Cards described together, which reach each other as stated here.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CardGroup {
    /// The cards, their devices ascending in this order.
    pub cards: Vec<CardDescription>,
    /// What moves data between the cards, `None` where only the host does.
    pub transport: Option<DeviceTransport>,
}

impl From<CardReport> for CardDescription {
    /// A card with nothing known beyond its report.
    fn from(report: CardReport) -> Self {
        Self {
            report,
            free_bytes: None,
            throughputs: Vec::new(),
        }
    }
}

impl From<Vec<CardDescription>> for CardGroup {
    /// Cards which reach each other through the host alone.
    fn from(cards: Vec<CardDescription>) -> Self {
        Self {
            cards,
            transport: None,
        }
    }
}
