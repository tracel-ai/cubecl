//! The [`Destination`] seam, through which a kernel stores into [`Output`](crate::Output) or a
//! caller's own argument, or hands each output tile it computes to the op that reads it, and the
//! destinations the crate offers.

mod base;
mod buffered;
mod launch;
mod opened;
mod served;
mod sink_launch;
mod sink_launch_visitor;
mod tma_stored;

pub use base::Destination;
pub use buffered::Buffered;
pub use launch::DestinationLaunch;
pub use opened::{OpenedDestination, OpenedDestinationExpand};
pub use served::{ServedDestination, ServedDestinationExpand};
pub use sink_launch::SinkLaunch;
pub use sink_launch_visitor::SinkLaunchVisitor;
pub use tma_stored::TmaStored;
