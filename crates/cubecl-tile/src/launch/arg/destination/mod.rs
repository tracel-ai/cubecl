//! The [`Destination`] seam, through which a kernel stores into [`Output`](crate::Output) or a
//! caller's own argument, or hands each output tile it computes to the op that reads it, and the
//! destinations the crate offers.

mod base;
mod buffered;
mod chained_transform;
mod input_slot;
mod launch;
mod mapped_destination;
mod mapped_opened;
mod mapped_served;
mod operand_port;
mod owner_contract;
mod sink_launch;
mod sink_launch_visitor;
mod tile_launch_receiver;
mod tile_launch_spec;
mod tile_launcher;
mod tma_stored;
mod transform;
mod transform_launch;

pub use crate::tile::destination::{
    OpenedDestination, OpenedDestinationExpand, ServedDestination, ServedDestinationExpand,
};
pub use base::Destination;
pub use buffered::Buffered;
pub use chained_transform::{ChainedServed, ChainedTransform};
pub use input_slot::InputSlot;
pub use launch::DestinationLaunch;
pub use mapped_destination::MappedDestination;
pub use mapped_opened::MappedOpenedDestination;
pub use mapped_served::MappedServedDestination;
pub use operand_port::OperandPort;
pub use owner_contract::OwnerContract;
pub use sink_launch::SinkLaunch;
pub use sink_launch_visitor::SinkLaunchVisitor;
pub use tile_launch_receiver::TileLaunchReceiver;
pub use tile_launch_spec::TileLaunchSpec;
pub use tile_launcher::TileLauncher;
pub use tma_stored::TmaStored;
pub use transform::TileTransform;
pub use transform_launch::TileTransformLaunch;
