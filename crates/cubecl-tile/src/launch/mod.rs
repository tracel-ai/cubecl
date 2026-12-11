//! Binding tensors to a kernel and launching it: the [`Launcher`](crate::Launcher), each operand's
//! comptime `spec`, the `binding` that builds it from a tensor, the `arg`s the kernel receives, and
//! the [`Vectorization`] that settles each operand's width.

pub(crate) mod arg;
pub(crate) mod base;
pub(crate) mod binding;
pub(crate) mod device_limits;
pub(crate) mod lined_operands;
#[cfg(test)]
pub(crate) mod test_launches;

pub use crate::operand::boundary::BoundaryPolicy;
pub use crate::operand::copy_engine::{
    CopyEngine, MemoryKind, MoveDestination, MoveFill, MoveSource, TensorMapFacts,
};
pub use crate::operand::decline::{Decline, LhsVectorMisfit};
pub use crate::spec::vectorization::{MaskedExtent, VectorRequirement, Vectorization};
pub use arg::accumulate::{AccumulateArg, AccumulateArgLaunch};
pub use arg::destination::{
    Buffered, ChainedServed, ChainedTransform, Destination, DestinationLaunch, InputSlot,
    MappedDestination, MappedOpenedDestination, MappedServedDestination, OpenedDestination,
    OpenedDestinationExpand, OperandPort, OwnerContract, ServedDestination,
    ServedDestinationExpand, SinkLaunch, SinkLaunchVisitor, TileLaunchReceiver, TileLaunchSpec,
    TileLauncher, TileTransform, TileTransformLaunch, TmaStored,
};
pub use arg::last_arrival::LastArrival;
pub use arg::output::{Output, OutputArgs};
pub use arg::relay::Relay;
pub use arg::stored_tile_operand::StoredTileOperand;
pub use arg::tile_operand::TileOperand;
pub use arg::tma::{TmaBox, TmaCoordinates, TmaLanding, TmaTerm};
pub use base::Grid;
pub use binding::{Arg, Bound, Labelled, Unbound, Unlabelled};
