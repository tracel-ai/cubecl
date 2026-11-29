//! Binding tensors to a kernel and launching it: the [`Launcher`](crate::Launcher), each operand's
//! comptime `spec`, the `binding` that builds it from a tensor, the `arg`s the kernel receives, and
//! the [`Vectorization`] that settles each operand's width.

pub(crate) mod arg;
pub(crate) mod base;
pub(crate) mod binding;
pub(crate) mod decline;
pub(crate) mod spec;
pub(crate) mod spread;
pub(crate) mod vectorization;

pub use crate::ops::matmul::leaf::memory::gather::LhsVectorMisfit;
pub use arg::accumulate::{AccumulateArg, AccumulateArgLaunch};
pub use arg::destination::{
    Buffered, Destination, DestinationLaunch, OpenedDestination, OpenedDestinationExpand,
    ServedDestination, ServedDestinationExpand, SinkLaunch, SinkLaunchVisitor, TmaStored,
};
pub use arg::last_arrival::LastArrival;
pub use arg::output::{Output, OutputArgs};
pub use arg::relay::Relay;
pub use arg::stored_tile_operand::StoredTileOperand;
pub use arg::tile_operand::TileOperand;
pub use arg::tma::{TmaBox, TmaCoordinates, TmaLanding, TmaTerm};
pub use base::{Grid, spawnable};
pub use binding::{Arg, Bound, Labelled, Unbound, Unlabelled};
pub use decline::Decline;
pub use spec::{BoundaryPolicy, Delivery};
pub(crate) use spec::{Engine, Issuer, Landing, Route};
pub use spread::SpreadOperand;
pub(crate) use spread::SpreadRequest;
pub use vectorization::{MaskedExtent, VectorRequirement, Vectorization};
