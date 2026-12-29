//! The [`Destination`] seam, through which a kernel stores into [`Output`](crate::Output) or a
//! caller's own argument, or hands each output tile it computes to the op that reads it.

use cubecl::prelude::*;

use crate::Partitioning;
use crate::launch::arg::destination::ServedDestination;

/// Which launch argument carries a kernel's output and how the kernel serves it: a storing
/// destination serves the output as a [`Tile`](crate::Tile), one that carries a state across the
/// output tiles is the next op fused into the routine.
///
/// # Assumptions
///
/// A kernel serves its destination once ([`serve`](Self::serve)), under its one partitioning.
///
/// # Guarantees
///
/// Every implementation's [`serve`](Self::serve) stores in lines of its `V` where the argument
/// does not state its own width.
#[cube]
pub trait Destination: Send + Sync + 'static {
    /// The launch argument carrying the output and its spec, at element `E`.
    type Arg<E: Numeric>: LaunchArg + CubeType;
    /// The destination as served to the kernel, built once by [`serve`](Self::serve).
    type Served<E: Numeric>: ServedDestination;

    /// Build the destination for the kernel under `partitioning`. The argument is taken by
    /// `&mut`, as the launch
    /// function's parameter must be: a launch declares what it writes from its signature
    /// ([`TileTensor`](crate::TileTensor)'s read and written operands).
    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> Self::Served<E>;
}
