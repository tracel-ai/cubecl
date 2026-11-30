//! A destination's host half: the [`DestinationLaunch`].

use cubecl::prelude::*;

use crate::launch::arg::destination::Destination;

/// [`Destination`]'s host half: how what the launch built becomes the argument.
pub trait DestinationLaunch: Destination {
    /// What the argument is made from, before the kernel's element types it.
    type Operand;

    /// The runtime argument `operand` makes at element `E`, the one the kernel's
    /// [`Arg`](Destination::Arg) receives.
    fn arg<E: Numeric>(operand: Self::Operand) -> <Self::Arg<E> as LaunchArg>::RuntimeArg;
}
