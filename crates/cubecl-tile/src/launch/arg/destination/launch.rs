//! A destination's host half: the [`DestinationLaunch`].

use cubecl::prelude::*;

use crate::launch::arg::destination::Destination;

/// [`Destination`]'s host half: how what the launch built becomes the argument.
///
/// # Assumptions
///
/// [`arg`](Self::arg) is given an operand built from the [`Unbound`](crate::Unbound) a
/// [`SinkLaunch`](super::SinkLaunch) hands its sink, at that spec and width. An implementation
/// may panic on an operand it cannot carry, which it names.
///
/// # Guarantees
///
/// Every implementation's [`arg`](Self::arg) returns an argument at the spec and width of that
/// `Unbound`: the kernel reads it at the spec it derived.
pub trait DestinationLaunch: Destination {
    /// What the argument is made from, before the kernel's element types it.
    type Operand;

    /// The runtime argument `operand` makes at element `E`, the one the kernel's
    /// [`Arg`](Destination::Arg) receives.
    fn arg<E: Numeric>(operand: Self::Operand) -> <Self::Arg<E> as LaunchArg>::RuntimeArg;
}
