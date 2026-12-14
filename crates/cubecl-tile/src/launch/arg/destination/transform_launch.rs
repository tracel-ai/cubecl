//! Host half of a [`TileTransform`](super::TileTransform): [`TileTransformLaunch`].

use cubecl::prelude::*;

use crate::launch::arg::destination::transform::TileTransform;

/// Host half of [`TileTransform`]: converts a caller's host operand into the launch argument the
/// kernel's [`TileTransform::Arg`] receives.
///
/// # Assumptions
///
/// - `operand` was built from the [`Unbound`](crate::launch::Unbound) handed by the driving
///   routine's [`TileLauncher`](super::TileLauncher), matching its spec and width.
///
/// # Guarantees
///
/// - [`arg`](Self::arg) returns a runtime launch argument matching that spec and width.
pub trait TileTransformLaunch: TileTransform {
    /// Host operand before element specialization.
    type Operand;

    /// Convert `operand` into the runtime argument for element `E`.
    fn arg<E: Numeric>(operand: Self::Operand) -> <Self::Arg<E> as LaunchArg>::RuntimeArg;
}
