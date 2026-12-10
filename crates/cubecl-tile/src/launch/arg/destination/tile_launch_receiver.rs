//! Receiver for a monomorphized [`TileLauncher`](super::TileLauncher): [`TileLaunchReceiver`].

use crate::launch::arg::destination::tile_launcher::TileLauncher;
use crate::operand::decline::Decline;

/// Receives a prepared [`TileLauncher`] whose concrete type depends on a runtime-selected routine.
///
/// # Assumptions
///
/// - `prepared` was produced by preparing the caller's requested routine on its device.
///
/// # Guarantees
///
/// - [`receive`](Self::receive) consumes the launch at most once and propagates every [`Decline`]
///   without panicking.
pub trait TileLaunchReceiver {
    /// What the receiver returns after handling the prepared launch or its refusal.
    type Output;

    /// Receive the prepared launch or the [`Decline`] explaining why preparation refused it.
    fn receive<L: TileLauncher>(self, prepared: Result<L, Decline>) -> Self::Output;
}
