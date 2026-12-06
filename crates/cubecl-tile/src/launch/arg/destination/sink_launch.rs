//! A kernel prepared to store through a destination bound afterwards: the [`SinkLaunch`].

use crate::Launcher;
use crate::launch::Unbound;
use crate::launch::arg::destination::DestinationLaunch;

/// A kernel prepared to store through a [`Destination`](super::Destination) the caller builds
/// afterwards, at [`width`](Self::width): the caller binds the output only once it knows the
/// kernel's spec.
///
/// # Assumptions
///
/// The `sink` given to [`launch`](Self::launch) builds the operand from the
/// [`Unbound`](crate::Unbound) it is handed, not from another spec.
///
/// # Guarantees
///
/// [`launch`](Self::launch) hands the destination its lines [`width`](Self::width) wide, and
/// reads or writes [`elements`](Self::elements) output elements through it.
pub trait SinkLaunch {
    /// The width the kernel hands the destination its lines in.
    fn width(&self) -> usize;

    /// The dense output's element count, which a destination standing for it must cover exactly.
    fn elements(&self) -> usize;

    /// The launch the kernel's own operands were bound under: what a sink binds operands of its
    /// own under, or under a folding of ([`Launcher::folded`]), so they share the kernel's grid.
    /// Every implementation returns the launcher it bound the kernel's operands through.
    fn launcher(&self) -> &Launcher;

    /// Launch through the destination `O`, `sink` building the output's argument from its derived
    /// spec and geometry.
    fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand);
}
