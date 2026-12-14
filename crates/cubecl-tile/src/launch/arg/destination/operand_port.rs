//! One unbound operand port on a prepared tile launch: [`OperandPort`].

use crate::launch::binding::Unbound;

/// One unbound input or output port of a [`TileLauncher`](super::TileLauncher), stating the
/// vector width and element count a caller-bound [`TileOperand`](crate::launch::TileOperand) or
/// [`DestinationLaunch`](super::DestinationLaunch) must match.
#[derive(Clone, Debug)]
pub struct OperandPort {
    /// Vector width (scalars per line) the kernel reads or writes through this port.
    pub width_count: usize,
    /// Exact number of elements the kernel reads or writes through this port.
    pub element_count: usize,
    /// The derived spec and geometry a caller builds its operand from.
    pub unbound: Unbound,
}
