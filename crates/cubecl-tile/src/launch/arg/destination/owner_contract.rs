//! The scope and axis coverage an anchor launch upholds when calling its destination:
//! [`OwnerContract`].

use crate::space::dimension::Dimension;
use crate::space::partition::compute_scope::ComputeScope;

/// The execution scope and output-axis coverage an anchor launch upholds for every owner that
/// opens and consumes tiles through its [`Destination`](super::Destination).
///
/// Downstream stateful destinations inspect this contract at bind time and decline with
/// [`Decline::Unserved`](crate::launch::Decline::Unserved) when their required scope or axis
/// coverage is not met.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnerContract {
    /// The scope of the owner region passed to
    /// [`ServedDestination::open`](super::ServedDestination::open).
    pub scope: ComputeScope,
    /// Output dimensions covered completely within one owner's `open..close` sequence
    /// (Position Usage: scanned in order to verify axis coverage).
    pub covered_axes: Vec<Dimension>,
    /// Whether every unit of the owner reaches
    /// [`OpenedDestination::consume`](super::OpenedDestination::consume) in uniform control flow.
    pub uniform_consume: bool,
}

impl OwnerContract {
    /// Whether `dimension` is completely covered within one owner's `open..close` sequence.
    pub fn covers(&self, dimension: Dimension) -> bool {
        self.covered_axes.contains(&dimension)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covers_reports_listed_and_unlisted_dimensions() {
        const M: Dimension = Dimension(0);
        const N: Dimension = Dimension(1);
        let contract = OwnerContract {
            scope: ComputeScope::Plane,
            covered_axes: vec![N],
            uniform_consume: true,
        };
        assert!(contract.covers(N));
        assert!(!contract.covers(M));
    }
}
