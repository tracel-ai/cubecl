//! The port and owner-scope specification of a prepared tile launch: [`TileLaunchSpec`].

use crate::launch::arg::destination::input_slot::InputSlot;
use crate::launch::arg::destination::operand_port::OperandPort;
use crate::launch::arg::destination::owner_contract::OwnerContract;

/// The unbound input ports, optional unbound output port, and [`OwnerContract`] of a prepared
/// [`TileLauncher`](super::TileLauncher).
///
/// A `None` entry marks a port that cannot accept a caller-bound operand (for example, an input
/// served by a hardware copy engine requiring a concrete buffer, or an output updated atomically).
#[derive(Clone, Debug)]
pub struct TileLaunchSpec {
    /// Per-slot unbound input ports (Position Usage: indexed by [`InputSlot::index`]).
    pub inputs: Vec<Option<OperandPort>>,
    /// The unbound output port, or `None` when the launch cannot write into a write-once sink.
    pub output: Option<OperandPort>,
    /// The scope and axis coverage upheld when calling the output destination.
    pub owner_contract: OwnerContract,
}

impl TileLaunchSpec {
    /// The unbound input port at `slot`, or `None` when `slot` is out of range or cannot be
    /// caller-bound.
    pub fn input(&self, slot: InputSlot) -> Option<&OperandPort> {
        self.inputs.get(slot.index)?.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::partition::compute_scope::ComputeScope;

    #[test]
    fn input_returns_none_for_missing_or_out_of_range_slot() {
        let spec = TileLaunchSpec {
            inputs: vec![None],
            output: None,
            owner_contract: OwnerContract {
                scope: ComputeScope::Unit,
                covered_axes: Vec::new(),
                uniform_consume: true,
            },
        };
        assert!(spec.input(InputSlot { index: 0 }).is_none());
        assert!(spec.input(InputSlot { index: 1 }).is_none());
    }
}
