//! Symmetric prepared tile launch seam: [`TileLauncher`].

use cubecl::prelude::LaunchArg;

use crate::launch::arg::destination::input_slot::InputSlot;
use crate::launch::arg::destination::launch::DestinationLaunch;
use crate::launch::arg::destination::tile_launch_spec::TileLaunchSpec;
use crate::launch::arg::tile_operand::TileOperand;
use crate::launch::binding::Unbound;
use crate::operand::decline::Decline;

/// Why a launcher declined a caller-bound input at a slot it does not serve.
const UNSERVED_INPUT_SLOT: Decline = Decline::Unserved {
    why: "this launch accepts no caller-bound operand at that input slot",
};

/// Why a launcher declined a caller-bound input pair it does not serve.
const UNSERVED_INPUT_PAIR: Decline = Decline::Unserved {
    why: "this launch accepts no pair of caller-bound input operands",
};

/// A prepared tile kernel launch that can bind caller-supplied [`TileOperand`] inputs and a
/// [`DestinationLaunch`] output once its [`TileLaunchSpec`] is known.
///
/// # Assumptions
///
/// - Each closure passed to [`launch_into`](Self::launch_into),
///   [`launch_with_input`](Self::launch_with_input), or
///   [`launch_with_pair`](Self::launch_with_pair) builds its operand from the exact [`Unbound`] it
///   receives, matching the port's `width_count` and `element_count`.
///
/// # Guarantees
///
/// - [`spec`](Self::spec) reports the exact [`Unbound`], `width_count`, and `element_count` handed
///   to each launch closure.
/// - Any launch method returns `Err(Decline::Unserved)` without dispatching a kernel when a
///   requested input slot or output port is `None` in [`spec`](Self::spec).
/// - Once launched, the kernel invokes [`ServedDestination::open`](super::ServedDestination::open),
///   [`OpenedDestination::consume`](super::OpenedDestination::consume),
///   [`OpenedDestination::close`](super::OpenedDestination::close), and
///   [`ServedDestination::finish`](super::ServedDestination::finish) in accordance with
///   [`TileLaunchSpec::owner_contract`].
pub trait TileLauncher: Sized {
    /// The input ports, output port, and owner contract of this prepared launch.
    fn spec(&self) -> &TileLaunchSpec;

    /// Launch with pre-bound inputs, writing through `O` built from the output port's [`Unbound`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when the launch has no unbound output port or cannot run with
    /// pre-bound inputs, or [`Decline::Broken`] if launch invariants fail.
    fn launch_into<O: DestinationLaunch>(
        self,
        sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline>;

    /// Launch with one caller-bound input `I` at `slot` and output destination `O`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `slot` or the output port is `None` in
    /// [`spec`](Self::spec), or [`Decline::Broken`] if launch invariants fail.
    fn launch_with_input<I: TileOperand, O: DestinationLaunch>(
        self,
        _slot: InputSlot,
        _input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
        _sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline> {
        Err(UNSERVED_INPUT_SLOT)
    }

    /// Launch with two caller-bound inputs `I0` (slot 0) and `I1` (slot 1) and output destination
    /// `O`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when either input slot or the output port is `None` in
    /// [`spec`](Self::spec), or [`Decline::Broken`] if launch invariants fail.
    fn launch_with_pair<I0: TileOperand, I1: TileOperand, O: DestinationLaunch>(
        self,
        _first: impl FnOnce(Unbound) -> <I0::Arg as LaunchArg>::RuntimeArg,
        _second: impl FnOnce(Unbound) -> <I1::Arg as LaunchArg>::RuntimeArg,
        _sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline> {
        Err(UNSERVED_INPUT_PAIR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::arg::destination::buffered::Buffered;
    use crate::launch::arg::destination::owner_contract::OwnerContract;
    use crate::launch::arg::stored_tile_operand::StoredTileOperand;
    use crate::space::partition::compute_scope::ComputeScope;

    struct StubLauncher {
        spec: TileLaunchSpec,
    }

    impl TileLauncher for StubLauncher {
        fn spec(&self) -> &TileLaunchSpec {
            &self.spec
        }

        fn launch_into<O: DestinationLaunch>(
            self,
            _sink: impl FnOnce(Unbound) -> O::Operand,
        ) -> Result<(), Decline> {
            Err(Decline::Unserved { why: "stub" })
        }
    }

    fn stub() -> StubLauncher {
        StubLauncher {
            spec: TileLaunchSpec {
                inputs: Vec::new(),
                output: None,
                owner_contract: OwnerContract {
                    scope: ComputeScope::Unit,
                    covered_axes: Vec::new(),
                    uniform_consume: true,
                },
            },
        }
    }

    #[test]
    fn default_launch_with_input_declines_unserved() {
        let err = stub()
            .launch_with_input::<StoredTileOperand, Buffered>(
                InputSlot { index: 0 },
                |_| unreachable!("declined before calling input closure"),
                |_| unreachable!("declined before calling sink closure"),
            )
            .unwrap_err();
        assert!(matches!(err, Decline::Unserved { .. }));
    }

    #[test]
    fn default_launch_with_pair_declines_unserved() {
        let err = stub()
            .launch_with_pair::<StoredTileOperand, StoredTileOperand, Buffered>(
                |_| unreachable!("declined before calling first closure"),
                |_| unreachable!("declined before calling second closure"),
                |_| unreachable!("declined before calling sink closure"),
            )
            .unwrap_err();
        assert!(matches!(err, Decline::Unserved { .. }));
    }
}
