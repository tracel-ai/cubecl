//! What receives a kernel named by a value once prepared for a sink: the [`SinkLaunchVisitor`].

use crate::launch::arg::destination::SinkLaunch;
use crate::operand::decline::Decline;

/// What a kernel named by a value rather than a type is handed to, once prepared for a sink: each
/// value prepares a launch of its own type, so what receives it takes any [`SinkLaunch`].
pub trait SinkLaunchVisitor {
    /// What the visitor makes of the launch it receives.
    type Output;

    /// Receive the launch the value named, or why it could not be prepared.
    fn visit<L: SinkLaunch>(self, prepared: Result<L, Decline>) -> Self::Output;
}
