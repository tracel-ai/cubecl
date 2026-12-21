use super::{PoolTainter, StreamCreator, Tainter};

/// A multi-stream that lends the write scope its [`PoolTainter`]. Implemented by the crate's
/// two multi-streams and its test harness only: it cannot be named outside the crate.
///
/// # Guarantees
///
/// - [`lend_tainter`](Self::lend_tainter) answers the same [`PoolTainter`] on every call.
pub trait TainterLender {
    /// The creator of the multi-stream's streams.
    type Creator: StreamCreator<Stream: Tainter>;

    /// The multi-stream's streams and failures.
    fn lend_tainter(&mut self) -> &mut PoolTainter<Self::Creator>;
}
