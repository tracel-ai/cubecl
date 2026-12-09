use super::{PoolTainter, StreamFactory, StreamMemory};

/// A multi-stream that lends the write scope its [`PoolTainter`]. Implemented by the crate's
/// two multi-streams only: it cannot be named outside the crate.
pub trait TainterLender {
    /// The creator of the multi-stream's streams.
    type Factory: StreamFactory<Stream: StreamMemory>;

    /// The multi-stream's streams and failures.
    fn lend_tainter(&mut self) -> &mut PoolTainter<Self::Factory>;
}
