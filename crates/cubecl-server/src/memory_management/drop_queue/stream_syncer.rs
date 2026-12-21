use crate::server::ServerError;

/// A fence on one stream, which syncs with every command submitted to that
/// stream before the fence was recorded.
pub trait StreamSyncer: Sized {
    /// Block the host until the fence's stream reaches the fence.
    ///
    /// # Guarantees
    ///
    /// `Ok` only once every command submitted to the fence's stream before it
    /// was recorded completed. Other streams' work is not synced with.
    ///
    /// # Errors
    ///
    /// The fault the sync reveals, when the stream itself failed.
    fn sync_host(self) -> Result<(), ServerError>;

    /// Whether the fence's stream has reached the fence, asked without
    /// waiting on the device.
    ///
    /// # Guarantees
    ///
    /// Never blocks on the device. `Ok(true)` only once every command
    /// submitted to the fence's stream before it was recorded completed, as
    /// [`sync_host`](Self::sync_host) returning `Ok` would.
    ///
    /// # Errors
    ///
    /// The fault the query reveals, when the stream itself failed: the same
    /// fault [`sync_host`](Self::sync_host) would return.
    fn is_reached(&self) -> Result<bool, ServerError>;
}
