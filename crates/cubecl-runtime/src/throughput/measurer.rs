use super::{CachedThroughput, ThroughputCache, ThroughputError, ThroughputKey, ThroughputValue};
use crate::client::Client;

/// Measures the peak throughput of a client's device, once per key and device.
pub struct ThroughputMeasurer<'a> {
    client: &'a Client,
}

impl<'a> ThroughputMeasurer<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// The throughput of `key`, cached, or else measured by `probe` with the device to itself.
    pub fn measure(
        &self,
        key: ThroughputKey,
        probe: impl FnOnce() -> Result<ThroughputValue, ThroughputError> + Send,
    ) -> Result<ThroughputValue, ThroughputError> {
        // Before the cache opens: what it holds was measured on a device.
        let utilities = self.client.utilities();
        if !utilities.runs_kernels {
            let stated = utilities.stated_throughputs.get(&key).copied();
            return stated.ok_or(ThroughputError::Disabled);
        }

        let cache = ThroughputCache::get_for_device(self.client.name(), self.client.properties());
        let mut throughputs = CachedThroughput::new(cache);

        if let Some(value) = throughputs.cached(key) {
            return Ok(value);
        }
        if CachedThroughput::probes_disabled() {
            return Err(ThroughputError::Disabled);
        }

        // Kernels queued for compilation compile now, together, rather than in the probe's
        // first launch, inside the time it measures.
        self.client.compile_queued();
        // Asked again inside: another thread may have answered while this one queued.
        self.client
            .exclusive(move || throughputs.measure(key, probe))
            .unwrap_or(Err(ThroughputError::Launch))
    }
}
