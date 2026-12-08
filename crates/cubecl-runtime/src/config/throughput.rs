/// Whether throughput measurements are cached, and whether they are taken at all.
#[derive(Default, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ThroughputConfig {
    /// Whether measured values are kept off disk, neither read from nor stored to it. How long a
    /// value is kept in memory is [`ThroughputCache`](crate::throughput::ThroughputCache)'s to say.
    #[serde(default)]
    pub disable_cache: bool,
    /// Whether no probe runs, so a throughput is known only where the cache holds it. A test
    /// turns them off: its result depends on no timing, and a probe takes seconds.
    #[serde(default)]
    pub disable_probes: bool,
}
