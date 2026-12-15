//! A separate binary because the configuration and logger are process-wide.
#![cfg(std_io)]

use cubecl_server::compiler::{ArtifactRoot, compilation_store};
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CacheWarnings(AtomicUsize);

impl log::Log for CacheWarnings {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() == log::Level::Warn
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata())
            && record.args().to_string().contains("compilation.cache")
        {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn flush(&self) {}
}

// Run with --no-default-features --features std,cubecl-runtime/persistence
// to exercise a runtime that accepts the setting and a server without a store.
#[test]
fn a_cache_request_the_server_cannot_honor_warns_once() {
    static WARNINGS: CacheWarnings = CacheWarnings(AtomicUsize::new(0));
    log::set_logger(&WARNINGS).unwrap();
    log::set_max_level(log::LevelFilter::Warn);

    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), "[compilation]\ncache = true").unwrap();
    let config = CubeClRuntimeConfig::from_file_path(file.path()).unwrap();
    let requested = config.compilation.cache_requested();
    CubeClRuntimeConfig::set(config);

    for device in ["first", "second"] {
        let store = compilation_store::<u32, u32>(ArtifactRoot::Metal, device);
        assert_eq!(store.is_some(), cfg!(compilation_cache));
    }
    let expected = usize::from(requested && !cfg!(compilation_cache));
    assert_eq!(WARNINGS.0.load(Ordering::Relaxed), expected);
}
