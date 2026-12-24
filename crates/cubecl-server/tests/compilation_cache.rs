//! A separate binary because the configuration and logger are process-wide.
#![cfg(std_io)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use cubecl_server::compiler::{
    ArtifactCompiler, ArtifactId, ArtifactRoot, CompilationError, CompilationRecording,
    DeviceLoader, DirectPreparation, KernelLoader, PersistenceSpec, TargetDescriptor,
};
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl_server::kernel::CubeKernel;
use cubecl_server::logging::ServerLogger;
use cubecl_server::server::LaunchError;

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

struct DummyCompiler;

impl ArtifactCompiler for DummyCompiler {
    type Variant = ();
    type Lowered = ();
    type Artifact = ();
    type Stored = u32;

    fn compile_ir(
        &self,
        _kernel: &dyn CubeKernel,
        _id: &ArtifactId<()>,
        _recording: &mut CompilationRecording,
        _logger: &ServerLogger,
    ) -> Result<(), LaunchError> {
        Ok(())
    }

    fn compile_artifact(&self, _id: &ArtifactId<()>, _lowered: ()) -> Result<(), LaunchError> {
        Ok(())
    }
}

struct DummyLoader;

impl DeviceLoader for DummyLoader {
    type Compiler = DummyCompiler;
    type Preparer = DirectPreparation<(), ()>;
    type Loaded = ();

    fn load(
        &mut self,
        _id: &ArtifactId<()>,
        _prepared: (),
        _artifact: &(),
    ) -> Result<(), CompilationError> {
        Ok(())
    }
}

// Run with --no-default-features --features std to exercise the warning.
#[test]
fn a_cache_request_the_server_cannot_honor_warns_once() {
    static WARNINGS: CacheWarnings = CacheWarnings(AtomicUsize::new(0));
    log::set_logger(&WARNINGS).unwrap();
    log::set_max_level(log::LevelFilter::Warn);

    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), "[compilation]\ncache = true").unwrap();
    let config = CubeClRuntimeConfig::from_file_path(file.path()).unwrap();
    CubeClRuntimeConfig::set(config);

    for device in ["first", "second"] {
        let persistence = PersistenceSpec::ByKernel {
            root: ArtifactRoot::Metal,
            fingerprint: String::from(device),
        };
        assert_eq!(persistence.is_active(), cfg!(compilation_cache));
        let _loader = KernelLoader::open(
            Arc::new(DummyCompiler),
            Arc::new(DirectPreparation::new()),
            DummyLoader,
            TargetDescriptor {
                scope: None,
                persistence,
            },
            Arc::new(ServerLogger::default()),
        );
    }
    let expected = usize::from(!cfg!(compilation_cache));
    assert_eq!(WARNINGS.0.load(Ordering::Relaxed), expected);
}
