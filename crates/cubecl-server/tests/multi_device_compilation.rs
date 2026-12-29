//! End-to-end Large Test launching multi-kernel batches across two servers sharing
//! [`CompilationService::global()`] and verifying expected loaded outputs.
#![cfg(multi_threading)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use cubecl_ir::{ElemType, UIntKind};
use cubecl_server::compiler::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationRecording, CompilationScope,
    CompilationService, DeviceLoader, DirectPreparation, KernelLoader, PersistenceSpec,
    SharedKernel, TargetDescriptor,
};
use cubecl_server::id::KernelId;
use cubecl_server::kernel::{CubeKernel, KernelDefinition, KernelMetadata};
use cubecl_server::logging::ServerLogger;
use cubecl_server::server::LaunchError;

#[derive(Debug)]
struct KernelSpec(u32);

impl KernelMetadata for KernelSpec {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().with_info(self.0)
    }

    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for KernelSpec {
    fn define(&self) -> KernelDefinition {
        unreachable!("the test compiler inspects the kernel id directly")
    }
}

struct SharedMultiDeviceCompiler {
    compiles: Arc<AtomicUsize>,
}

impl ArtifactCompiler for SharedMultiDeviceCompiler {
    type Variant = ();
    type Lowered = u32;
    type Artifact = u32;
    type Stored = ();

    fn compile_ir(
        &self,
        _kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
        _recording: &mut CompilationRecording,
        _logger: &ServerLogger,
    ) -> Result<u32, LaunchError> {
        self.compiles.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(10));
        let tag = (0..16)
            .find(|tag| KernelSpec(*tag).id() == id.kernel)
            .expect("tag should match a KernelSpec");
        Ok(tag * 10)
    }

    fn compile_artifact(&self, _id: &ArtifactId<()>, lowered: u32) -> Result<u32, LaunchError> {
        Ok(lowered + 1)
    }
}

struct MultiDeviceLoader {
    device_offset: u32,
}

impl DeviceLoader for MultiDeviceLoader {
    type Compiler = SharedMultiDeviceCompiler;
    type Preparer = DirectPreparation<(), u32>;
    type Loaded = u32;

    fn load(
        &mut self,
        _id: &ArtifactId<()>,
        _prepared: (),
        artifact: &u32,
    ) -> Result<u32, CompilationError> {
        Ok(*artifact + self.device_offset)
    }
}

#[test]
fn multi_device_compilation_happy_path() {
    let compiles = Arc::new(AtomicUsize::new(0));
    let scope = CompilationScope::new("large-test/multi-device-happy-path");
    let target = TargetDescriptor {
        scope: Some(scope),
        persistence: PersistenceSpec::Disabled,
    };
    let barrier = Arc::new(std::sync::Barrier::new(2));

    let make_loader = |device_offset: u32| {
        KernelLoader::open_with_service(
            Arc::new(SharedMultiDeviceCompiler {
                compiles: Arc::clone(&compiles),
            }),
            Arc::new(DirectPreparation::new()),
            MultiDeviceLoader { device_offset },
            target.clone(),
            Arc::new(ServerLogger::default()),
            CompilationService::global(),
        )
    };

    let mut device_zero = make_loader(0);
    let mut device_one = make_loader(1000);

    for tag in 0..4u32 {
        let shared = SharedKernel::from(Box::new(KernelSpec(tag)) as Box<dyn CubeKernel>);
        let id = ArtifactId {
            kernel: shared.id(),
            variant: (),
        };
        device_zero.enqueue_shared(shared.clone(), id.clone());
        device_one.enqueue_shared(shared, id);
    }

    let (outputs_zero, outputs_one) = std::thread::scope(|scope| {
        let b0 = Arc::clone(&barrier);
        let h0 = scope.spawn(move || {
            b0.wait();
            device_zero.compile_queued();
            (0..4u32)
                .map(|tag| {
                    let kernel = KernelSpec(tag);
                    let id = ArtifactId {
                        kernel: kernel.id(),
                        variant: (),
                    };
                    device_zero
                        .load(&kernel, &id)
                        .expect("device zero kernel should load")
                })
                .collect::<Vec<_>>()
        });
        barrier.wait();
        device_one.compile_queued();
        let outputs_one = (0..4u32)
            .map(|tag| {
                let kernel = KernelSpec(tag);
                let id = ArtifactId {
                    kernel: kernel.id(),
                    variant: (),
                };
                device_one
                    .load(&kernel, &id)
                    .expect("device one kernel should load")
            })
            .collect::<Vec<_>>();
        let outputs_zero = h0.join().expect("device zero thread should not panic");
        (outputs_zero, outputs_one)
    });

    assert_eq!(outputs_zero, vec![1, 11, 21, 31]);
    assert_eq!(outputs_one, vec![1001, 1011, 1021, 1031]);
    assert_eq!(
        compiles.load(Ordering::SeqCst),
        4,
        "shared global service should compile each kernel once across both devices"
    );
}
