#[cfg(not(any(feature = "cpu", feature = "amdgpu", feature = "nvptx")))]
compile_error!("cubecl-llvm requires at least one target feature: `cpu`, `amdgpu`, or `nvptx`");

#[cfg(any(feature = "cpu", feature = "amdgpu", feature = "nvptx"))]
#[macro_use]
extern crate derive_new;

#[cfg(any(feature = "cpu", feature = "amdgpu", feature = "nvptx"))]
extern crate alloc;

#[cfg(feature = "amdgpu")]
pub mod amdgpu;
#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(feature = "nvptx")]
pub mod nvptx;
#[cfg(any(feature = "cpu", feature = "amdgpu", feature = "nvptx"))]
pub(crate) mod prelude;
#[cfg(any(feature = "cpu", feature = "amdgpu", feature = "nvptx"))]
pub mod shared;
#[cfg(any(feature = "cpu", feature = "amdgpu", feature = "nvptx"))]
pub mod target;

#[cfg(feature = "cpu")]
pub use cpu::host_cpu_target;
#[cfg(feature = "cpu")]
pub use cpu::jit::data::{CubeState, PlironData, SharedData};
#[cfg(feature = "cpu")]
pub use cpu::jit::engine::{KernelRequirements, PlironEngine};
#[cfg(feature = "cpu")]
pub use cpu::shared_memory::{SharedMemories, SharedMemoryBlock};
#[cfg(feature = "amdgpu")]
pub use shared::AmdGpuModule;
#[cfg(feature = "nvptx")]
pub use shared::NvptxModule;
#[cfg(any(feature = "cpu", feature = "amdgpu", feature = "nvptx"))]
pub use shared::{PlironArtifact, PlironCompiler, PlironOptions};
#[cfg(any(feature = "cpu", feature = "amdgpu", feature = "nvptx"))]
pub use target::LlvmTarget;

/// The parts of `build.rs` that the build script cannot test itself.
#[cfg(all(test, any(feature = "cpu", feature = "amdgpu", feature = "nvptx")))]
mod build_script {
    include!("../build/frame_pointers.rs");

    #[test]
    fn the_last_force_frame_pointers_flag_wins() {
        let cases = [
            ("", false),
            ("-Ctarget-cpu=native", false),
            ("-Cforce-frame-pointers", true),
            ("-Cforce-frame-pointers=yes", true),
            ("-C\x1fforce-frame-pointers=always", true),
            ("-Cforce-frame-pointers=non-leaf", false),
            (
                "-Cforce-frame-pointers=yes\x1f-C\x1fforce-frame-pointers=no",
                false,
            ),
            (
                "-Cforce-frame-pointers=off\x1f-Copt-level=3\x1f-Cforce-frame-pointers=on",
                true,
            ),
        ];
        for (flags, forced) in cases {
            assert_eq!(forces_frame_pointers(flags), forced, "{flags:?}");
        }
    }
}
