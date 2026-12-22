use std::fmt::Display;

use crate::shared::Architecture;
use cubecl_core::ir::nvidia::SmArch;

#[derive(Debug)]
pub struct CudaArchitecture {
    pub version: u32,
    /// Compute capability cannot say this: TU116 and TU117 report 7.5 like every other
    /// Turing, and `mma.sync` still runs on them, on the FP16 pipeline at a fiftieth the rate.
    pub tensor_cores: bool,
}

impl CudaArchitecture {
    /// Decided by the marketing name because CUDA exposes no attribute for it. No GTX-branded
    /// Turing has tensor cores and every Turing that does shipped under another brand, so the
    /// two coincide exactly at 7.5. The professional TU117 parts (T400 to T1000) are not caught.
    pub fn has_tensor_cores(version: u32, name: &str) -> bool {
        SmArch::has_tensor_cores(version, name)
    }
}

/// The CUDA toolkit kernels are compiled with, spelled as `CUDA_VERSION` spells it:
/// `1000 * major + 10 * minor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CudaToolkitVersion(pub u32);

impl CudaToolkitVersion {
    pub const FIRST_WITH_PTX_ISA_9_1: CudaToolkitVersion =
        CudaToolkitVersion(cubecl_core::ir::nvidia::CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1.0);
}

impl Display for CudaArchitecture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.version)
    }
}

impl Architecture for CudaArchitecture {
    fn warp_size(&self) -> u32 {
        32
    }

    fn is_wmma_capable(&self) -> bool {
        self.tensor_cores
    }

    fn is_mfma_capable(&self) -> bool {
        false
    }

    fn get_version(&self) -> u32 {
        self.version
    }
}
