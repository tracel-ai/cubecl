use cubecl_core::ir::nvidia::{CudaToolkitVersion as IrCudaToolkitVersion, SmArch};

use crate::{
    cuda::arch::{CudaArchitecture, CudaToolkitVersion},
    shared::{SupportedMmaCombinations, SupportedScaledMmaCombinations},
};

pub fn supported_mma_combinations(arch: &CudaArchitecture) -> SupportedMmaCombinations {
    SmArch::new(arch.version, arch.tensor_cores).supported_mma_combinations()
}

pub fn supported_scaled_mma_combinations(
    arch: &CudaArchitecture,
    toolkit: CudaToolkitVersion,
) -> SupportedScaledMmaCombinations {
    SmArch::new(arch.version, arch.tensor_cores)
        .supported_scaled_mma_combinations(IrCudaToolkitVersion(toolkit.0))
}
