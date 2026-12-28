use crate::{cuda::arch::CudaArchitecture, shared::SupportedMmaCombinations};
use cubecl_core::ir::nvidia::SmArch;

pub(super) fn supported_cmma_combinations_wmma(
    arch: &CudaArchitecture,
) -> SupportedMmaCombinations {
    SmArch::new(arch.version, arch.tensor_cores).supported_cmma_combinations()
}

#[cfg(test)]
mod tests {
    use crate::cuda::{arch::CudaArchitecture, mma::CudaCmmaCompiler};
    use cubecl_core::ir::{ElemType, FloatKind};

    fn offers_bf16(compiler: CudaCmmaCompiler, version: u32) -> bool {
        let arch = CudaArchitecture {
            version,
            tensor_cores: true,
        };
        compiler
            .supported_cmma_combinations(&arch)
            .iter()
            .any(|config| config.a_type == ElemType::Float(FloatKind::BF16))
    }

    /// `bf16` WMMA needs `sm_80`: offered on Volta or Turing, a kernel that trusts the feature
    /// fails to compile instead of falling back.
    #[test]
    fn bf16_wmma_starts_at_ampere() {
        for compiler in [CudaCmmaCompiler::Cpp, CudaCmmaCompiler::Ptx] {
            assert!(!offers_bf16(compiler, 70), "{compiler:?}");
            assert!(!offers_bf16(compiler, 75), "{compiler:?}");
            assert!(offers_bf16(compiler, 80), "{compiler:?}");
        }
    }
}
