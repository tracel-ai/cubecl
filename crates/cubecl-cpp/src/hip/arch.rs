use crate::shared::Architecture;

pub use cubecl_core::ir::amd::{AMDArchitecture, AmdWmma};

impl Architecture for AMDArchitecture {
    fn warp_size(&self) -> u32 {
        // Zero for an architecture the table does not know, which the HIP runtime checks the
        // driver's own answer against before anything is compiled for it.
        self.plane_dim().unwrap_or(0)
    }

    fn is_wmma_capable(&self) -> bool {
        self.wmma_generation().is_some()
    }

    fn is_mfma_capable(&self) -> bool {
        matches!(
            self,
            AMDArchitecture::GFX908 | AMDArchitecture::GFX90A | AMDArchitecture::GFX94
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip::mma::HipCmmaCompiler;

    #[test]
    fn gfx103_rdna2_has_no_wmma() {
        assert!(!AMDArchitecture::GFX103.is_wmma_capable());
        assert!(
            HipCmmaCompiler::RocWmma
                .supported_cmma_combinations(&AMDArchitecture::GFX103)
                .is_empty()
        );
        assert!(AMDArchitecture::GFX11.is_wmma_capable());
        assert!(AMDArchitecture::GFX12.is_wmma_capable());
        assert!(
            !HipCmmaCompiler::RocWmma
                .supported_cmma_combinations(&AMDArchitecture::GFX11)
                .is_empty()
        );
    }
}
