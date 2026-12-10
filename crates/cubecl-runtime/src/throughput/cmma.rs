use cubecl_ir::{
    ElemType, FloatKind,
    features::{Features, MmaConfig, ScaledMmaConfig},
};

/// The matrix instruction a [`ComputeCmma`](super::ThroughputMode::ComputeCmma) probe times.
#[derive(Eq, PartialEq, Clone, Hash, Debug, Copy)]
#[cfg_attr(serializable, derive(serde::Serialize, serde::Deserialize))]
pub struct ComputeCmmaConfig {
    /// The data type used to store the running sum.
    pub accumulator_type: AccumulatorType,
    /// The tile one instruction computes.
    pub cmma_dims: CmmaDims,
}

/// The element type of the accumulator.
pub type AccumulatorType = ElemType;

impl ComputeCmmaConfig {
    /// The canonical operand type a matrix peak groups `dtype` under: `E2M1` (unpacked) and
    /// `E2M1x2` (packed pair) name the same 4-bit operand format.
    pub const fn canonical_input(dtype: ElemType) -> ElemType {
        match dtype {
            ElemType::Float(FloatKind::E2M1) => ElemType::Float(FloatKind::E2M1x2),
            other => other,
        }
    }
}

/// The M, N, and K dimensions of a matrix multiplication.
#[derive(Eq, PartialEq, Clone, Hash, Debug, Copy)]
#[cfg_attr(serializable, derive(serde::Serialize, serde::Deserialize))]
pub struct CmmaDims {
    /// Rows in the output matrix.
    pub m: usize,
    /// Columns in the output matrix.
    pub n: usize,
    /// The shared inner dimension of the input matrices.
    pub k: usize,
}

impl CmmaDims {
    /// The multiply-adds one tile of these dims does: `m * n * k`.
    pub fn num_elems(&self) -> usize {
        self.m * self.n * self.k
    }

    /// The largest tile a cooperative, manual plane, or block-scaled matrix instruction of
    /// `features` computes on `lhs` and `rhs` into `acc`, among those that fit within `bound`.
    /// Packed and unpacked forms of the same 4-bit operand (`E2M1` and `E2M1x2`) match each
    /// other. `None` where none does.
    pub fn largest_supported(
        features: &Features,
        lhs: ElemType,
        rhs: ElemType,
        acc: ElemType,
        bound: CmmaDims,
    ) -> Option<Self> {
        let lhs = ComputeCmmaConfig::canonical_input(lhs);
        let rhs = ComputeCmmaConfig::canonical_input(rhs);
        let unscaled = features
            .matmul
            .cmma
            .iter()
            .chain(features.matmul.mma.iter())
            .map(|it| (it.a_type, it.b_type, it.cd_type, CmmaDims::from(it)));
        let scaled = features
            .matmul
            .scaled_mma
            .iter()
            .map(|it| (it.a_type, it.b_type, it.cd_type, CmmaDims::from(it)));
        unscaled
            .chain(scaled)
            .filter(|&(a_type, b_type, cd_type, dims)| {
                ComputeCmmaConfig::canonical_input(a_type) == lhs
                    && ComputeCmmaConfig::canonical_input(b_type) == rhs
                    && cd_type == acc
                    && dims.fits_within(&bound)
            })
            .map(|(_, _, _, dims)| dims)
            .max_by_key(CmmaDims::num_elems)
    }
}

impl From<&MmaConfig> for CmmaDims {
    fn from(config: &MmaConfig) -> Self {
        Self {
            m: config.m as usize,
            n: config.n as usize,
            k: config.k as usize,
        }
    }
}

impl From<&ScaledMmaConfig> for CmmaDims {
    fn from(config: &ScaledMmaConfig) -> Self {
        Self {
            m: config.m as usize,
            n: config.n as usize,
            k: config.k as usize,
        }
    }
}

impl CmmaDims {
    fn fits_within(&self, bound: &CmmaDims) -> bool {
        self.m <= bound.m && self.n <= bound.n && self.k <= bound.k
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_ir::{FloatKind, features::MmaConfig};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const BOUND: CmmaDims = CmmaDims {
        m: 64,
        n: 64,
        k: 64,
    };

    fn with_tiles(tiles: &[(u32, u32, u32)]) -> Features {
        let mut features = Features::default();
        for &(m, n, k) in tiles {
            features.matmul.cmma.insert(MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m,
                n,
                k,
            });
        }
        features
    }

    #[test]
    fn the_largest_tile_is_chosen() {
        let features = with_tiles(&[(16, 16, 16), (32, 8, 16)]);

        assert_eq!(
            CmmaDims::largest_supported(&features, F16, F16, F32, BOUND),
            Some(CmmaDims { m: 32, n: 8, k: 16 })
        );
    }

    #[test]
    fn a_tile_past_the_bound_is_skipped() {
        let features = with_tiles(&[(128, 16, 16)]);

        assert_eq!(
            CmmaDims::largest_supported(&features, F16, F16, F32, BOUND),
            None
        );
    }

    #[test]
    fn a_tile_of_other_types_is_skipped() {
        let features = with_tiles(&[(16, 16, 16)]);

        assert_eq!(
            CmmaDims::largest_supported(&features, F32, F32, F32, BOUND),
            None
        );
    }

    #[test]
    fn the_volume_is_the_product_of_the_dims() {
        assert_eq!(CmmaDims { m: 2, n: 3, k: 4 }.num_elems(), 24);
    }

    #[test]
    fn e2m1_and_e2m1x2_share_a_canonical_input() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let e2m1x2 = ElemType::Float(FloatKind::E2M1x2);
        assert_eq!(ComputeCmmaConfig::canonical_input(e2m1), e2m1x2);
        assert_eq!(ComputeCmmaConfig::canonical_input(e2m1x2), e2m1x2);
        assert_eq!(ComputeCmmaConfig::canonical_input(F16), F16);
    }

    #[test]
    fn a_scaled_mma_tile_is_chosen_for_both_e2m1_and_e2m1x2() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let e2m1x2 = ElemType::Float(FloatKind::E2M1x2);
        let mut features = Features::default();
        features.matmul.scaled_mma.insert(ScaledMmaConfig {
            a_type: e2m1x2,
            b_type: e2m1x2,
            cd_type: F32,
            scales_type: ElemType::Float(FloatKind::E4M3),
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 4,
        });

        let expected = Some(CmmaDims { m: 16, n: 8, k: 64 });
        assert_eq!(
            CmmaDims::largest_supported(&features, e2m1, e2m1, F32, BOUND),
            expected
        );
        assert_eq!(
            CmmaDims::largest_supported(&features, e2m1x2, e2m1x2, F32, BOUND),
            expected
        );
    }

    fn e2m1_mma_and_scaled_features() -> Features {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let e2m1x2 = ElemType::Float(FloatKind::E2M1x2);
        let mut features = Features::default();
        features.matmul.mma.insert(MmaConfig {
            a_type: e2m1,
            b_type: e2m1,
            cd_type: F32,
            m: 16,
            n: 8,
            k: 32,
        });
        features.matmul.scaled_mma.insert(ScaledMmaConfig {
            a_type: e2m1x2,
            b_type: e2m1x2,
            cd_type: F32,
            scales_type: ElemType::Float(FloatKind::UE8M0),
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 2,
        });
        features
    }

    #[test]
    fn largest_supported_prefers_wider_scaled_mma_over_narrower_mma() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let features = e2m1_mma_and_scaled_features();

        assert_eq!(
            CmmaDims::largest_supported(&features, e2m1, e2m1, F32, BOUND),
            Some(CmmaDims { m: 16, n: 8, k: 64 })
        );
    }

    #[test]
    fn largest_supported_falls_back_to_mma_when_scaled_mma_exceeds_bound() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let features = e2m1_mma_and_scaled_features();
        let narrow_bound = CmmaDims {
            m: 64,
            n: 64,
            k: 32,
        };

        assert_eq!(
            CmmaDims::largest_supported(&features, e2m1, e2m1, F32, narrow_bound),
            Some(CmmaDims { m: 16, n: 8, k: 32 })
        );
    }
}
