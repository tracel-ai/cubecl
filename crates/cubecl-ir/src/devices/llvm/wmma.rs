use super::instruction::{
    BF16, E4M3, E5M2, F16, F32, I8, I32, INSTRUCTION_M, INSTRUCTION_N, TILE_DEPTHS, U8,
};
use crate::{ElemType, amd::AmdWmma, features::MmaConfig};
use alloc::vec::Vec;

/// The depth of every WMMA form this lowering emits, on RDNA3 and RDNA4 alike.
pub const INSTRUCTION_K: usize = 16;

/// The WMMA instruction a tile's element types select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WmmaForm {
    /// `f16` or `bf16` operands, accumulating in their own type or `f32`.
    Half { ab: ElemType, cd: ElemType },
    /// `e4m3` or `e5m2` operands, each side its own format, accumulating in `f32`. RDNA4 only.
    Fp8 { a: ElemType, b: ElemType },
    /// 8-bit integer operands, each side signed or not, accumulating in `i32`.
    Int8 { a_signed: bool, b_signed: bool },
}

impl WmmaForm {
    /// The form multiplying `a` by `b` into `cd` on `generation`, where it has one.
    pub fn of(generation: AmdWmma, a: ElemType, b: ElemType, cd: ElemType) -> Option<Self> {
        match (a, b, cd) {
            (F16 | BF16, _, _) if b == a && (cd == a || cd == F32) => {
                Some(WmmaForm::Half { ab: a, cd })
            }
            (E4M3 | E5M2, E4M3 | E5M2, F32) if generation == AmdWmma::Rdna4 => {
                Some(WmmaForm::Fp8 { a, b })
            }
            (I8 | U8, I8 | U8, I32) => Some(WmmaForm::Int8 {
                a_signed: a == I8,
                b_signed: b == I8,
            }),
            _ => None,
        }
    }

    /// Every tile `generation` lowers: each form at a 16x16 output, one or two instructions deep.
    pub fn configs(generation: AmdWmma) -> Vec<MmaConfig> {
        let halves =
            [(F16, F16), (F16, F32), (BF16, BF16), (BF16, F32)].map(|(ab, cd)| (ab, ab, cd));
        let fp8 = [E4M3, E5M2].map(|a| [E4M3, E5M2].map(|b| (a, b, F32)));
        let int8 = [I8, U8].map(|a| [I8, U8].map(|b| (a, b, I32)));
        let elems = halves
            .into_iter()
            .chain(fp8.into_iter().flatten())
            .chain(int8.into_iter().flatten());

        elems
            .filter(|&(a, b, cd)| Self::of(generation, a, b, cd).is_some())
            .flat_map(|(a, b, cd)| {
                TILE_DEPTHS.map(|depth| MmaConfig {
                    a_type: a,
                    b_type: b,
                    cd_type: cd,
                    m: INSTRUCTION_M as u32,
                    n: INSTRUCTION_N as u32,
                    k: (depth * INSTRUCTION_K) as u32,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_is_an_rdna4_form() {
        assert_eq!(
            WmmaForm::of(AmdWmma::Rdna4, E5M2, E4M3, F32),
            Some(WmmaForm::Fp8 { a: E5M2, b: E4M3 })
        );
        assert_eq!(WmmaForm::of(AmdWmma::Rdna3, E4M3, E4M3, F32), None);
        assert_eq!(WmmaForm::of(AmdWmma::Rdna4, E4M3, E4M3, F16), None);
    }

    #[test]
    fn each_integer_operand_keeps_its_own_sign() {
        for generation in [AmdWmma::Rdna3, AmdWmma::Rdna4] {
            assert_eq!(
                WmmaForm::of(generation, U8, I8, I32),
                Some(WmmaForm::Int8 {
                    a_signed: false,
                    b_signed: true
                })
            );
        }
        assert_eq!(WmmaForm::of(AmdWmma::Rdna4, I8, I8, F32), None);
    }

    #[test]
    fn a_half_form_takes_matching_operands() {
        assert!(WmmaForm::of(AmdWmma::Rdna4, F16, F16, F16).is_some());
        assert!(WmmaForm::of(AmdWmma::Rdna4, BF16, BF16, F32).is_some());
        assert_eq!(WmmaForm::of(AmdWmma::Rdna4, F16, BF16, F32), None);
        assert_eq!(WmmaForm::of(AmdWmma::Rdna4, BF16, BF16, F16), None);
    }

    #[test]
    fn rdna4_offers_fp8_and_both_generations_offer_int8() {
        let rdna3 = WmmaForm::configs(AmdWmma::Rdna3);
        let rdna4 = WmmaForm::configs(AmdWmma::Rdna4);
        // Four half forms and four integer sign pairs, plus four fp8 pairs on RDNA4, each at
        // two depths.
        assert_eq!(rdna3.len(), 8 * 2);
        assert_eq!(rdna4.len(), 12 * 2);
        assert!(rdna3.iter().all(|config| config.a_type != E4M3));
        assert!(rdna4.iter().all(|config| config.m == 16 && config.n == 16));
    }
}
