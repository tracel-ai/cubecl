//! Stored values and their scales turned into values in registers ([`Decoder`]), and what of
//! their scales a decode leaves to the sum it feeds ([`ScaleSplit`]).

use cubecl::ir::features::{EmulatedInstruction, TypeUsage};
use cubecl::ir::{ElemType, FloatKind, Scope};
use cubecl::post_processing::fp4::{E2M1_F16_LIFT, e2m1_words_to_f16_consecutive};
use cubecl::prelude::*;
use cubecl::quant::scheme::ScaleDtype;
use half::f16;

use crate::tile::kind::plane::mma::lane_runs::E2M1_PER_WORD;
use crate::{Field, Packing, values_at};

/// Where decoded values land, which decides how a [`Decoder`] reads and scales them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DecodeSite {
    /// A stage a decoding copy fills: a float code read placed, its lift carried by its scale,
    /// each value multiplied in `f32` and rounded once.
    Stage,
    /// Registers a reader holds at their own element: values read as the tile serves them,
    /// multiplied in `f32` and rounded once.
    Registers,
    /// An instruction's fragment: a float code read lifted to its value, or placed where the
    /// split is narrow, multiplied in the fragment's element where the split is narrow or every
    /// code times every scale is `exact` there, and in `f32` otherwise.
    Fragment { exact: bool },
    /// An accumulator: values read as the tile serves them, multiplied in the accumulator's
    /// element.
    Accumulator,
}

impl DecodeSite {
    /// `packing` as values landing here read it, under a split that is `narrow` or not.
    fn reads(self, packing: Packing, narrow: bool) -> Packing {
        match (self, packing) {
            (DecodeSite::Stage, _) => packing.placed(),
            (DecodeSite::Fragment { .. }, _) if narrow => packing.placed(),
            (
                DecodeSite::Fragment { .. },
                Packing::Packed {
                    field: Field::Placed { value, .. },
                },
            ) => Packing::Packed {
                field: Field::Placed {
                    value,
                    lifted: true,
                },
            },
            _ => packing,
        }
    }

    /// Whether values landing here are multiplied in their own element rather than in `f32`.
    fn multiplies_in_element(self) -> bool {
        matches!(
            self,
            DecodeSite::Accumulator | DecodeSite::Fragment { exact: true }
        )
    }
}

/// One level of a tile's scales, as a [`ScaleSplit`] reads it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ScaleLevel {
    /// Whether the level is one value over the whole operand, so a sum may take it.
    pub whole: bool,
    /// The block scale dtype it is stored as, `None` for any other.
    pub dtype: Option<ScaleDtype>,
}

/// The device facts a decode reads, off the device the kernel expands for.
///
/// # Assumptions
///
/// - The device keeps `f16` subnormals: a narrow decode lands placed `e2m1` codes as small as
///   `2^-15`. No device property reports whether `f16` subnormals are flushed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DecodeFacts {
    /// Whether `f16` arithmetic runs on the device without emulation.
    pub native_f16: bool,
    /// Whether the compiler emits `byte_permute` as the device's own instruction.
    pub native_byte_permute: bool,
}

impl DecodeFacts {
    /// The facts of the device the kernel expands for; none where it names no device.
    pub fn of_scope(scope: &Scope) -> Self {
        let f16 = ElemType::Float(FloatKind::F16);
        scope
            .state()
            .device_properties
            .as_ref()
            .map_or_else(Self::default, |device| DecodeFacts {
                native_f16: device
                    .features
                    .type_usage(f16)
                    .contains(TypeUsage::Arithmetic)
                    && !device.features.arithmetic_is_emulated(f16),
                native_byte_permute: !device
                    .features
                    .instruction_is_emulated(EmulatedInstruction::BytePermute),
            })
    }
}

/// What a sum takes of one operand's scales, or of several together: levels outside the
/// innermost, and a power of two of the codes' lift.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct SumPart {
    pub outer_level_count: usize,
    pub lift_log2: i32,
}

impl SumPart {
    /// Both parts, levels counted and powers of two multiplied together.
    pub fn and(self, other: SumPart) -> SumPart {
        SumPart {
            outer_level_count: self.outer_level_count + other.outer_level_count,
            lift_log2: self.lift_log2 + other.lift_log2,
        }
    }
}

/// How a decode splits its values' scales with the sum they are contracted into: what it
/// multiplies them by, and what it leaves.
///
/// # Guarantees
///
/// - What the decode multiplies in and what [`sum`](Self::sum) takes multiply to every level
///   and the whole lift.
/// - Under a narrow split, every decoded value is its exact product in `f16`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ScaleSplit {
    /// `Some(p)`: the innermost scale times `2^p` multiplied into placed codes in `f16`.
    pub narrow_lift_log2: Option<i32>,
    pub sum: SumPart,
}

impl ScaleSplit {
    /// The split of values stored as `packing` under `levels`, innermost first, landing in
    /// `into`, contracted into a sum of element `sum` that takes what the decode leaves, on a
    /// device of `facts`. `sum` is `None` where no sum takes any of their scales.
    ///
    /// The sum takes every level outside the innermost where each is whole and `into` holds
    /// every code times every innermost scale ([`Packing::holds_scaled_in`]). Narrow where it
    /// does, the values land in `f16` on a device whose `f16` arithmetic is native, and the sum
    /// is `f32` ([`Field::f16_scale_lift_log2`]); multiplied as the site does everywhere else.
    pub fn of(
        packing: Packing,
        levels: &[ScaleLevel],
        into: Option<ElemType>,
        sum: Option<ElemType>,
        facts: DecodeFacts,
    ) -> Self {
        let inner = levels.first().and_then(|level| level.dtype);
        let takes_outer = sum.is_some()
            && levels.iter().skip(1).all(|level| level.whole)
            && packing.holds_scaled_in(inner, into);
        let narrow_device = facts.native_f16
            && into == Some(ElemType::Float(FloatKind::F16))
            && sum == Some(ElemType::Float(FloatKind::F32));
        let narrow = inner
            .and_then(|dtype| packing.f16_scale_lift_log2(dtype))
            .filter(|_| takes_outer && narrow_device);
        let lift_log2 = packing.placed().lift().log2() as i32;
        ScaleSplit {
            narrow_lift_log2: narrow,
            sum: SumPart {
                outer_level_count: levels.len().saturating_sub(1) * usize::from(takes_outer),
                lift_log2: narrow.map_or(0, |p| lift_log2 - p),
            },
        }
    }

    /// Whether the decode multiplies in `f16` with every product exact.
    pub fn is_narrow(self) -> bool {
        self.narrow_lift_log2.is_some()
    }

    /// Whether values landing at `site` are multiplied in their own element rather than in
    /// `f32`: where the site does, or the split is narrow.
    pub fn multiplies_in_element(self, site: DecodeSite) -> bool {
        site.multiplies_in_element() || self.is_narrow()
    }

    /// What a value read as `packing` is multiplied by besides its scale: the lift it is short
    /// of, but for the part of it the sum takes.
    pub fn decode_lift(self, packing: Packing) -> f32 {
        (packing.lift() * 2f64.powi(-self.sum.lift_log2)) as f32
    }
}

/// Turns stored values, words of fields or plain values, into values in registers, and
/// multiplies them by their scales, as the place they land and their [`ScaleSplit`] decide.
#[derive(CubeType, Clone, Copy)]
pub struct Decoder {
    /// The stored values as read where they land.
    #[cube(comptime)]
    packing: Packing,
    #[cube(comptime)]
    site: DecodeSite,
    #[cube(comptime)]
    split: ScaleSplit,
    /// Whether placed `e2m1` words are placed consecutively, by byte permutes.
    #[cube(comptime)]
    consecutive: bool,
}

#[cube]
impl Decoder {
    /// A decoder of values stored as `packing`, landing at `site`, keeping every scale, on the
    /// device the kernel expands for.
    pub fn new(#[comptime] packing: Packing, #[comptime] site: DecodeSite) -> Decoder {
        intrinsic!(|scope| Decoder::of(scope, packing, site, ScaleSplit::default()))
    }

    /// The `NF` values of the stored `line` from `offset` on, as `F`.
    pub fn decode<F: Numeric, I: Numeric, WP: Size, NF: Size>(
        &self,
        line: Vector<I, WP>,
        #[comptime] offset: usize,
    ) -> Vector<F, NF> {
        let values = NF::value();
        let run = comptime!(
            self.packing
                .e2m1_words_lifted(offset, values)
                .filter(|_| self.consecutive)
        );
        if run.is_some() {
            consecutive_at::<F, I, WP, NF>(line, offset, comptime!(run == Some(true)))
        } else {
            values_at::<F, I, WP, NF>(line, offset, comptime!(self.packing))
        }
    }

    /// The field in the low bits of `word`, as `F`.
    pub fn decode_field<F: Numeric>(&self, word: u32) -> F {
        self.decode::<F, u32, Const<1>, Const<1>>(Vector::new(word), 0usize)
            .extract(0usize)
    }

    /// `values` under `scale`, as `O`: multiplied in `O`, or in `f32` and rounded to `O` once,
    /// as where they land and the split decide.
    pub fn scaled<E: Numeric, O: Numeric, V: Size>(
        &self,
        values: Vector<E, V>,
        scale: f32,
    ) -> Vector<O, V> {
        if comptime!(self.split.multiplies_in_element(self.site)) {
            Vector::<O, V>::cast_from(values) * Vector::<O, V>::new(self.scale::<O>(scale))
        } else {
            Vector::<O, V>::cast_from(
                Vector::<f32, V>::cast_from(values)
                    * Vector::<f32, V>::new(self.scale::<f32>(scale)),
            )
        }
    }

    /// What a value is multiplied by under `scale`, as `E`: `scale` times the lift a value read
    /// placed is short of, but for the part of it the sum takes.
    pub fn scale<E: Numeric>(&self, scale: f32) -> E {
        let lift = comptime!(self.split.decode_lift(self.packing));
        if lift == 1.0 {
            E::cast_from(scale)
        } else {
            E::cast_from(scale * lift)
        }
    }
}

impl Decoder {
    /// The decoder of values stored as `packing` at `site` under `split`, which the sum they feed
    /// decided, on the device the kernel expands for.
    pub fn of(
        scope: &Scope,
        packing: Packing,
        site: DecodeSite,
        split: ScaleSplit,
    ) -> DecoderExpand {
        DecoderExpand {
            packing: site.reads(packing, split.is_narrow()),
            site,
            split,
            consecutive: DecodeFacts::of_scope(scope).native_byte_permute,
        }
    }
}

/// The `NF` `e2m1` codes of `line`'s words from `offset` on, whole words, placed consecutively by
/// byte permutes, and lifted to their values where `lifted`.
#[cube(harness)]
fn consecutive_at<F: Numeric, I: Numeric, WP: Size, NF: Size>(
    line: Vector<I, WP>,
    #[comptime] offset: usize,
    #[comptime] lifted: bool,
) -> Vector<F, NF> {
    let lanes = NF::value();
    let words_read = comptime!(lanes / E2M1_PER_WORD);
    let size!(NQ) = words_read;
    let mut words = Vector::<u32, NQ>::empty();
    #[unroll]
    for w in 0..words_read {
        words.insert(
            w,
            u32::cast_from(line.extract(comptime!(offset / E2M1_PER_WORD + w))),
        );
    }
    let placed = e2m1_words_to_f16_consecutive::<NQ, NF>(words);
    if lifted {
        Vector::<F, NF>::cast_from(placed * Vector::new(f16::new(E2M1_F16_LIFT)))
    } else {
        Vector::<F, NF>::cast_from(placed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::quant::scheme::QuantValue;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn e2m1_placed(lifted: bool) -> Packing {
        Packing::Packed {
            field: Field::Placed {
                value: QuantValue::E2M1,
                lifted,
            },
        }
    }

    fn native() -> DecodeFacts {
        DecodeFacts {
            native_f16: true,
            native_byte_permute: true,
        }
    }

    fn block(dtype: ScaleDtype) -> ScaleLevel {
        ScaleLevel {
            whole: false,
            dtype: Some(dtype),
        }
    }

    fn global() -> ScaleLevel {
        ScaleLevel {
            whole: true,
            dtype: None,
        }
    }

    /// NVFP4, a per-tensor scale above its `ue4m3` block scales, landing in `into` and summed in
    /// `sum`.
    fn nvfp4_split(into: ElemType, sum: Option<ElemType>, facts: DecodeFacts) -> ScaleSplit {
        let levels = [block(ScaleDtype::UE4M3), global()];
        ScaleSplit::of(e2m1_placed(true), &levels, Some(into), sum, facts)
    }

    /// Multiplied in `f32`, none of the lift left, the sum taking the per-tensor scale.
    fn wide_leaving_global() -> ScaleSplit {
        ScaleSplit {
            narrow_lift_log2: None,
            sum: SumPart {
                outer_level_count: 1,
                lift_log2: 0,
            },
        }
    }

    #[test]
    fn a_stage_reads_a_code_placed() {
        assert_eq!(
            DecodeSite::Stage.reads(e2m1_placed(true), false),
            e2m1_placed(false)
        );
    }

    #[test]
    fn a_fragment_reads_a_code_lifted_unless_narrow() {
        let fragment = DecodeSite::Fragment { exact: true };
        assert_eq!(fragment.reads(e2m1_placed(false), false), e2m1_placed(true));
        assert_eq!(fragment.reads(e2m1_placed(true), true), e2m1_placed(false));
    }

    #[test]
    fn registers_read_a_code_as_served() {
        assert_eq!(
            DecodeSite::Registers.reads(e2m1_placed(false), false),
            e2m1_placed(false)
        );
    }

    /// NVFP4 placed into `f16`, `f16` native, summed in `f32`: the block scale times `2^7`
    /// multiplied in `f16`, the sum taking `2^7` and the per-tensor scale.
    #[test]
    fn nvfp4_into_f16_is_narrow_7_leaving_2_to_the_7_and_the_global() {
        let want = ScaleSplit {
            narrow_lift_log2: Some(7),
            sum: SumPart {
                outer_level_count: 1,
                lift_log2: 7,
            },
        };
        assert_eq!(nvfp4_split(F16, Some(F32), native()), want);
    }

    /// Without native `f16` arithmetic the decode multiplies in `f32`, and the sum still takes
    /// the per-tensor scale.
    #[test]
    fn no_native_f16_stays_f32_leaving_the_global() {
        let emulated = DecodeFacts {
            native_f16: false,
            ..native()
        };
        assert_eq!(nvfp4_split(F16, Some(F32), emulated), wide_leaving_global());
    }

    /// Landing in `f32`, the decode multiplies in `f32`, and the sum takes the per-tensor scale.
    #[test]
    fn landing_in_f32_stays_f32_leaving_the_global() {
        assert_eq!(nvfp4_split(F32, Some(F32), native()), wide_leaving_global());
    }

    /// A sum in `f16` would round the narrow products' lift: the decode multiplies in `f32`.
    #[test]
    fn a_sum_in_f16_stays_f32_leaving_the_global() {
        assert_eq!(nvfp4_split(F16, Some(F16), native()), wide_leaving_global());
    }

    /// `e4m3` holds no code times a block scale up to `6 × 448`: the decode keeps every level.
    #[test]
    fn landing_in_e4m3_keeps_every_level() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        assert_eq!(
            nvfp4_split(e4m3, Some(F32), native()),
            ScaleSplit::default()
        );
    }

    /// A sum taking nothing leaves every level to the decode.
    #[test]
    fn a_sum_taking_nothing_keeps_every_level() {
        assert_eq!(nvfp4_split(F16, None, native()), ScaleSplit::default());
    }

    /// A level outside the innermost that varies over the operand is the decode's: nothing is
    /// narrow, and the sum takes nothing.
    #[test]
    fn a_varying_outer_level_keeps_every_level() {
        let levels = [block(ScaleDtype::UE4M3), block(ScaleDtype::UE4M3)];
        let split = ScaleSplit::of(e2m1_placed(true), &levels, Some(F16), Some(F32), native());
        assert_eq!(split, ScaleSplit::default());
    }

    /// Codes placed by byte permutes lie in the order they are stored, lifted to their values.
    #[test]
    fn consecutive_codes_lie_in_order_lifted_to_their_values() {
        let decoded = consecutive_at::harness::<TestRuntime, f32, u32, Const<1>, Const<8>>(
            &[0xF654_3210u32],
            0,
            true,
        );
        assert_eq!(decoded, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, -6.0]);
    }

    #[test]
    fn a_fragment_multiplies_exact_products_in_its_element() {
        let wide = nvfp4_split(F16, Some(F16), native());
        assert!(wide.multiplies_in_element(DecodeSite::Fragment { exact: true }));
    }

    #[test]
    fn a_fragment_multiplies_inexact_products_in_f32() {
        let wide = nvfp4_split(F16, Some(F16), native());
        assert!(!wide.multiplies_in_element(DecodeSite::Fragment { exact: false }));
    }

    #[test]
    fn a_narrow_fragment_multiplies_in_its_element() {
        let narrow = nvfp4_split(F16, Some(F32), native());
        assert!(narrow.multiplies_in_element(DecodeSite::Fragment { exact: false }));
    }
}
