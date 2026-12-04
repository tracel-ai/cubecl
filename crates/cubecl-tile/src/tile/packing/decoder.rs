//! Stored values and their scales turned into values in registers ([`Decoder`]), and what of
//! their scales a decode leaves to the sum it feeds ([`ScaleSplit`]).

use cubecl::ir::features::{EmulatedInstruction, Features, TypeUsage};
use cubecl::ir::{ElemType, FloatKind, Scope};
use cubecl::post_processing::fp4::{E2M1_F16_LIFT, e2m1_words_to_f16_consecutive};
use cubecl::prelude::*;
use cubecl::quant::scheme::{QuantValue, ScaleDtype};
use half::f16;

use crate::{Field, Packing, TileExpand, values_at};

/// Where decoded values land, which decides how a [`Decoder`] reads and scales them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DecodeSite {
    /// A stage a decoding copy fills: a float code read placed, its lift carried by its scale,
    /// each value multiplied in `f32` and rounded once, or in the stage's element where the split
    /// is narrow.
    Stage,
    /// Registers a reader holds at their own element: values read as the tile serves them,
    /// multiplied in `f32` and rounded once.
    Registers,
    /// An instruction's fragment: a float code read lifted to its value, or placed where the
    /// split is narrow, multiplied in the fragment's element.
    Fragment,
    /// An accumulator: values read as the tile serves them, multiplied in the accumulator's
    /// element.
    Accumulator,
}

impl DecodeSite {
    /// `packing` as values landing here read it, under a split that is `narrow` or not.
    fn reads(self, packing: Packing, narrow: bool) -> Packing {
        match (self, packing) {
            (DecodeSite::Stage, _) => packing.placed(),
            (DecodeSite::Fragment, _) if narrow => packing.placed(),
            (
                DecodeSite::Fragment,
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
        matches!(self, DecodeSite::Fragment | DecodeSite::Accumulator)
    }
}

/// What the sum a reader's values are contracted into takes of their scales.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SumShare {
    /// Nothing: the decode keeps every level, as for a sum in memory or no sum at all.
    Nothing,
    /// A sum opened over the values, which a fill, lane runs or steps decode: it takes every
    /// level outside the innermost where each is one value over the operand, and the lift a
    /// narrow decode leaves.
    Opened,
}

/// One level of a tile's scales, as a [`ScaleSplit`] reads it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ScaleLevel {
    /// Whether the level is one value over the whole operand, so a sum may take it.
    pub whole: bool,
    /// The block scale dtype it is stored as, `None` for any other.
    pub dtype: Option<ScaleDtype>,
}

/// The device facts a decode reads: whether `f16` arithmetic is native, and whether the compiler
/// runs `byte_permute` itself.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DecodeFacts {
    pub native_f16: bool,
    pub native_byte_permute: bool,
}

impl DecodeFacts {
    /// The facts of a device of `features`.
    pub fn of(features: &Features) -> Self {
        let f16 = ElemType::Float(FloatKind::F16);
        DecodeFacts {
            native_f16: features.type_usage(f16).contains(TypeUsage::Arithmetic)
                && !features.arithmetic_is_emulated(f16),
            native_byte_permute: !features
                .instruction_is_emulated(EmulatedInstruction::BytePermute),
        }
    }

    /// The facts of the device the kernel expands for; none where it names no device.
    fn of_scope(scope: &Scope) -> Self {
        scope
            .state()
            .device_properties
            .as_ref()
            .map_or_else(Self::default, |device| Self::of(&device.features))
    }
}

/// What a sum takes of one operand's scales, or of several together: levels outside the
/// innermost, and a power of two of the codes' lift.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct SumPart {
    pub outer_levels: usize,
    pub lift_log2: i32,
}

impl SumPart {
    /// This part and `other` taken together.
    pub fn and(self, other: SumPart) -> SumPart {
        SumPart {
            outer_levels: self.outer_levels + other.outer_levels,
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
    /// `into`, their sum taking `share`, on a device of `facts`.
    ///
    /// Narrow where placed `e2m1` codes under one level of block scales, every level outside it
    /// whole, land in `f16` on a device whose `f16` arithmetic is native and a sum takes the rest
    /// ([`Field::f16_scale_lift_log2`]); multiplied as the site does everywhere else.
    pub fn of(
        packing: Packing,
        levels: &[ScaleLevel],
        into: Option<ElemType>,
        share: SumShare,
        facts: DecodeFacts,
    ) -> Self {
        let outer_whole = levels.iter().skip(1).all(|level| level.whole);
        let f16 = Some(ElemType::Float(FloatKind::F16));
        let narrow = match (share, packing, levels.first()) {
            (SumShare::Nothing, _, _) => None,
            (_, Packing::Packed { field }, Some(inner)) if outer_whole && facts.native_f16 => inner
                .dtype
                .filter(|_| into == f16)
                .and_then(|dtype| field.f16_scale_lift_log2(dtype)),
            _ => None,
        };
        let takes_outer = outer_whole && share == SumShare::Opened;
        let lift_log2 = packing.placed().lift().log2() as i32;
        ScaleSplit {
            narrow_lift_log2: narrow,
            sum: SumPart {
                outer_levels: levels.len().saturating_sub(1) * usize::from(takes_outer),
                lift_log2: narrow.map_or(0, |p| lift_log2 - p),
            },
        }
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

impl Decoder {
    /// The decoder of `tile`'s values at `site` under `split`, which the sum they feed decided,
    /// on the device the kernel expands for.
    pub(crate) fn of(
        tile: &TileExpand,
        scope: &Scope,
        site: DecodeSite,
        split: ScaleSplit,
    ) -> DecoderExpand {
        let packing = tile.clone().__expand_packing_method(scope);
        DecoderExpand {
            packing: site.reads(packing, split.narrow_lift_log2.is_some()),
            site,
            split,
            consecutive: DecodeFacts::of_scope(scope).native_byte_permute,
        }
    }

    /// The split of `tile`'s values landing in `into`, their sum taking `share`.
    pub(crate) fn split_of(
        tile: &TileExpand,
        scope: &Scope,
        into: Option<ElemType>,
        share: SumShare,
    ) -> ScaleSplit {
        ScaleSplit::of(
            tile.clone().__expand_packing_method(scope),
            &tile.carried_scales().scale_levels(scope),
            into,
            share,
            DecodeFacts::of_scope(scope),
        )
    }
}

#[cube]
impl Decoder {
    /// A decoder of values stored as `packing`, landing at `site`, keeping every scale.
    pub fn new(#[comptime] packing: Packing, #[comptime] site: DecodeSite) -> Decoder {
        Decoder {
            packing: site.reads(packing, false),
            site,
            split: comptime!(ScaleSplit::default()),
            consecutive: false,
        }
    }

    /// Whether this decoder multiplies in `f16` with every product exact.
    pub fn narrow(&self) -> comptime_type!(bool) {
        comptime!(self.split.narrow_lift_log2.is_some())
    }

    /// Whether the sum takes every level of the scales outside the innermost, which this decoder
    /// multiplies in alone.
    pub fn leaves_outer_levels(&self) -> comptime_type!(bool) {
        comptime!(self.split.sum.outer_levels > 0)
    }

    /// The `NF` values of the stored `line` from `offset` on, as `F`.
    pub fn decode<F: Numeric, I: Numeric, WP: Size, NF: Size>(
        &self,
        line: Vector<I, WP>,
        #[comptime] offset: usize,
    ) -> Vector<F, NF> {
        let nf = NF::value();
        let lifted = comptime!(match self.packing {
            Packing::Packed {
                field:
                    Field::Placed {
                        value: QuantValue::E2M1,
                        lifted,
                    },
            } => Some(lifted),
            _ => None,
        });
        let consecutive = comptime!(
            self.consecutive
                && lifted.is_some()
                && offset.is_multiple_of(E2M1_PER_WORD)
                && nf.is_multiple_of(E2M1_PER_WORD)
        );
        if consecutive {
            consecutive_at::<F, I, WP, NF>(line, offset, comptime!(lifted == Some(true)))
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
        let in_element =
            comptime!(self.site.multiplies_in_element() || self.split.narrow_lift_log2.is_some());
        if in_element {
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
        let lift = comptime!((self.packing.lift() * 2f64.powi(-self.split.sum.lift_log2)) as f32);
        if lift == 1.0 {
            E::cast_from(scale)
        } else {
            E::cast_from(scale * lift)
        }
    }
}

/// `e2m1` codes one word holds.
const E2M1_PER_WORD: usize = 8;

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
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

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

    fn nvfp4_split(share: SumShare, into: ElemType, facts: DecodeFacts) -> ScaleSplit {
        let levels = [block(ScaleDtype::UE4M3), global()];
        ScaleSplit::of(e2m1_placed(true), &levels, Some(into), share, facts)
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
        let fragment = DecodeSite::Fragment;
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

    /// NVFP4 placed into `f16`, `f16` native: the block scale times `2^7` multiplied in `f16`,
    /// the sum taking `2^7` and the per-tensor scale.
    #[test]
    fn nvfp4_into_f16_is_narrow_7_leaving_2_to_the_7_and_the_global() {
        let want = ScaleSplit {
            narrow_lift_log2: Some(7),
            sum: SumPart {
                outer_levels: 1,
                lift_log2: 7,
            },
        };
        assert_eq!(nvfp4_split(SumShare::Opened, F16, native()), want);
    }

    /// Multiplied in `f32`, none of the lift left: `ue8m0` fits no power of two in `f16`, nor
    /// does any scale without native `f16` arithmetic or landing in another element. The sum
    /// still takes the per-tensor scale.
    #[test]
    fn a_ue8m0_scale_or_no_native_f16_stays_f32() {
        let wide = ScaleSplit {
            narrow_lift_log2: None,
            sum: SumPart {
                outer_levels: 1,
                lift_log2: 0,
            },
        };
        let levels = [block(ScaleDtype::UE8M0), global()];
        let ue8m0 = ScaleSplit::of(
            e2m1_placed(true),
            &levels,
            Some(F16),
            SumShare::Opened,
            native(),
        );
        assert_eq!(ue8m0, wide);
        let emulated = DecodeFacts {
            native_f16: false,
            ..native()
        };
        assert_eq!(nvfp4_split(SumShare::Opened, F16, emulated), wide);
        let f32 = ElemType::Float(FloatKind::F32);
        assert_eq!(nvfp4_split(SumShare::Opened, f32, native()), wide);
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

    /// A sum taking nothing leaves every level to the decode.
    #[test]
    fn a_sum_taking_nothing_keeps_every_level() {
        assert_eq!(
            nvfp4_split(SumShare::Nothing, F16, native()),
            ScaleSplit::default()
        );
    }

    /// A level outside the innermost that varies over the operand is the decode's: nothing is
    /// narrow, and the sum takes nothing.
    #[test]
    fn a_varying_outer_level_keeps_every_level() {
        let levels = [block(ScaleDtype::UE4M3), block(ScaleDtype::UE4M3)];
        let split = ScaleSplit::of(
            e2m1_placed(true),
            &levels,
            Some(F16),
            SumShare::Opened,
            native(),
        );
        assert_eq!(split, ScaleSplit::default());
    }
}
