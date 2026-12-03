//! Stored values and their scales turned into values in registers ([`Decoder`]).

use cubecl::prelude::*;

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
    /// An instruction's fragment: a float code read lifted to its value, multiplied in the
    /// fragment's element.
    Fragment,
    /// An accumulator: values read as the tile serves them, multiplied in the accumulator's
    /// element.
    Accumulator,
}

impl DecodeSite {
    /// `packing` as values landing here read it.
    fn reads(self, packing: Packing) -> Packing {
        match (self, packing) {
            (DecodeSite::Stage, _) => packing.placed(),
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

/// Turns stored values, words of fields or plain values, into values in registers, and
/// multiplies them by their scales, as the place they land decides ([`DecodeSite`]).
#[derive(CubeType, Clone, Copy)]
pub struct Decoder {
    /// The stored values as read where they land.
    #[cube(comptime)]
    packing: Packing,
    #[cube(comptime)]
    site: DecodeSite,
}

#[cube]
impl Decoder {
    /// A decoder of values stored as `packing`, landing at `site`.
    pub fn new(#[comptime] packing: Packing, #[comptime] site: DecodeSite) -> Decoder {
        Decoder {
            packing: site.reads(packing),
            site,
        }
    }

    /// The `NF` values of the stored `line` from `offset` on, as `F`.
    pub fn decode<F: Numeric, I: Numeric, WP: Size, NF: Size>(
        &self,
        line: Vector<I, WP>,
        #[comptime] offset: usize,
    ) -> Vector<F, NF> {
        values_at::<F, I, WP, NF>(line, offset, comptime!(self.packing))
    }

    /// The field in the low bits of `word`, as `F`.
    pub fn decode_field<F: Numeric>(&self, word: u32) -> F {
        self.decode::<F, u32, Const<1>, Const<1>>(Vector::new(word), 0usize)
            .extract(0usize)
    }

    /// `values` under `scale`, as `O`: multiplied in `O`, or in `f32` and rounded to `O` once,
    /// as where they land decides.
    pub fn scaled<E: Numeric, O: Numeric, V: Size>(
        &self,
        values: Vector<E, V>,
        scale: f32,
    ) -> Vector<O, V> {
        if comptime!(self.site.multiplies_in_element()) {
            Vector::<O, V>::cast_from(values) * Vector::<O, V>::new(self.scale::<O>(scale))
        } else {
            Vector::<O, V>::cast_from(
                Vector::<f32, V>::cast_from(values)
                    * Vector::<f32, V>::new(self.scale::<f32>(scale)),
            )
        }
    }

    /// What a value is multiplied by under `scale`, as `E`: `scale` times the lift a value read
    /// placed is short of.
    pub fn scale<E: Numeric>(&self, scale: f32) -> E {
        let lift = comptime!(self.packing.lift() as f32);
        if lift == 1.0 {
            E::cast_from(scale)
        } else {
            E::cast_from(scale * lift)
        }
    }
}

#[cfg(test)]
mod tests {
    use cubecl::quant::scheme::QuantValue;

    use super::*;

    fn e2m1_placed(lifted: bool) -> Packing {
        Packing::Packed {
            field: Field::Placed {
                value: QuantValue::E2M1,
                lifted,
            },
        }
    }

    #[test]
    fn a_stage_reads_a_code_placed() {
        assert_eq!(
            DecodeSite::Stage.reads(e2m1_placed(true)),
            e2m1_placed(false)
        );
    }

    #[test]
    fn a_fragment_reads_a_code_lifted() {
        assert_eq!(
            DecodeSite::Fragment.reads(e2m1_placed(false)),
            e2m1_placed(true)
        );
    }

    #[test]
    fn registers_read_a_code_as_served() {
        assert_eq!(
            DecodeSite::Registers.reads(e2m1_placed(false)),
            e2m1_placed(false)
        );
    }
}
