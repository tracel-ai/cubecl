//! The unpacking read, a stored `u32`'s fields served as values, and its mirror, the packing
//! write.

use std::marker::PhantomData;

use cubecl::ir::FloatKind;
use cubecl::ir::VectorSize;
use cubecl::ir::types::Fp8Format;
use cubecl::post_processing::fp4::{e2m1_words_to_f16, e2m1_words_to_f16_placed};
use cubecl::post_processing::minifloat::{
    f32_to_fp8_bits, f32_to_ue8m0_bits, fp8_bits_to_f32, fp8_words_to_f16, fp8_words_to_f16_placed,
    ue8m0_bits_to_f32,
};
use cubecl::prelude::barrier::Barrier;
use cubecl::quant::scheme::QuantValue;
use cubecl::{e2m1x2, e4m3, e5m2};
use cubecl_std::quant::fp4::{e2m1_packed_bits_to_float, float_to_e2m1_bits};

use crate::{Field, FieldDecode, Packing};
use cubecl::prelude::*;
use cubecl_std::tensor::{
    View, ViewExpand, ViewOperations, ViewOperationsExpand, layout::Coordinates,
};

/// Unpack one line of `NQ` stored words into its `NF` values, fields from each word's low bits.
#[cube(harness)]
pub fn unpack_line<F: Numeric, NQ: Size, NF: Size>(
    words: Vector<u32, NQ>,
    #[comptime] field: Field,
) -> Vector<F, NF> {
    match field.decode() {
        FieldDecode::SignExtended => unpack_int_line::<F, NQ, NF>(words, field),
        FieldDecode::Unsigned => unpack_index_line::<F, NQ, NF>(words, field),
        FieldDecode::Reinterpreted => unpack_fp4_line::<F, NQ, NF>(words),
        FieldDecode::Converted => {
            unpack_e2m1_line::<F, NQ, NF>(words, comptime!(FieldDecode::Converted))
        }
        FieldDecode::Placed { lifted } => {
            unpack_e2m1_line::<F, NQ, NF>(words, comptime!(FieldDecode::Placed { lifted }))
        }
        FieldDecode::Byte(format) => unpack_byte_line::<F, NQ, NF>(words, format),
        FieldDecode::ConvertedByte(format) => {
            unpack_converted_byte_line::<F, NQ, NF>(words, format)
        }
        FieldDecode::PlacedByte { format, lifted } => {
            unpack_placed_byte_line::<F, NQ, NF>(words, format, lifted)
        }
        FieldDecode::Bits(kind) => unpack_float_line::<F, NQ, NF>(words, kind),
    }
}

/// The `NF` values starting at `offset` of one stored line, read as `packing` lays them.
#[cube(harness)]
pub fn values_at<F: Numeric, I: Numeric, WP: Size, NF: Size>(
    line: Vector<I, WP>,
    #[comptime] offset: usize,
    #[comptime] packing: Packing,
) -> Vector<F, NF> {
    let nf = NF::value();
    let wp = WP::value();
    match packing {
        Packing::Plain | Packing::Words { .. } if comptime!(offset == 0 && wp == nf) => {
            Vector::<F, NF>::cast_from(line)
        }
        Packing::Plain | Packing::Words { .. } => stored_values_at::<F, I, WP, NF>(line, offset),
        Packing::Packed { field } => packed_values_at::<F, I, WP, NF>(line, offset, field),
    }
}

/// [`values_at`] of a line storing its values as they are, cast one by one.
#[cube]
fn stored_values_at<F: Numeric, I: Numeric, WP: Size, NF: Size>(
    line: Vector<I, WP>,
    #[comptime] offset: usize,
) -> Vector<F, NF> {
    let nf = NF::value();
    let mut out = Vector::<F, NF>::empty();
    #[unroll]
    for j in 0..nf {
        out.insert(j, F::cast_from(line.extract(offset + j)));
    }
    out
}

/// [`values_at`] of a line packing its values into words as `field`.
#[cube]
fn packed_values_at<F: Numeric, I: Numeric, WP: Size, NF: Size>(
    line: Vector<I, WP>,
    #[comptime] offset: usize,
    #[comptime] field: Field,
) -> Vector<F, NF> {
    let nf = NF::value();
    let (bits, per_word) = comptime!((field.size_bits(), field.per_word()));
    let nq = comptime!((nf / per_word).max(1));
    let size!(NQ) = nq;
    let (first, shift) = comptime!((offset / per_word, ((offset % per_word) * bits) as u32));
    let mut words = Vector::<u32, NQ>::empty();
    #[unroll]
    for w in 0..nq {
        words.insert(w, u32::cast_from(line.extract(first + w)) >> shift);
    }
    unpack_line::<F, NQ, NF>(words, field)
}

/// Pack `NF` values into one line of `NQ` words, the mirror of `unpack_line`: each value as
/// the code its field stores, the first in each word's low bits. Each value already lies on the
/// field's grid, so a code reads back as the value it packs: an integer already rounded and in
/// range, a float code already clamped to the format's range, a scale already rounded to its
/// dtype. A placed float code is written as the value it stands for, as any float code is.
#[cube(harness)]
pub fn pack_line<NQ: Size, NF: Size>(
    values: Vector<f32, NF>,
    #[comptime] field: Field,
) -> Vector<u32, NQ> {
    let bits = field.size_bits();
    let nq = NQ::value();
    let nf = NF::value();
    let fields = comptime!(fields_per_word(nq, nf, bits));
    let mask = comptime!(((1u64 << bits) - 1) as u32);
    let codes = codes_of::<NF>(values, field);

    let mut words = Vector::<u32, NQ>::empty();
    #[unroll]
    for w in 0..nq {
        let mut word = 0u32;
        #[unroll]
        for j in 0..fields {
            word |= (codes.extract(w * fields + j) & mask) << comptime!((j * bits) as u32);
        }
        words.insert(w, word);
    }
    words
}

/// `line` with the `NF` values starting at its `offset` written as `packing` lays them, the
/// mirror of [`values_at`]: a packed line's fields there are taken to be zero, and are set.
#[cube(harness)]
pub fn place_at<I: Numeric, WP: Size, NF: Size>(
    line: Vector<I, WP>,
    values: Vector<f32, NF>,
    #[comptime] offset: usize,
    #[comptime] packing: Packing,
) -> Vector<I, WP> {
    match packing {
        Packing::Plain | Packing::Words { .. } => {
            stored_placed_at::<I, WP, NF>(line, values, offset)
        }
        Packing::Packed { field } => packed_placed_at::<I, WP, NF>(line, values, offset, field),
    }
}

/// [`place_at`] into a line storing its values as they are, cast one by one.
#[cube]
fn stored_placed_at<I: Numeric, WP: Size, NF: Size>(
    line: Vector<I, WP>,
    values: Vector<f32, NF>,
    #[comptime] offset: usize,
) -> Vector<I, WP> {
    let nf = NF::value();
    let mut line = line;
    #[unroll]
    for j in 0..nf {
        line.insert(offset + j, I::cast_from(values.extract(j)));
    }
    line
}

/// [`place_at`] into a line packing its values into words as `field`.
#[cube]
fn packed_placed_at<I: Numeric, WP: Size, NF: Size>(
    line: Vector<I, WP>,
    values: Vector<f32, NF>,
    #[comptime] offset: usize,
    #[comptime] field: Field,
) -> Vector<I, WP> {
    let nf = NF::value();
    let mut line = line;
    let (bits, per_word) = comptime!((field.size_bits(), field.per_word()));
    let nq = comptime!((nf / per_word).max(1));
    let size!(NQ) = nq;
    let (first, shift) = comptime!((offset / per_word, ((offset % per_word) * bits) as u32));
    let words = pack_line::<NQ, NF>(values, field);
    #[unroll]
    for w in 0..nq {
        let word = u32::cast_from(line.extract(first + w)) | (words.extract(w) << shift);
        line.insert(first + w, I::cast_from(word));
    }
    line
}

/// Each of `values` as the code `field` stores it, in the low bits: what [`pack_line`] packs.
#[cube(harness)]
fn codes_of<NF: Size>(values: Vector<f32, NF>, #[comptime] field: Field) -> Vector<u32, NF> {
    match field.decode() {
        // Two's complement; the field keeps the low bits.
        FieldDecode::SignExtended => {
            Vector::<u32, NF>::reinterpret(Vector::<i32, NF>::cast_from(values))
        }
        FieldDecode::Unsigned => Vector::<u32, NF>::cast_from(values),
        FieldDecode::Reinterpreted | FieldDecode::Converted | FieldDecode::Placed { .. } => {
            float_to_e2m1_bits::<f32, NF>(values)
        }
        FieldDecode::Byte(Fp8Format::UE8M0) => f32_to_ue8m0_bits::<NF>(values),
        FieldDecode::Byte(format)
        | FieldDecode::PlacedByte { format, .. }
        | FieldDecode::ConvertedByte(format) => f32_to_fp8_bits::<NF>(values, format),
        FieldDecode::Bits(kind) => float_codes_of::<NF>(values, kind),
    }
}

/// [`codes_of`] a field holding floats of `kind` as their bits.
#[cube]
fn float_codes_of<NF: Size>(
    values: Vector<f32, NF>,
    #[comptime] kind: FloatKind,
) -> Vector<u32, NF> {
    let bits = Vector::<u32, NF>::reinterpret(values);
    match kind {
        FloatKind::F32 => bits,
        FloatKind::F16 => f16_codes_of::<NF>(bits),
        // `bf16` is a truncated `f32`, and the value already lies on its grid.
        _ => bits >> Vector::new(16u32),
    }
}

/// The `f16` codes of the `f32` values whose bits are `bits`.
#[cube]
fn f16_codes_of<NF: Size>(bits: Vector<u32, NF>) -> Vector<u32, NF> {
    let mut codes = Vector::<u32, NF>::empty();
    #[unroll]
    for j in 0..NF::value() {
        codes.insert(j, f32_bits_to_f16(bits.extract(j)));
    }
    codes
}

/// Fields one word contributes to an `nf`-wide line of `nq` words.
fn fields_per_word(nq: usize, nf: usize, bits: usize) -> usize {
    let per_word = u32::BITS as usize / bits;
    let fields = nf / nq;
    assert!(
        fields > 0 && fields <= per_word && nf == fields * nq,
        "unpack_line: {nf} values from {nq} words of {per_word} fields"
    );
    fields
}

/// The integer fields, sign-extended out of their slots.
#[cube]
fn unpack_int_line<F: Numeric, NQ: Size, NF: Size>(
    words: Vector<u32, NQ>,
    #[comptime] field: Field,
) -> Vector<F, NF> {
    let bits = field.size_bits();
    let nq = NQ::value();
    let nf = NF::value();
    let factor = comptime!(fields_per_word(nq, nf, bits));
    let mask = comptime!(((1u64 << bits) - 1) as u32);
    let sign = 1u32 << (bits - 1);

    let mut out = Vector::<F, NF>::empty();
    #[unroll]
    for w in 0..words.vector_size() {
        let word = words.extract(w);
        let base = w * factor;
        #[unroll]
        for j in 0..factor {
            let raw = (word >> comptime!((j * bits) as u32)) & mask;
            // Branchless sign extension: `(raw ^ s) - s` with `s = 2^(bits-1)`.
            let value = (raw ^ sign) as i32 - sign as i32;
            out.insert(base + j, F::cast_from(value));
        }
    }
    out
}

/// The index fields, their raw bits as they lie.
#[cube]
fn unpack_index_line<F: Numeric, NQ: Size, NF: Size>(
    words: Vector<u32, NQ>,
    #[comptime] field: Field,
) -> Vector<F, NF> {
    let bits = field.size_bits();
    let nq = NQ::value();
    let nf = NF::value();
    let factor = comptime!(fields_per_word(nq, nf, bits));
    let mask = comptime!(((1u64 << bits) - 1) as u32);

    let mut out = Vector::<F, NF>::empty();
    #[unroll]
    for w in 0..words.vector_size() {
        let word = words.extract(w);
        let base = w * factor;
        #[unroll]
        for j in 0..factor {
            out.insert(
                base + j,
                F::cast_from((word >> comptime!((j * bits) as u32)) & mask),
            );
        }
    }
    out
}

/// The `e2m1` fields, decoded a byte pair at a time in software, on a device that does not convert
/// `e2m1x2` itself.
#[cube]
fn unpack_fp4_line<F: Numeric, NQ: Size, NF: Size>(words: Vector<u32, NQ>) -> Vector<F, NF> {
    let pair = comptime!(QuantValue::E2M1.native_packing());
    let nq = NQ::value();
    let nf = NF::value();
    let fields = comptime!(fields_per_word(nq, nf, QuantValue::E2M1.size_bits()));
    let bytes = fields.div_ceil(pair);

    let mut out = Vector::<F, NF>::empty();
    #[unroll]
    for w in 0..words.vector_size() {
        let word = words.extract(w);
        let base = w * fields;
        #[unroll]
        for j in 0..bytes {
            let byte = (word >> comptime!((j * 8) as u32)) & 0xff;
            let values = e2m1_packed_bits_to_float::<F, Const<2>>(byte);
            out.insert(base + j * pair, values.extract(0usize));
            if j * pair + 1 < fields {
                out.insert(base + j * pair + 1, values.extract(1usize));
            }
        }
    }
    out
}

/// The `e2m1` fields, eight a word, `decode` saying how a word becomes them: cast as four
/// `e2m1x2` on a device that converts them, the compiler choosing how; or, on a device that
/// emulates the conversion, decoded from the word's bits as `f16` pairs, lifted to their values or
/// placed, each [`E2M1_F16_LIFT`](cubecl::post_processing::fp4::E2M1_F16_LIFT) short of its value,
/// for a reader whose factor carries the lift. A word whose line takes fewer of its fields keeps
/// the first.
#[cube]
fn unpack_e2m1_line<F: Numeric, NQ: Size, NF: Size>(
    words: Vector<u32, NQ>,
    #[comptime] decode: FieldDecode,
) -> Vector<F, NF> {
    let nq = NQ::value();
    let nf = NF::value();
    let fields = comptime!(fields_per_word(nq, nf, QuantValue::E2M1.size_bits()));

    let mut out = Vector::<F, NF>::empty();
    #[unroll]
    for w in 0..words.vector_size() {
        let word = Vector::<u32, Const<1>>::new(words.extract(w));
        let values = match decode {
            FieldDecode::Placed { lifted: true } => {
                Vector::<F, Const<8>>::cast_from(e2m1_words_to_f16::<Const<1>, Const<8>>(word))
            }
            FieldDecode::Placed { lifted: false } => Vector::<F, Const<8>>::cast_from(
                e2m1_words_to_f16_placed::<Const<1>, Const<8>>(word),
            ),
            _ => Vector::<F, Const<8>>::cast_from(Vector::<e2m1x2, Const<4>>::reinterpret(
                words.extract(w),
            )),
        };
        #[unroll]
        for j in 0..fields {
            out.insert(w * fields + j, values.extract(j));
        }
    }
    out
}

/// The 8-bit float codes, four a word, cast by the device: each word reinterpreted as four of
/// them, which the compiler lowers to the device's conversion.
#[cube]
fn unpack_converted_byte_line<F: Numeric, NQ: Size, NF: Size>(
    words: Vector<u32, NQ>,
    #[comptime] format: Fp8Format,
) -> Vector<F, NF> {
    let nq = NQ::value();
    let nf = NF::value();
    let fields = comptime!(fields_per_word(nq, nf, 8));

    let mut out = Vector::<F, NF>::empty();
    #[unroll]
    for w in 0..words.vector_size() {
        let word = words.extract(w);
        let values = match format {
            Fp8Format::E4M3 => {
                Vector::<F, Const<4>>::cast_from(Vector::<e4m3, Const<4>>::reinterpret(word))
            }
            Fp8Format::E5M2 => {
                Vector::<F, Const<4>>::cast_from(Vector::<e5m2, Const<4>>::reinterpret(word))
            }
            other => {
                panic!("unpack_converted_byte_line: {other:?} is not a value a device converts")
            }
        };
        #[unroll]
        for j in 0..fields {
            out.insert(w * fields + j, values.extract(j));
        }
    }
    out
}

/// The 8-bit float codes, one byte each, through the format's decoder on `u32` patterns.
#[cube]
fn unpack_byte_line<F: Numeric, NQ: Size, NF: Size>(
    words: Vector<u32, NQ>,
    #[comptime] format: Fp8Format,
) -> Vector<F, NF> {
    let nq = NQ::value();
    let nf = NF::value();
    let fields = comptime!(fields_per_word(nq, nf, 8));

    let mut out = Vector::<F, NF>::empty();
    #[unroll]
    for w in 0..words.vector_size() {
        let word = words.extract(w);
        let base = w * fields;
        #[unroll]
        for j in 0..fields {
            let byte = Vector::<u32, Const<1>>::new((word >> comptime!((j * 8) as u32)) & 0xff);
            let value = match format {
                Fp8Format::UE8M0 => ue8m0_bits_to_f32::<Const<1>>(byte),
                _ => fp8_bits_to_f32::<Const<1>>(byte, format),
            };
            out.insert(base + j, F::cast_from(value.extract(0usize)));
        }
    }
    out
}

/// The 8-bit float codes, four a word, decoded from each word's bits as `f16` pairs: lifted to
/// their values, or, where `lifted` is false, each placed
/// [`fp8_f16_lift`](cubecl::post_processing::minifloat::fp8_f16_lift) short of its value, for a
/// reader whose factor carries the lift. A word whose line takes fewer of its fields keeps the
/// first.
#[cube]
fn unpack_placed_byte_line<F: Numeric, NQ: Size, NF: Size>(
    words: Vector<u32, NQ>,
    #[comptime] format: Fp8Format,
    #[comptime] lifted: bool,
) -> Vector<F, NF> {
    let nq = NQ::value();
    let nf = NF::value();
    let fields = comptime!(fields_per_word(nq, nf, 8));

    let mut out = Vector::<F, NF>::empty();
    #[unroll]
    for w in 0..words.vector_size() {
        let word = Vector::<u32, Const<1>>::new(words.extract(w));
        let values = if lifted {
            Vector::<F, Const<4>>::cast_from(fp8_words_to_f16::<Const<1>, Const<4>>(word, format))
        } else {
            Vector::<F, Const<4>>::cast_from(fp8_words_to_f16_placed::<Const<1>, Const<4>>(
                word, format,
            ))
        };
        #[unroll]
        for j in 0..fields {
            out.insert(w * fields + j, values.extract(j));
        }
    }
    out
}

/// One `f16` bit pattern decoded to `f32` in integer arithmetic; high bits are ignored.
#[cube(harness)]
fn f16_bits_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x8000u32) << 16u32;
    let exponent = (bits >> 10u32) & 0x1fu32;
    let mantissa = bits & 0x3ffu32;
    // Rebias the exponent 15 -> 127 and widen the mantissa; a zero exponent is subnormal.
    let normal = sign | ((exponent + 112u32) << 23u32) | (mantissa << 13u32);
    let subnormal = sign | u32::reinterpret(f32::cast_from(mantissa) * 5.9604645e-8f32);
    let finite = select(exponent == 0u32, subnormal, normal);
    let special = select(
        mantissa == 0u32,
        sign | 0x7f80_0000u32,
        sign | 0x7fc0_0000u32,
    );
    f32::reinterpret(select(exponent == 31u32, special, finite))
}

/// One finite `f32` on `f16`'s grid, given as its bits, as the `f16` bit pattern in integer
/// arithmetic, the mirror of [`f16_bits_to_f32`]: a device without `f16` arithmetic has no
/// `f16` to reinterpret, and casting to one there keeps the `f32`.
#[cube(harness)]
fn f32_bits_to_f16(bits: u32) -> u32 {
    let sign = (bits >> 16u32) & 0x8000u32;
    let exponent = (bits >> 23u32) & 0xffu32;
    let mantissa = bits & 0x007f_ffffu32;
    // Rebias the exponent 127 -> 15 and narrow the mantissa; below `2^-14` the value is subnormal,
    // a whole number of `2^-24`.
    let normal = sign | ((exponent - 112u32) << 10u32) | (mantissa >> 13u32);
    let magnitude = f32::reinterpret(bits & 0x7fff_ffffu32);
    let subnormal = sign | u32::cast_from(magnitude * 16_777_216.0f32);
    select(exponent < 113u32, subnormal, normal)
}

/// The whole floats, each read out of its own slot.
#[cube]
fn unpack_float_line<F: Numeric, NQ: Size, NF: Size>(
    words: Vector<u32, NQ>,
    #[comptime] kind: FloatKind,
) -> Vector<F, NF> {
    let bits = comptime!(Field::float_bits(kind));
    let nq = NQ::value();
    let nf = NF::value();
    let fields = comptime!(fields_per_word(nq, nf, bits));

    let mut out = Vector::<F, NF>::empty();
    #[unroll]
    for w in 0..words.vector_size() {
        let word = words.extract(w);
        let base = w * fields;
        #[unroll]
        for j in 0..fields {
            let slot = word >> comptime!((j * bits) as u32);
            // `bf16` is a truncated `f32`, so shifting it back is the decode.
            let value = match kind {
                FloatKind::F32 => F::cast_from(f32::reinterpret(slot)),
                FloatKind::F16 => F::cast_from(f16_bits_to_f32(slot)),
                _ => F::cast_from(f32::reinterpret((slot & 0xffffu32) << 16u32)),
            };
            out.insert(base + j, value);
        }
    }
    out
}

/// A [`View`] over stored words serving `Vector<F, NF>` lines, `NF = NQ * factor`.
#[expect(dead_code, reason = "read through the expand impls below")]
#[derive(CubeType, Clone)]
pub struct PackedView<'a, NQ: Size, F: Numeric, NF: Size, C: Coordinates + 'static> {
    words: View<'a, Vector<u32, NQ>, C>,
    #[cube(comptime)]
    field: Field,
    #[cube(comptime)]
    _ty: PhantomData<(F, NF)>,
}

#[cube]
impl<'a, NQ: Size, F: Numeric, NF: Size, C: Coordinates + 'static> PackedView<'a, NQ, F, NF, C> {
    pub fn new(words: View<'a, Vector<u32, NQ>, C>, #[comptime] field: Field) -> Self {
        PackedView::<'a, NQ, F, NF, C> {
            words,
            field,
            _ty: PhantomData,
        }
    }
}

#[cube]
impl<'a, NQ: Size, F: Numeric, NF: Size, C: Coordinates + 'static> PackedView<'a, NQ, F, NF, C> {
    /// This view as a plain [`View`] of served values.
    pub fn view(self) -> View<'a, Vector<F, NF>, C> {
        intrinsic!(|scope| ViewExpand::new(scope, self))
    }
}

impl<'a, NQ: Size, F: Numeric, NF: Size, C: Coordinates + 'static>
    PackedViewExpand<'a, NQ, F, NF, C>
{
    /// Binds `NQ` to the width these words are read at, before a read.
    ///
    /// A width is bound by its `size!` site, one marker however many operands the site serves:
    /// two packed operands of a kernel bound at different widths each rebind it, and a view read
    /// after the other was built would otherwise unpack at the other's width.
    fn own_width(&self, scope: &Scope) {
        let words = self.words.__expand_vector_size_method(scope);
        scope.register_size::<NQ>(words);
    }

    fn unpack(
        &self,
        scope: &Scope,
        words: NativeExpand<Vector<u32, NQ>>,
    ) -> NativeExpand<Vector<F, NF>> {
        unpack_line::expand::<F, NQ, NF>(scope, words, self.field)
    }
}

impl<'a, NQ: Size, F: Numeric, NF: Size, C: Coordinates + 'static> Vectorized
    for PackedView<'a, NQ, F, NF, C>
{
}

impl<'a, NQ: Size, F: Numeric, NF: Size, C: Coordinates + 'static> VectorizedExpand
    for PackedViewExpand<'a, NQ, F, NF, C>
{
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        self.words.__expand_vector_size_method(scope)
            * (u32::BITS as usize / self.field.size_bits())
    }
}

impl<'a, NQ: Size, F: Numeric, NF: Size, C: Coordinates + 'static> ViewOperations<Vector<F, NF>, C>
    for PackedView<'a, NQ, F, NF, C>
{
}

impl<'a, NQ: Size, F: Numeric, NF: Size, C: Coordinates + 'static>
    ViewOperationsExpand<Vector<F, NF>, C> for PackedViewExpand<'a, NQ, F, NF, C>
{
    fn __expand_read_method(
        &self,
        scope: &Scope,
        pos: <C>::ExpandType,
    ) -> NativeExpand<Vector<F, NF>> {
        self.own_width(scope);
        let words = self.words.clone().__expand_read_method(scope, pos);
        self.unpack(scope, words)
    }

    fn __expand_read_checked_method(
        &self,
        scope: &Scope,
        pos: <C>::ExpandType,
    ) -> NativeExpand<Vector<F, NF>> {
        self.own_width(scope);
        let words = self.words.clone().__expand_read_checked_method(scope, pos);
        self.unpack(scope, words)
    }

    fn __expand_read_masked_method(
        &self,
        scope: &Scope,
        pos: <C>::ExpandType,
        mask_value: NativeExpand<Vector<F, NF>>,
    ) -> NativeExpand<Vector<F, NF>> {
        self.own_width(scope);
        let words = self
            .words
            .clone()
            .__expand_read_checked_method(scope, pos.clone());
        let in_bounds = self.__expand_is_in_bounds_method(scope, pos);
        let value = self.unpack(scope, words);
        select::expand::<Vector<F, NF>>(scope, in_bounds, value, mask_value)
    }

    fn __expand_read_unchecked_method(
        &self,
        scope: &Scope,
        pos: <C>::ExpandType,
    ) -> NativeExpand<Vector<F, NF>> {
        self.own_width(scope);
        let words = self
            .words
            .clone()
            .__expand_read_unchecked_method(scope, pos);
        self.unpack(scope, words)
    }

    fn __expand_as_linear_slice_method(
        &self,
        _scope: &Scope,
        _pos: <C>::ExpandType,
        _end: <C>::ExpandType,
    ) -> &SliceExpand<Vector<F, NF>> {
        panic!("PackedView: a packed operand has no raw slice of served values")
    }

    fn __expand_shape_method(&self, scope: &Scope) -> <C>::ExpandType {
        self.words.clone().__expand_shape_method(scope)
    }

    fn __expand_is_in_bounds_method(
        &self,
        scope: &Scope,
        pos: C::ExpandType,
    ) -> NativeExpand<bool> {
        self.words.clone().__expand_is_in_bounds_method(scope, pos)
    }

    fn __expand_tensor_map_load_method(
        &self,
        _scope: &Scope,
        _barrier: &NativeExpand<Barrier>,
        _shared_memory: &mut SliceExpand<Vector<F, NF>>,
        _pos: C::ExpandType,
    ) {
        panic!("PackedView: a tensor map cannot unpack on the fly")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl::e2m1;
    use cubecl_runtime::TestRuntime;

    const Q8S: Field = Field::Quant(QuantValue::Q8S);
    const Q4S: Field = Field::Quant(QuantValue::Q4S);
    const INDEX4: Field = Field::Index { bits: 4 };

    /// The value in slot `slot` of `word` unpacked as `field` into a line of `NF` values.
    #[cube(harness)]
    fn unpacked_at<NF: Size>(word: u32, slot: u32, #[comptime] field: Field) -> f32 {
        let words = Vector::<u32, Const<1>>::new(word);
        unpack_line::<f32, Const<1>, NF>(words, field).extract_dynamic(usize::cast_from(slot))
    }

    /// `word` unpacked as `field` into its `NF` values, then packed back.
    #[cube(harness)]
    fn repacked<NF: Size>(word: u32, #[comptime] field: Field) -> u32 {
        let words = Vector::<u32, Const<1>>::new(word);
        let values = unpack_line::<f32, Const<1>, NF>(words, field);
        pack_line::<Const<1>, NF>(values, field).extract(0usize)
    }

    /// The codes of a `bits`-wide field that stand for a finite value, by `value`.
    fn finite_codes(bits: u32, value: &impl Fn(u32) -> f32) -> Vec<u32> {
        (0..1u32 << bits)
            .filter(|&code| value(code).is_finite())
            .collect()
    }

    /// The low `bits` bits of a word.
    fn field_mask(bits: u32) -> u32 {
        u32::MAX >> (u32::BITS - bits)
    }

    /// Every finite code of a `bits`-wide field in each slot of a word, as the word and the slot.
    /// Every other slot holds the highest finite code, which sets the field's top bits, so a
    /// field read or written without masking its neighbours shows.
    fn codes_in_every_slot(bits: u32, value: &impl Fn(u32) -> f32) -> Vec<(u32, u32)> {
        let codes = finite_codes(bits, value);
        let filler = *codes.last().expect("a field should have a finite code");
        let mask = field_mask(bits);
        let slots = u32::BITS / bits;
        let filled = (0..slots).fold(0u32, |word, slot| word | filler << (slot * bits));
        codes
            .into_iter()
            .flat_map(|code| {
                (0..slots).map(move |slot| {
                    let shift = slot * bits;
                    (filled & !(mask << shift) | code << shift, slot)
                })
            })
            .collect()
    }

    /// Every finite code of `field`, in each slot of a word, unpacks to the value `value` gives
    /// it, a negative zero included.
    fn assert_unpacks<NF: Size>(field: Field, bits: u32, value: impl Fn(u32) -> f32) {
        let words = codes_in_every_slot(bits, &value);
        for ((word, slot), unpacked) in unpacked_at::table::<TestRuntime, NF>(field, &words) {
            let code = word >> (slot * bits) & field_mask(bits);
            assert_eq!(
                unpacked.to_bits(),
                value(code).to_bits(),
                "{field:?} slot {slot} of {word:#010x} unpacked to {unpacked}"
            );
        }
    }

    /// Every finite code of `field`, in each slot of a word, packs back to that word.
    fn assert_repacks<NF: Size>(field: Field, bits: u32, value: impl Fn(u32) -> f32) {
        let words = codes_in_every_slot(bits, &value)
            .into_iter()
            .map(|(word, _)| word)
            .collect::<Vec<_>>();
        for (word, packed) in repacked::table::<TestRuntime, NF>(field, &words) {
            assert_eq!(
                packed, word,
                "{field:?} word {word:#010x} packed back to {packed:#010x}"
            );
        }
    }

    /// A `bits`-wide two's complement code's value.
    fn signed(bits: u32) -> impl Fn(u32) -> f32 {
        move |code| match code < 1 << (bits - 1) {
            true => code as f32,
            false => code as f32 - (1u32 << bits) as f32,
        }
    }

    fn unsigned(code: u32) -> f32 {
        code as f32
    }

    fn e4m3_value(code: u32) -> f32 {
        e4m3::from_bits(code as u8).to_f32()
    }

    fn e5m2_value(code: u32) -> f32 {
        e5m2::from_bits(code as u8).to_f32()
    }

    fn e2m1_value(code: u32) -> f32 {
        e2m1::from_bits(code as u8).to_f32()
    }

    fn f16_value(code: u32) -> f32 {
        half::f16::from_bits(code as u16).to_f32()
    }

    fn bf16_value(code: u32) -> f32 {
        half::bf16::from_bits(code as u16).to_f32()
    }

    #[test]
    fn every_signed_integer_code_unpacks_to_its_value_from_each_slot() {
        assert_unpacks::<Const<4>>(Q8S, 8, signed(8));
        assert_unpacks::<Const<8>>(Q4S, 4, signed(4));
        assert_unpacks::<Const<16>>(Field::Quant(QuantValue::Q2S), 2, signed(2));
    }

    #[test]
    fn every_signed_integer_code_packs_back_from_each_slot() {
        assert_repacks::<Const<4>>(Q8S, 8, signed(8));
        assert_repacks::<Const<8>>(Q4S, 4, signed(4));
        assert_repacks::<Const<16>>(Field::Quant(QuantValue::Q2S), 2, signed(2));
    }

    #[test]
    fn every_index_code_unpacks_unsigned_from_each_slot() {
        assert_unpacks::<Const<4>>(Field::Index { bits: 8 }, 8, unsigned);
        assert_unpacks::<Const<8>>(INDEX4, 4, unsigned);
        assert_unpacks::<Const<16>>(Field::Index { bits: 2 }, 2, unsigned);
    }

    #[test]
    fn every_index_code_packs_back_from_each_slot() {
        assert_repacks::<Const<4>>(Field::Index { bits: 8 }, 8, unsigned);
        assert_repacks::<Const<8>>(INDEX4, 4, unsigned);
        assert_repacks::<Const<16>>(Field::Index { bits: 2 }, 2, unsigned);
    }

    #[test]
    fn every_finite_minifloat_code_unpacks_to_its_value_from_each_slot() {
        assert_unpacks::<Const<4>>(Field::Fp8(Fp8Format::E4M3), 8, e4m3_value);
        assert_unpacks::<Const<4>>(Field::Fp8(Fp8Format::E5M2), 8, e5m2_value);
        assert_unpacks::<Const<8>>(Field::Quant(QuantValue::E2M1), 4, e2m1_value);
    }

    #[test]
    fn every_finite_minifloat_code_packs_back_from_each_slot() {
        assert_repacks::<Const<4>>(Field::Fp8(Fp8Format::E4M3), 8, e4m3_value);
        assert_repacks::<Const<4>>(Field::Fp8(Fp8Format::E5M2), 8, e5m2_value);
        assert_repacks::<Const<8>>(Field::Quant(QuantValue::E2M1), 4, e2m1_value);
    }

    #[test]
    fn every_finite_half_code_unpacks_to_its_value_from_each_slot() {
        assert_unpacks::<Const<2>>(Field::Float(FloatKind::F16), 16, f16_value);
        assert_unpacks::<Const<2>>(Field::Float(FloatKind::BF16), 16, bf16_value);
    }

    #[test]
    fn every_finite_half_code_packs_back_from_each_slot() {
        assert_repacks::<Const<2>>(Field::Float(FloatKind::F16), 16, f16_value);
        assert_repacks::<Const<2>>(Field::Float(FloatKind::BF16), 16, bf16_value);
    }

    /// Every `f16` bit pattern widens to the value the `half` crate reads, and a NaN to a NaN of
    /// its sign.
    #[test]
    fn every_f16_widens_to_its_value() {
        let patterns = (0..=u32::from(u16::MAX)).collect::<Vec<_>>();
        for (bits, widened) in f16_bits_to_f32::table::<TestRuntime>(&patterns) {
            let value = f16_value(bits);
            let same = match value.is_nan() {
                true => widened.is_nan() && widened.is_sign_negative() == value.is_sign_negative(),
                false => widened.to_bits() == value.to_bits(),
            };
            assert!(same, "{bits:#06x} widened to {widened}, not {value}");
        }
    }

    /// Every finite `f16`, widened, narrows to the bits the `half` crate gives it, subnormals and
    /// negative zero included.
    #[test]
    fn every_finite_f16_narrows_back_to_its_bits() {
        let widened = finite_codes(16, &f16_value)
            .into_iter()
            .map(|bits| f16_value(bits).to_bits())
            .collect::<Vec<_>>();
        for (bits, narrowed) in f32_bits_to_f16::table::<TestRuntime>(&widened) {
            let expected = half::f16::from_f32(f32::from_bits(bits)).to_bits();
            assert_eq!(narrowed, u32::from(expected), "{:e}", f32::from_bits(bits));
        }
    }

    #[test]
    fn bits_above_an_f16_are_ignored() {
        assert_eq!(f16_bits_to_f32::harness::<TestRuntime>(0xFFFF_3C00), 1.0);
    }

    #[test]
    fn a_signed_integer_code_is_its_twos_complement() {
        let codes = codes_of::harness::<TestRuntime, Const<2>>(&[-1.0, 5.0], Q8S);
        assert_eq!(codes, [u32::MAX, 5]);
    }

    #[test]
    fn an_index_code_is_its_value() {
        let codes = codes_of::harness::<TestRuntime, Const<2>>(&[3.0, 15.0], INDEX4);
        assert_eq!(codes, [3, 15]);
    }

    #[test]
    fn a_half_code_is_its_bits() {
        let f16 = codes_of::harness::<TestRuntime, Const<1>>(&[1.0], Field::Float(FloatKind::F16));
        let bf16 =
            codes_of::harness::<TestRuntime, Const<1>>(&[1.0], Field::Float(FloatKind::BF16));
        assert_eq!(f16, [0x3C00]);
        assert_eq!(bf16, [0x3F80]);
    }

    /// Eight 4-bit codes to a word, the first in its low bits, a negative one its low bits alone.
    #[test]
    fn a_line_packs_its_first_value_into_the_low_bits() {
        let words = pack_line::harness::<TestRuntime, Const<1>, Const<8>>(
            &[1.0, -1.0, 2.0, -8.0, 0.0, 0.0, 0.0, 7.0],
            Q4S,
        );
        assert_eq!(words, [0x7000_82F1]);
    }

    /// A line of four 8-bit values over two words fills two fields of each.
    #[test]
    fn a_line_spread_over_words_fills_each_from_its_low_bits() {
        let words =
            pack_line::harness::<TestRuntime, Const<2>, Const<4>>(&[1.0, 2.0, 3.0, 4.0], Q8S);
        assert_eq!(words, [0x0201, 0x0403]);
    }

    #[test]
    fn a_signed_integer_field_unpacks_sign_extended() {
        let values =
            unpack_line::harness::<TestRuntime, f32, Const<1>, Const<8>>(&[0x7000_82F1], Q4S);
        assert_eq!(values, [1.0, -1.0, 2.0, -8.0, 0.0, 0.0, 0.0, 7.0]);
    }

    #[test]
    fn plain_values_are_read_from_their_offset() {
        let values = values_at::harness::<TestRuntime, f32, u32, Const<4>, Const<2>>(
            &[1, 2, 3, 4],
            2,
            Packing::Plain,
        );
        assert_eq!(values, [3.0, 4.0]);
    }

    #[test]
    fn packed_values_are_read_from_the_fields_at_their_offset() {
        let values = values_at::harness::<TestRuntime, f32, u32, Const<1>, Const<2>>(
            &[0x0403_0201],
            2,
            Packing::Packed { field: Q8S },
        );
        assert_eq!(values, [3.0, 4.0]);
    }

    #[test]
    fn plain_values_are_placed_at_their_offset() {
        let line = place_at::harness::<TestRuntime, u32, Const<4>, Const<2>>(
            &[0, 0, 0, 0],
            &[5.0, 6.0],
            1,
            Packing::Plain,
        );
        assert_eq!(line, [0, 5, 6, 0]);
    }

    #[test]
    fn packed_values_are_placed_into_the_fields_at_their_offset() {
        let line = place_at::harness::<TestRuntime, u32, Const<1>, Const<2>>(
            &[0x0201],
            &[3.0, 4.0],
            2,
            Packing::Packed { field: Q8S },
        );
        assert_eq!(line, [0x0403_0201]);
    }
}
