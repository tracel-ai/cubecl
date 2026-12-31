//! The decoding copy through a table or scales ([`Tile::lookup`], [`Tile::mul`]).

use crate::tile::kind::memory::base::Guard;
use cubecl::e2m1;
use cubecl::ir::features::{EmulatedInstruction, Plane, TypeUsage};
use cubecl::ir::types::Fp8Format;
use cubecl::ir::{DeviceProperties, ElemType, FloatKind};
use cubecl::prelude::*;
use half::{bf16, f16};

use cubecl_std::tensor::layout::CoordsDyn;

use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::copy_engine::Route;
use crate::operand::packing::Packing;
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::partition::level::COPIED_LINE_DIMENSION;
use crate::space::walk::base::Walk;
use crate::tile::base::Tile;
use crate::tile::factor::Factor;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::view::masked::Masked;
use crate::tile::kind::memory::view::masked_mut::MaskedMut;
use crate::tile::packing::decoder::{DecodeSite, Decoder};

/// Where the lines of a decoded load land: the `load` it reads over `space`, its values stored
/// as `stored_as`, and the window over `dst` they are written into, in `lands`.
#[derive(Clone, Debug)]
struct DecodedLanding {
    pub load: VectorTile,
    pub space: Space,
    pub dst: Space,
    pub lands: VectorTile,
    pub stored_as: Packing,
}

#[cube]
pub fn copy_scaled_from<S: Numeric, R: Numeric>(this: &mut Tile, src: &Tile) {
    // It decodes in the unit that loads each line; an engine moving memory to memory lands the
    // bytes as they lie.
    let delivery = src.delivery();
    comptime!(assert!(
        delivery.route() == Route::Registers,
        "Tile::dequantize_from: a decoding copy cannot be delivered {delivery:?}; deliver it \
         SyncPerUnit, or stage it as it lies and decode out of the stage"
    ));
    let load = src.vector_tile();
    let sw = comptime!(load.values());
    let packing = src.packing();
    match comptime!(packing) {
        Packing::Plain | Packing::Words { .. } => copy_decoded_from_values::<S, R>(this, src, sw),
        Packing::Packed { field: _ } => {
            copy_decoded_from_words::<S, R>(this, src, comptime!(packing.physical(sw)))
        }
    }
}

/// [`copy_decoded`] over the source's values as it serves them, `sw` a load.
#[cube]
fn copy_decoded_from_values<S: Numeric, R: Numeric>(
    this: &mut Tile,
    src: &Tile,
    #[comptime] sw: usize,
) {
    let size!(SW) = sw;
    copy_decoded::<S, R, R, SW>(this, src, src.nd_packed::<R, SW>(comptime!(Guard::Checked)));
}

/// [`copy_decoded`] over the source's words as stored, `wp` a load.
#[cube]
fn copy_decoded_from_words<S: Numeric, R: Numeric>(
    this: &mut Tile,
    src: &Tile,
    #[comptime] wp: usize,
) {
    let size!(WP) = wp;
    copy_decoded::<S, R, u32, WP>(this, src, src.nd_words::<WP>(comptime!(Guard::Checked)));
}

/// The copy, over `stored`: the source's loads as its buffer holds them, cyclically across
/// the units that fill this tile.
#[cube]
fn copy_decoded<O: Numeric, S: Numeric, I: Numeric, WP: Size>(
    this: &mut Tile,
    src: &Tile,
    stored: Masked<'_, Vector<I, WP>, CoordsDyn>,
) {
    let (load, lands) = (src.vector_tile(), this.vector_tile());
    let vw = comptime!(lands.values());
    let size!(VW) = vw;
    let space = comptime!(src.placement().space.clone());
    let dst = comptime!(this.placement().space.clone());
    let along = dst.dimension_at(dst.rank() - 1);
    let varies = src.carried_scales().varies_along(comptime!(along));
    comptime!(check_scaled_copy(
        "Tile::dequantize_from",
        &space,
        &dst,
        &load,
        vw,
        varies
    ));
    // A window its holder shares is the holder's units' to fill, as a plain copy's is.
    let holder = comptime!(this.placement().holder());
    let fill = this.copy_level();
    let fill = comptime!(fill.held_by(holder));
    let loads = comptime!(load.as_stated().counts(&space).iter().product::<usize>());
    let mut out = this.nd_mut::<O, VW>();
    // The loads dealt to the units that fill, as a straight fill's lines are.
    for load in Walk::copy(&fill, comptime!(loads).runtime()) {
        decode_load_into::<S, O, I, WP, VW>(
            src,
            &stored,
            &mut out,
            load.coord(COPIED_LINE_DIMENSION) as u32,
            &dst,
            lands.clone(),
        );
    }
}

/// This source's `line`-th load, read out of `stored`, decoded under its table and scales
/// into `out`, a window spanning `dst` written in `lands`.
#[cube]
fn decode_load_into<S: Numeric, O: Numeric, I: Numeric, WP: Size, VW: Size>(
    this: &Tile,
    stored: &Masked<'_, Vector<I, WP>, CoordsDyn>,
    out: &mut MaskedMut<'_, Vector<O, VW>, CoordsDyn>,
    line: u32,
    #[comptime] dst: &Space,
    #[comptime] lands: VectorTile,
) {
    let load = this.vector_tile();
    let (sw, vw) = comptime!((load.values(), lands.values()));
    let stored_as = this.packing();
    let space = comptime!(this.placement().space.clone());
    let mem = this.mem("Tile::dequantize_from");
    let start = load.start(line, &space);
    let held = stored.read(load.index(&start, &space));
    let mode = scaled_decode_mode::<O>(
        comptime!(LoadDecode {
            stored_as,
            loaded: sw,
            line: vw,
        }),
        mem,
        this.carried_scales(),
    );
    let scales = scales_per_load(this, lands.clone());
    let lines_under = comptime!(sw / vw / scales);
    let landed = comptime!(DecodedLanding {
        load: load.clone(),
        space: space.clone(),
        dst: dst.clone(),
        lands: lands.clone(),
        stored_as,
    });
    #[unroll]
    for s in 0..scales {
        let first = line_coords(&start, &load, s * lines_under * vw, &space);
        let decode = match comptime!(mode) {
            ScaledDecodeMode::Ue8m0Bf16 | ScaledDecodeMode::Ue8m0E4m3F16 => {
                ue8m0_decode_checked(this.carried_scales(), &first, &space, mode)
            }
            _ => ScaledDecode::under::<O>(
                this.carried_scales()
                    .at_coords(&first, space.clone(), comptime!(Guard::Checked)),
                mode,
            ),
        };
        write_decoded_lines::<S, O, I, WP, VW>(
            &decode,
            held,
            out,
            &start,
            s * lines_under,
            lines_under,
            &landed,
            mem,
        );
    }
}

/// Reads the innermost `ue8m0` scale byte at `first` (checked) into a [`ScaledDecode`].
#[cube]
fn ue8m0_decode_checked(
    scales: &Factor,
    first: &Coords<u32>,
    #[comptime] space: &Space,
    #[comptime] mode: ScaledDecodeMode,
) -> ScaledDecode {
    let inner = scales.innermost_scale();
    let own = inner.scale_coords(first, space);
    let word = inner.scale_word_at(&own, comptime!(Guard::Checked));
    ScaledDecode::under_ue8m0(inner.scale_byte_in_word(word, &own), mode)
}

/// Scales a load of these values lands its lines, as `lands` holds them, under: one for the
/// load where it lies under one, one a destination line otherwise.
#[cube]
fn scales_per_load(this: &Tile, #[comptime] lands: VectorTile) -> comptime_type!(usize) {
    let load = this.vector_tile();
    let space = comptime!(this.placement().space.clone());
    let shared = this.carried_scales().broadcasts_over(&load, space);
    comptime!(if shared {
        1
    } else {
        load.values() / lands.values()
    })
}

/// What a load's decode reads at compile time.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct LoadDecode {
    /// How the load's values are stored.
    pub stored_as: Packing,
    /// Its values.
    pub loaded: usize,
    /// The values of one destination line.
    pub line: usize,
}

impl LoadDecode {
    /// Whether the load's values are `e2m1` codes read from their own bits, not the device's
    /// native conversion, in whole words of the load and of its lines.
    fn holds_e2m1_words(self, facts: crate::tile::packing::decoder::DecodeFacts) -> bool {
        let read_from_bits = matches!(
            self.stored_as,
            Packing::Packed { field } if field.holds_e2m1()
        ) && facts.e2m1_conversion
            != crate::tile::packing::decoder::ConversionSupport::Native;
        read_from_bits
            && self.loaded.is_multiple_of(E2M1_CODES_PER_WORD)
            && self.line.is_multiple_of(E2M1_CODES_PER_WORD)
    }
    /// Whether the load's values are `e4m3` codes placed onto `f16` (emulated `e4m3` with native
    /// `f16`) in whole words of the load and of its lines.
    fn holds_placed_e4m3_words(self, facts: crate::tile::packing::decoder::DecodeFacts) -> bool {
        let placed_e4m3 = matches!(
            self.stored_as,
            Packing::Packed {
                field: crate::operand::packing::Field::Quant(
                    cubecl::quant::scheme::QuantValue::E4M3
                )
            }
        ) && facts.e4m3_conversion
            == crate::tile::packing::decoder::ConversionSupport::Emulated
            && facts.native_f16;
        placed_e4m3
            && self.loaded.is_multiple_of(FP8_PER_WORD)
            && self.line.is_multiple_of(FP8_PER_WORD)
    }
}

/// Which byte-lookup product table 16-bit float decoding uses on the current device.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum ProductTable {
    None,
    /// 16-bit IEEE float (`bf16` or `f16`) byte-lookup tables built via direct native conversion.
    Float16Direct,
    /// `bf16` byte-lookup tables built via the power-of-two exponent-shift fast path for devices
    /// whose `f32 -> bf16` conversion is emulated in software.
    Bf16Shifted,
}

/// How [`ScaledDecode`] turns packed `e2m1` or `e4m3` words into decoded lines under one scale.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum ScaledDecodeMode {
    Generic,
    Fp8Table,
    Float16DirectTable,
    Bf16ShiftedTable,
    Ue8m0Bf16,
    Ue8m0E4m3F16,
}

/// Which [`ScaledDecodeMode`] a load decoding into `O` uses: `Fp8Table` for 8-bit floats,
/// `Float16DirectTable` for 16-bit floats (`bf16` or `f16`) when the device converts `O` and
/// executes `byte_permute` natively, `Bf16ShiftedTable` for `bf16` when the device emulates
/// `bf16` conversion, executes `byte_permute` natively, and supports plane operations under
/// non-uniform control flow, `Ue8m0Bf16` for `bf16` under a single `ue8m0` block scale without a
/// codebook when byte-permute tables are unavailable, `Ue8m0E4m3F16` for emulated `e4m3` placed
/// onto `f16` under a single `ue8m0` block scale when `byte_permute` is native, and `Generic`
/// otherwise.
#[cube]
fn scaled_decode_mode<O: Numeric>(
    #[comptime] load: LoadDecode,
    mem: &Memory,
    scales: &Factor,
) -> comptime_type!(ScaledDecodeMode) {
    let facts = crate::tile::packing::decoder::decode_facts();
    let eligible_words = comptime!(load.holds_e2m1_words(facts) && !mem.codebook().present());
    let eligible_e4m3 = comptime!(load.holds_placed_e4m3_words(facts) && !mem.codebook().present());
    let into_fp8 = is_fp8::<O>();
    let float16_table = float16_product_table::<O>();
    let into_bf16 = is_bf16::<O>();
    let into_f16 = is_f16::<O>();
    let native_byte_permute = byte_permute_native();
    let depth = scales.depth();
    let inner_fp8 = scales.inner_fp8();
    let fetchable = scales.fetches_as_stored();
    let single_ue8m0 = comptime!(depth == 1 && inner_fp8 == Some(Fp8Format::UE8M0) && fetchable);
    comptime!(match (eligible_words, into_fp8, float16_table) {
        (true, true, _) => ScaledDecodeMode::Fp8Table,
        (true, false, ProductTable::Float16Direct) => ScaledDecodeMode::Float16DirectTable,
        (true, false, ProductTable::Bf16Shifted) => ScaledDecodeMode::Bf16ShiftedTable,
        (true, false, ProductTable::None) if into_bf16 && single_ue8m0 => {
            ScaledDecodeMode::Ue8m0Bf16
        }
        _ if eligible_e4m3 && into_f16 && single_ue8m0 && native_byte_permute => {
            ScaledDecodeMode::Ue8m0E4m3F16
        }
        _ => ScaledDecodeMode::Generic,
    })
}

/// The values under one scale as their codes decode: the scale (or raw `ue8m0` byte for
/// [`ScaledDecodeMode::Ue8m0Bf16`]), and, for `e2m1` codes decoded via a product table, the
/// product of every magnitude a code holds with it, which a code's value is looked up in rather
/// than multiplied. Every value is the same whichever way it is made: its product in `f32`,
/// rounded once.
#[derive(CubeType, Clone)]
struct ScaledDecode {
    pub scale: f32,
    /// Raw `ue8m0` exponent byte (`0..=255`) for [`ScaledDecodeMode::Ue8m0Bf16`].
    pub ue8m0: u32,
    /// For FP8: products of codes 0..4 (low) and 4..8 (high), a byte each.
    /// For 16-bit floats (`bf16`/`f16`): low bytes of codes 0..4 (`products_low`) and 4..8
    /// (`products_high`), and high bytes of codes 0..4 (`products_hi_low`) and 4..8
    /// (`products_hi_high`).
    pub products_low: u32,
    pub products_high: u32,
    pub products_hi_low: u32,
    pub products_hi_high: u32,
    #[cube(comptime)]
    pub mode: ScaledDecodeMode,
}

#[cube]
impl ScaledDecode {
    fn under<O: Numeric>(scale: f32, #[comptime] mode: ScaledDecodeMode) -> ScaledDecode {
        let (products_low, products_high, products_hi_low, products_hi_high) = match mode {
            ScaledDecodeMode::Fp8Table => e2m1_fp8_products_scaled_by::<O>(scale),
            ScaledDecodeMode::Float16DirectTable => {
                e2m1_direct_16bit_products_scaled_by::<O>(scale)
            }
            ScaledDecodeMode::Bf16ShiftedTable => e2m1_bf16_products_scaled_by(scale),
            ScaledDecodeMode::Generic
            | ScaledDecodeMode::Ue8m0Bf16
            | ScaledDecodeMode::Ue8m0E4m3F16 => (
                0u32.runtime(),
                0u32.runtime(),
                0u32.runtime(),
                0u32.runtime(),
            ),
        };
        ScaledDecode {
            scale,
            ue8m0: 0u32.runtime(),
            products_low,
            products_high,
            products_hi_low,
            products_hi_high,
            mode,
        }
    }

    fn under_ue8m0(ue8m0: u32, #[comptime] mode: ScaledDecodeMode) -> ScaledDecode {
        ScaledDecode {
            scale: 0.0f32.runtime(),
            ue8m0,
            products_low: 0u32.runtime(),
            products_high: 0u32.runtime(),
            products_hi_low: 0u32.runtime(),
            products_hi_high: 0u32.runtime(),
            mode,
        }
    }

    /// The `VW` values of `held` from `offset` on.
    fn line<S: Numeric, O: Numeric, I: Numeric, WP: Size, VW: Size>(
        &self,
        held: Vector<I, WP>,
        #[comptime] offset: usize,
        mem: &Memory,
        #[comptime] stored_as: Packing,
    ) -> Vector<O, VW> {
        match comptime!(self.mode) {
            ScaledDecodeMode::Fp8Table => self.looked_up_fp8::<O, I, WP, VW>(held, offset),
            ScaledDecodeMode::Float16DirectTable | ScaledDecodeMode::Bf16ShiftedTable => {
                self.looked_up_float16::<O, I, WP, VW>(held, offset)
            }
            ScaledDecodeMode::Generic
            | ScaledDecodeMode::Ue8m0Bf16
            | ScaledDecodeMode::Ue8m0E4m3F16 => {
                decode_line::<S, O, I, WP, VW>(held, offset, mem, stored_as, self.scale)
            }
        }
    }

    /// The `VW` values of `e2m1` codes of `held` from `offset` on, eight a word, as 8-bit floats.
    fn looked_up_fp8<O: Numeric, I: Numeric, WP: Size, VW: Size>(
        &self,
        held: Vector<I, WP>,
        #[comptime] offset: usize,
    ) -> Vector<O, VW> {
        let width = VW::value();
        let size!(VB) = comptime!(width / FP8_PER_WORD);
        let mut bytes = Vector::<u32, VB>::empty();
        #[unroll]
        for w in 0..comptime!(width / E2M1_CODES_PER_WORD) {
            let word = u32::cast_from(held.extract(comptime!(offset / E2M1_CODES_PER_WORD + w)));
            let (low, high) = e2m1_word_looked_up(word, self.products_low, self.products_high);
            bytes.insert(2 * w, low);
            bytes.insert(2 * w + 1, high);
        }
        Vector::<O, VW>::reinterpret(bytes)
    }

    /// The `VW` values of `e2m1` codes of `held` from `offset` on, eight a word, as 16-bit floats
    /// (`bf16` or `f16`).
    fn looked_up_float16<O: Numeric, I: Numeric, WP: Size, VW: Size>(
        &self,
        held: Vector<I, WP>,
        #[comptime] offset: usize,
    ) -> Vector<O, VW> {
        let unpack = Float16WordUnpack::new_Table(
            self.products_low,
            self.products_high,
            self.products_hi_low,
            self.products_hi_high,
        );
        e2m1_float16_line::<O, I, WP, VW>(held, offset, &unpack)
    }
}

/// How an 8-code `e2m1` word is unpacked into four `u32` words of 16-bit floats.
// Expanded only inside `#[cube]` kernels via `Float16WordUnpackExpand`.
#[allow(dead_code)]
#[derive(CubeType, Clone)]
enum Float16WordUnpack {
    /// Byte-lookup product table (`bf16` or `f16`).
    Table {
        products_low: u32,
        products_high: u32,
        products_hi_low: u32,
        products_hi_high: u32,
    },
    /// Native `f16 -> f32` scaling under a fast-range `ue8m0` scale (`2^(ue8m0 - 127 + 14)`).
    Ue8m0Fpu(Vector<f32, Const<2>>),
    /// Integer SWAR under a fast-range `ue8m0` scale (`base_shr6 = (ue8m0 - 1) << 1`).
    Ue8m0Swar(u32),
    /// Bit-exact `u32` fallback for edge `ue8m0` exponents (`0, 1, 240..=255`).
    Ue8m0Exact(u32),
}

#[cube]
fn unpack_e2m1_float16_word(word: u32, unpack: &Float16WordUnpack) -> (u32, u32, u32, u32) {
    match unpack {
        Float16WordUnpack::Table {
            products_low,
            products_high,
            products_hi_low,
            products_hi_high,
        } => e2m1_word_looked_up_float16(
            word,
            *products_low,
            *products_high,
            *products_hi_low,
            *products_hi_high,
        ),
        Float16WordUnpack::Ue8m0Fpu(scale) => e2m1_word_ue8m0_bf16_fpu(word, *scale),
        Float16WordUnpack::Ue8m0Swar(base_shr6) => e2m1_word_ue8m0_bf16(word, *base_shr6),
        Float16WordUnpack::Ue8m0Exact(ue8m0) => e2m1_word_ue8m0_bf16_exact(word, *ue8m0),
    }
}

/// The `VW` `e2m1` codes of `held` from `offset` on, eight a word, unpacked as 16-bit floats
/// according to `unpack`.
#[cube]
fn e2m1_float16_line<O: Numeric, I: Numeric, WP: Size, VW: Size>(
    held: Vector<I, WP>,
    #[comptime] offset: usize,
    unpack: &Float16WordUnpack,
) -> Vector<O, VW> {
    let width = VW::value();
    let size!(VB) = comptime!(width / FLOAT16_PER_WORD_COUNT);
    let mut words = Vector::<u32, VB>::empty();
    #[unroll]
    for w in 0..comptime!(width / E2M1_CODES_PER_WORD) {
        let word = u32::cast_from(held.extract(comptime!(offset / E2M1_CODES_PER_WORD + w)));
        let (w0, w1, w2, w3) = unpack_e2m1_float16_word(word, unpack);
        words.insert(4 * w, w0);
        words.insert(4 * w + 1, w1);
        words.insert(4 * w + 2, w2);
        words.insert(4 * w + 3, w3);
    }
    Vector::<O, VW>::reinterpret(words)
}

/// Writes `decoded` at line offset `offset` from `start` into `out` as `landed` describes.
#[cube]
fn write_landed_line<O: Numeric, VW: Size>(
    out: &mut MaskedMut<'_, Vector<O, VW>, CoordsDyn>,
    start: &Coords<u32>,
    #[comptime] offset: usize,
    #[comptime] landed: &DecodedLanding,
    decoded: Vector<O, VW>,
) {
    let to = landing(
        &line_coords(start, &landed.load, offset, &landed.space),
        &landed.space,
        &landed.dst,
    );
    out.write(landed.lands.index(&to, &landed.dst), decoded);
}

#[cube]
fn write_e2m1_float16_lines<O: Numeric, I: Numeric, WP: Size, VW: Size>(
    unpack: Float16WordUnpack,
    held: Vector<I, WP>,
    out: &mut MaskedMut<'_, Vector<O, VW>, CoordsDyn>,
    start: &Coords<u32>,
    #[comptime] first: usize,
    #[comptime] count: usize,
    #[comptime] landed: &DecodedLanding,
) {
    let vw = VW::value();
    #[unroll]
    for c in 0..count {
        let offset = comptime!((first + c) * vw);
        let decoded = e2m1_float16_line::<O, I, WP, VW>(held, offset, &unpack);
        write_landed_line(out, start, offset, landed, decoded);
    }
}

fn ue8m0_bf16_fast_max(native_f16: bool) -> u32 {
    if native_f16 {
        UE8M0_BF16_FPU_MAX
    } else {
        UE8M0_BF16_FAST_MAX
    }
}

#[cube]
fn ue8m0_bf16_is_fast(ue8m0: u32, #[comptime] native_f16: bool) -> bool {
    let fast_max = comptime!(ue8m0_bf16_fast_max(native_f16));
    // Unsigned wrapping range check (`u32` wraps mod 2^32): avoids a short-circuit branch and
    // stack bool slot before the plane-uniform check.
    let in_fast_range = (ue8m0 - UE8M0_BF16_FAST_MIN) <= comptime!(fast_max - UE8M0_BF16_FAST_MIN);
    let plane_uniform = plane_all_non_uniform_supported();
    if comptime!(plane_uniform) {
        plane_all(in_fast_range)
    } else {
        in_fast_range
    }
}

#[cube]
fn write_ue8m0_bf16_fast_lines<O: Numeric, I: Numeric, WP: Size, VW: Size>(
    ue8m0: u32,
    held: Vector<I, WP>,
    out: &mut MaskedMut<'_, Vector<O, VW>, CoordsDyn>,
    start: &Coords<u32>,
    #[comptime] first: usize,
    #[comptime] count: usize,
    #[comptime] landed: &DecodedLanding,
    #[comptime] native_f16: bool,
) {
    let unpack = if native_f16 {
        Float16WordUnpack::new_Ue8m0Fpu(Vector::<f32, Const<2>>::cast_from(f32::reinterpret(
            (ue8m0 + 14u32) << 23u32,
        )))
    } else {
        Float16WordUnpack::new_Ue8m0Swar((ue8m0 - 1u32) << 1u32)
    };
    write_e2m1_float16_lines::<O, I, WP, VW>(unpack, held, out, start, first, count, landed);
}

#[cube]
fn write_ue8m0_bf16_lines<O: Numeric, I: Numeric, WP: Size, VW: Size>(
    ue8m0: u32,
    held: Vector<I, WP>,
    out: &mut MaskedMut<'_, Vector<O, VW>, CoordsDyn>,
    start: &Coords<u32>,
    #[comptime] first: usize,
    #[comptime] count: usize,
    #[comptime] landed: &DecodedLanding,
) {
    let facts = crate::tile::packing::decoder::decode_facts();
    let native_f16 = comptime!(facts.native_f16);
    if ue8m0_bf16_is_fast(ue8m0, native_f16) {
        write_ue8m0_bf16_fast_lines::<O, I, WP, VW>(
            ue8m0, held, out, start, first, count, landed, native_f16,
        );
    } else {
        write_e2m1_float16_lines::<O, I, WP, VW>(
            Float16WordUnpack::new_Ue8m0Exact(ue8m0),
            held,
            out,
            start,
            first,
            count,
            landed,
        );
    }
}

#[cube]
fn write_general_lines<S: Numeric, O: Numeric, I: Numeric, WP: Size, VW: Size>(
    decode: &ScaledDecode,
    held: Vector<I, WP>,
    out: &mut MaskedMut<'_, Vector<O, VW>, CoordsDyn>,
    start: &Coords<u32>,
    #[comptime] first: usize,
    #[comptime] count: usize,
    #[comptime] landed: &DecodedLanding,
    mem: &Memory,
) {
    let vw = VW::value();
    #[unroll]
    for c in 0..count {
        let offset = comptime!((first + c) * vw);
        let decoded = decode.line::<S, O, I, WP, VW>(held, offset, mem, landed.stored_as);
        write_landed_line(out, start, offset, landed, decoded);
    }
}

/// Decode the `count` destination lines of `held` from its `first`-th on into `out`, `held`
/// being the load `landed` reads starting at `start`, and `out` the window it lands in.
#[cube]
fn write_decoded_lines<S: Numeric, O: Numeric, I: Numeric, WP: Size, VW: Size>(
    decode: &ScaledDecode,
    held: Vector<I, WP>,
    out: &mut MaskedMut<'_, Vector<O, VW>, CoordsDyn>,
    start: &Coords<u32>,
    #[comptime] first: usize,
    #[comptime] count: usize,
    #[comptime] landed: &DecodedLanding,
    mem: &Memory,
) {
    match comptime!(decode.mode) {
        ScaledDecodeMode::Ue8m0Bf16 => {
            write_ue8m0_bf16_lines::<O, I, WP, VW>(
                decode.ue8m0,
                held,
                out,
                start,
                first,
                count,
                landed,
            );
        }
        ScaledDecodeMode::Ue8m0E4m3F16 => {
            write_ue8m0_e4m3_f16_lines::<S, O, I, WP, VW>(
                decode.ue8m0,
                held,
                out,
                start,
                first,
                count,
                landed,
                mem,
            );
        }
        _ => write_general_lines::<S, O, I, WP, VW>(
            decode, held, out, start, first, count, landed, mem,
        ),
    }
}

/// The decoding copy split around a contraction, as the straight transport's register prefetch
/// splits a plain one ([`Stages::prefetched`]): each unit reads its loads of the packed source and
/// the scale of every line they land in into registers before the contraction, and decodes and
/// writes them into the stage after it.
#[cube]
pub fn decoded_fetch_turns(this: &Tile, src: &Tile) -> comptime_type!(Option<usize>) {
    let packing = src.packing();
    let delivery = src.delivery();
    let (load, lands) = (src.vector_tile(), this.vector_tile());
    let holder = comptime!(this.placement().holder());
    let fill = this.copy_level();
    let stage = comptime!(this.placement().space.clone());
    // The fetch holds each block scale as stored, so the block scales are held a word each or
    // packed in words, and are the only level of scales that varies within a region.
    let as_stored = src.carried_scales().fetches_as_stored();
    comptime!({
        // Counted off the stage: the walk asks before it windows the source to a region.
        let cells = stage.cells();
        let loads = cells / load.values();
        let fetchable = matches!(packing, Packing::Packed { .. })
            && as_stored
            && delivery.route() == Route::Registers
            && cells.is_multiple_of(load.values())
            && load.values().is_multiple_of(lands.values());
        if fetchable {
            fill.held_by(holder).copy_turns(loads)
        } else {
            None
        }
    })
}

#[cube]
pub fn decoded_fetched_registers(this: &Tile, src: &Tile) -> comptime_type!(Option<usize>) {
    let turns = this.decoded_fetch_turns(src);
    let packing = src.packing();
    let load = src.vector_tile();
    let per_load = this.decoded_scales_per_load(src);
    comptime!(turns.map(|turns| {
        let bits = match packing {
            Packing::Packed { field } => field.size_bits(),
            Packing::Plain | Packing::Words { .. } => {
                unreachable!("Tile::decoded_fetched_registers: a decoding fetch is packed")
            }
        };
        crate::stage::transport::decoded_registers(
            turns,
            load.values(),
            bits,
            load.values() / per_load,
        )
    }))
}

#[cube]
pub fn decoded_fetch_width(_this: &Tile, src: &Tile) -> comptime_type!(usize) {
    let packing = src.packing();
    let load = src.vector_tile();
    comptime!(packing.physical(load.values()))
}

#[cube]
pub fn decoded_scales_per_load(this: &Tile, src: &Tile) -> comptime_type!(usize) {
    let lands = this.vector_tile();
    scales_per_load(src, comptime!(lands.clone()))
}

#[cube]
pub fn fetch_decoded_from<I: Numeric, WP: Size>(
    this: &Tile,
    src: &Tile,
    raw: &mut Array<Vector<I, WP>>,
    scales: &mut Array<u32>,
) {
    let (load, lands) = (src.vector_tile(), this.vector_tile());
    let (sw, vw) = comptime!((load.values(), lands.values()));
    let per_load = this.decoded_scales_per_load(src);
    let space = comptime!(src.placement().space.clone());
    let dst = comptime!(this.placement().space.clone());
    let along = dst.dimension_at(dst.rank() - 1);
    let varies = src.carried_scales().varies_along(comptime!(along));
    comptime!(check_scaled_copy(
        "Tile::fetch_decoded_from",
        &space,
        &dst,
        &load,
        vw,
        varies
    ));
    let inner = src.carried_scales().innermost_scale();
    let turns = this.decoded_fetch_turns(src);
    let turns = comptime!(turns.expect(
        "Tile::fetch_decoded_from: a decoding fill fetched into registers should have a known \
         share"
    ));
    let holder = comptime!(this.placement().holder());
    let fill = this.copy_level();
    let fill = comptime!(fill.held_by(holder));
    let loads = comptime!(load.as_stated().counts(&space).iter().product::<usize>());
    comptime!(assert_eq!(
        loads * sw,
        dst.cells(),
        "Tile::fetch_decoded_from: the region's loads cover the stage"
    ));
    let lines = Walk::copy(&fill, comptime!(loads).runtime());
    let stored = src.nd_words_as::<I, WP>(comptime!(Guard::Checked));
    // Each turn's load is held in a register of its own, so every turn is written out.
    #[unroll]
    for t in 0..turns {
        if lines.takes_turn(t) {
            fetch_decoded_turn::<I, WP>(
                &stored, &inner, &lines, raw, scales, t, &load, &space, per_load,
            );
        }
    }
}

/// [`fetch_decoded_from`]'s turn `t` over `lines`: read its load of `stored` into `raw`, and
/// the word of each of the load's `per_load` scales, kept by `inner`, into `scales`.
#[cube]
fn fetch_decoded_turn<I: Numeric, WP: Size>(
    stored: &Masked<'_, Vector<I, WP>, CoordsDyn>,
    inner: &Tile,
    lines: &Walk,
    raw: &mut Array<Vector<I, WP>>,
    scales: &mut Array<u32>,
    #[comptime] t: usize,
    #[comptime] load: &VectorTile,
    #[comptime] space: &Space,
    #[comptime] per_load: usize,
) {
    let sw = load.values();
    let line = lines.region(t).coord(COPIED_LINE_DIMENSION) as u32;
    let start = load.start(line, space);
    raw[t] = stored.read(load.index(&start, space));
    #[unroll]
    for c in 0..per_load {
        let offset = c * sw / per_load;
        let at = line_coords(&start, load, offset, space);
        // The scale's word as stored, nothing computed on it: a wait for the load
        // here would be a wait for every load issued before it.
        let own = inner.scale_coords(&at, space);
        scales[t * per_load + c] = inner.scale_word_at(&own, comptime!(Guard::Checked));
    }
}

#[cube]
pub fn store_decoded<I: Numeric, WP: Size>(
    this: &mut Tile,
    src: &Tile,
    raw: &Array<Vector<I, WP>>,
    scales: &Array<u32>,
) {
    let define!(Served) = this.element();
    let define!(Source) = src.read_element();
    let lands = this.vector_tile();
    let size!(VW) = comptime!(lands.values());
    store_decoded_lines::<Source, Served, I, WP, VW>(this, src, raw, scales);
}

/// [`store_decoded`](Tile::store_decoded), its lines `VW` wide, its source's values read as
/// `S` and written as `O`.
#[cube]
fn store_decoded_lines<S: Numeric, O: Numeric, I: Numeric, WP: Size, VW: Size>(
    this: &mut Tile,
    src: &Tile,
    raw: &Array<Vector<I, WP>>,
    scales: &Array<u32>,
) {
    let (load, lands) = (src.vector_tile(), this.vector_tile());
    let (sw, vw) = comptime!((load.values(), lands.values()));
    let per_load = this.decoded_scales_per_load(src);
    let space = comptime!(src.placement().space.clone());
    let dst = comptime!(this.placement().space.clone());
    let stored_as = src.packing();
    // Every scale outside the block scales, one value a region, as `Factor::at_coords`
    // multiplies them in after the innermost.
    let inner = src.carried_scales().innermost_scale();
    let coarse = src.carried_scales().coarse();
    let turns = this.decoded_fetch_turns(src);
    let turns = comptime!(turns.expect(
        "Tile::store_decoded: a decoding fill fetched into registers should have a known share"
    ));
    let holder = comptime!(this.placement().holder());
    let fill = this.copy_level();
    let fill = comptime!(fill.held_by(holder));
    let loads = comptime!(load.as_stated().counts(&space).iter().product::<usize>());
    let lines = Walk::copy(&fill, comptime!(loads).runtime());
    let mem = src.mem("Tile::store_decoded");
    let mode = scaled_decode_mode::<O>(
        comptime!(LoadDecode {
            stored_as,
            loaded: sw,
            line: vw,
        }),
        mem,
        src.carried_scales(),
    );
    let mut out = this.nd_mut::<O, VW>();
    let landed = comptime!(DecodedLanding {
        load: load.clone(),
        space: space.clone(),
        dst: dst.clone(),
        lands: lands.clone(),
        stored_as,
    });
    #[unroll]
    for t in 0..turns {
        if lines.takes_turn(t) {
            store_decoded_turn::<S, O, I, WP, VW>(
                raw, scales, &mut out, &inner, &lines, coarse, mode, mem, t, &landed, per_load,
            );
        }
    }
}

/// [`store_decoded_lines`]'s turn `t` over `lines`: decode the load `raw` holds under the scales
/// `inner` keeps, their words in `scales`, `per_load` a load, each times `coarse`, into `out`,
/// where `landed` lands it.
#[cube]
fn store_decoded_turn<S: Numeric, O: Numeric, I: Numeric, WP: Size, VW: Size>(
    raw: &Array<Vector<I, WP>>,
    scales: &Array<u32>,
    out: &mut MaskedMut<'_, Vector<O, VW>, CoordsDyn>,
    inner: &Tile,
    lines: &Walk,
    coarse: f32,
    #[comptime] mode: ScaledDecodeMode,
    mem: &Memory,
    #[comptime] t: usize,
    #[comptime] landed: &DecodedLanding,
    #[comptime] per_load: usize,
) {
    let (sw, vw) = comptime!((landed.load.values(), landed.lands.values()));
    let line = lines.region(t).coord(COPIED_LINE_DIMENSION) as u32;
    let start = landed.load.start(line, &landed.space);
    let held = raw[t];
    #[unroll]
    for s in 0..per_load {
        let lines_under = sw / vw / per_load;
        let own = inner.scale_coords(
            &line_coords(&start, &landed.load, s * lines_under * vw, &landed.space),
            &landed.space,
        );
        let word = scales[t * per_load + s];
        let decode = match mode {
            ScaledDecodeMode::Ue8m0Bf16 | ScaledDecodeMode::Ue8m0E4m3F16 => {
                ScaledDecode::under_ue8m0(inner.scale_byte_in_word(word, &own), mode)
            }
            _ => ScaledDecode::under::<O>(inner.scale_in_word::<f32>(word, &own) * coarse, mode),
        };
        write_decoded_lines::<S, O, I, WP, VW>(
            &decode,
            held,
            out,
            &start,
            s * lines_under,
            lines_under,
            landed,
            mem,
        );
    }
}

/// `at`, a value's coordinates over `space`, over the dimensions `dst` has.
#[cube]
fn landing(at: &Coords<u32>, #[comptime] space: &Space, #[comptime] dst: &Space) -> Coords<u32> {
    let mut to = Coords::<u32>::new();
    #[unroll]
    for p in 0..space.rank() {
        if dst.contains(space.dimension_at(p)) {
            to.push(at.at(p));
        }
    }
    to
}

/// The coordinates over `space` of the value `offset` into the load starting at `start`.
#[cube]
fn line_coords(
    start: &Coords<u32>,
    #[comptime] load: &VectorTile,
    #[comptime] offset: usize,
    #[comptime] space: &Space,
) -> Coords<u32> {
    let mut at = Coords::<u32>::new();
    #[unroll]
    for p in 0..space.rank() {
        let inner = comptime!(load.as_stated().offset_along(offset, space.dimension_at(p)) as u32);
        at.push(start.at(p) + inner);
    }
    at
}

/// What a copy through scales rests on, `reader` the copy: the packed side spans `src`, read or
/// written in `load`s, and the float side `dst`, written or read `vw` wide. `varies` is whether
/// the scales vary along the float side's innermost dimension.
pub fn check_scaled_copy(
    reader: &str,
    src: &Space,
    dst: &Space,
    load: &VectorTile,
    vw: usize,
    varies: bool,
) {
    assert!(
        src.dimensions().all(|dimension| !src.is_dynamic(dimension)),
        "{reader}: a copy through scales walks the packed window through its own dimensions, which \
         needs their extents at expansion; this window spans a dynamic dimension. Copy a region a \
         level cuts to (a stage, a leaf) rather than the whole dynamic tile"
    );
    assert!(
        src.shape().narrows_to(dst.shape()),
        "{reader}: a copy through scales takes the box it gives, and {src:?} does not narrow to \
         {dst:?} by dropping one-wide dimensions"
    );
    // A float line is `vw` consecutive values along its innermost dimension, so it sits inside one
    // load only where that is the load's finest dimension and its extent there holds whole lines.
    let along = dst.dimension_at(dst.rank() - 1);
    let &(finest, run) = load
        .extents()
        .first()
        .expect("a load should hold at least one value");
    assert!(
        vw == 1 || (finest == along && run.is_multiple_of(vw)),
        "{reader}: a copy through scales takes each float line out of one load, and a {vw}-wide \
         line along {along:?} does not sit inside a load of {:?}",
        load.extents()
    );
    // One scale a float line, at its first value.
    assert!(
        vw == 1 || !varies,
        "{reader}: a float line runs {vw} values along {along:?}, which the scales vary along, so \
         one line lies under several scales; take the float side one value a line, or omit \
         {along:?} from the scales"
    );
}

/// The `VW` values of `held` from `offset` on, each looked up in its table where it has one, under
/// `scale`, as a stage takes them ([`DecodeSite::Stage`]).
#[cube]
fn decode_line<S: Numeric, O: Numeric, I: Numeric, WP: Size, VW: Size>(
    held: Vector<I, WP>,
    #[comptime] offset: usize,
    mem: &Memory,
    #[comptime] stored_as: Packing,
    scale: f32,
) -> Vector<O, VW> {
    let decoder = Decoder::new(stored_as, comptime!(DecodeSite::Stage));
    let values = decoder.decode::<S, I, WP, VW>(held, offset);
    decoder.scaled::<S, O, VW>(mem.codebook().entries(values), scale)
}

/// `e2m1` codes a packed word holds.
const E2M1_CODES_PER_WORD: usize = 8;
/// Values of an 8-bit float a word holds.
const FP8_PER_WORD: usize = 4;
/// Values of a 16-bit float a word holds.
const FLOAT16_PER_WORD_COUNT: usize = 2;
/// The magnitude of each `e2m1` code of a word, its sign, and the codes a byte apart they lie in.
const CODE_MAGNITUDES: u32 = 0x0707_0707;
const CODE_SIGNS: u32 = 0x0808_0808;
const CODE_BITS: u32 = 4;
/// Which of two words' bytes make the first and the second half of them interleaved.
const INTERLEAVED_LOW: u32 = 0x0501_0400;
const INTERLEAVED_HIGH: u32 = 0x0703_0602;
/// Select the low bytes or high bytes of four 16-bit values held in two `u32` words.
const LOW_BYTES_OF_HALVES: u32 = 0x0604_0200;
const HIGH_BYTES_OF_HALVES: u32 = 0x0705_0301;

/// The products of the eight magnitudes of an `e2m1` code with `scale`, as `O`, 8 bits each: those
/// of codes 0 to 3 in the first word, 4 to 7 in the second.
#[cube(harness)]
fn e2m1_products_scaled_by<O: Numeric>(scale: f32) -> (u32, u32) {
    (
        e2m1_products_from::<O>(scale, 0usize),
        e2m1_products_from::<O>(scale, FP8_PER_WORD),
    )
}

/// [`e2m1_products_scaled_by`] of the four codes from `first` on.
#[cube]
fn e2m1_products_from<O: Numeric>(scale: f32, #[comptime] first: usize) -> u32 {
    let size!(W) = FP8_PER_WORD;
    let mut magnitudes = Vector::<f32, W>::empty();
    #[unroll]
    for code in 0..FP8_PER_WORD {
        let magnitude = comptime!(e2m1::from_bits((first + code) as u8).to_f32());
        magnitudes.insert(code, magnitude.runtime());
    }
    let products = Vector::<O, W>::cast_from(magnitudes * Vector::cast_from(scale));
    Vector::<u32, Const<1>>::reinterpret(products).extract(0usize)
}

/// The eight `e2m1` codes of `word`, the low nibble first, each as the byte that its magnitude's
/// product is, `products_low`'s for 0 to 3 and `products_high`'s for 4 to 7, under the code's sign:
/// codes 0 to 3 in the first word and 4 to 7 in the second.
#[cube(harness)]
fn e2m1_word_looked_up(word: u32, products_low: u32, products_high: u32) -> (u32, u32) {
    let (low, high) = (products_low, products_high);
    let odd = word >> CODE_BITS;
    // The even codes' bytes and the odd ones', each with its sign flipped into the byte's top bit.
    let even_bytes =
        byte_permute(low, high, word & CODE_MAGNITUDES) ^ ((word & CODE_SIGNS) << CODE_BITS);
    let odd_bytes =
        byte_permute(low, high, odd & CODE_MAGNITUDES) ^ ((odd & CODE_SIGNS) << CODE_BITS);
    (
        byte_permute(even_bytes, odd_bytes, INTERLEAVED_LOW.runtime()),
        byte_permute(even_bytes, odd_bytes, INTERLEAVED_HIGH.runtime()),
    )
}

/// The two FP8 product-table words of [`e2m1_products_scaled_by`], padded to the four-word layout
/// shared with 16-bit float tables.
#[cube]
fn e2m1_fp8_products_scaled_by<O: Numeric>(scale: f32) -> (u32, u32, u32, u32) {
    let (low, high) = e2m1_products_scaled_by::<O>(scale);
    (low, high, 0u32.runtime(), 0u32.runtime())
}

/// IEEE-754 `f32` exponent mask, magnitude mask, and safe normal exponent range (`[3, 250]`) whose
/// `e2m1` multiples (`0.5` through `6.0`) remain normal `bf16` values without overflow or underflow.
const F32_EXP_MASK: u32 = 0x7f80_0000;
const F32_ABS_MASK: u32 = 0x7fff_ffff;
const F32_SAFE_BF16_EXP_MIN: u32 = 0x0180_0000;
const F32_SAFE_BF16_EXP_MAX: u32 = 0x7d00_0000;
/// Bit masks and exponent increment for packed `bf16` pairs in a `u32`.
const BF16_LOW_HALF_MASK: u32 = 0xffff;
const BF16_HIGH_HALF_MASK: u32 = 0xffff_0000;
const BF16_SIGN_MASK: u32 = 0x8000;
const BF16_EXP_STEP: u32 = 0x0080;
const BF16_ZERO_STEP: u32 = 0x0000;
/// Exact normal `ue8m0` exponent range (`[2, 252]`) for which every `e2m1` magnitude (`0.5..=6.0`)
/// scaled by `2^(ue8m0 - 127)` stays a normal finite `bf16` without subnormals, overflow, or NaN.
/// Upper bound for `ue8m0` on the `f16`-to-`f32` FPU fast path: `(ue8m0 + 14) <= 253` keeps the
/// lifted power-of-two factor `2^(ue8m0 - 127 + 14)` and every `e2m1` product (`<= 6 * 2^(ue8m0 - 127)`)
/// normal and finite in `f32`, with bits `0..16` identically zero so the top 16 bits are exact `bf16`.
const UE8M0_BF16_FPU_MAX: u32 = 239;
const UE8M0_BF16_FAST_MIN: u32 = 2;
const UE8M0_BF16_FAST_MAX: u32 = 252;
/// SWAR masks for two `e2m1` nibbles positioned at bits `6..=9` and `22..=25` inside a `u32`.
const UE8M0_PAIR_EXP_MASK: u32 = 0x0180_0180;
const UE8M0_PAIR_MANT_MASK: u32 = 0x0040_0040;
const UE8M0_PAIR_SIGN_MASK: u32 = 0x8000_8000;

/// Decode two `e2m1` nibbles positioned at bits `6..=9` and `22..=25` of `sh` into two `bf16` bit
/// patterns in the low and high 16-bit lanes, scaled by `2^(ue8m0 - 127)` via
/// `base_shr6 = (ue8m0 - 1) << 1` for `ue8m0 in 2..=252`.
///
/// Every non-zero `e2m1` code maps to `((ue8m0 - 1) << 7) + adj`, where `adj` is `0` for `0.5`
/// (`e = 0, m = 1`) and `(e | m)` (already shifted left by 6 in `sh`) for `1.0..=6.0` (`e != 0`).
/// Since `nz` is `0x0040` iff non-zero and `base_shr6 <= 502`, `nz * base_shr6 + adj <= 0x7F40`,
/// leaving zero carry into the sign bit or between the two 16-bit lanes.
#[cube]
fn unpack_e2m1_pair_ue8m0_bf16(sh: u32, base_shr6: u32) -> u32 {
    let e = sh & UE8M0_PAIR_EXP_MASK;
    let m = sh & UE8M0_PAIR_MANT_MASK;
    let has_exp = ((e + UE8M0_PAIR_EXP_MASK) >> 3u32) & UE8M0_PAIR_MANT_MASK;
    let nz = m | has_exp;
    let adj = e | (m & has_exp);
    let mag = nz * base_shr6 + adj;
    let sign = (sh << 6u32) & UE8M0_PAIR_SIGN_MASK;
    mag | sign
}

/// The eight `e2m1` codes of `word`, low nibble first, unpacked directly into eight `bf16` values
/// packed across four `u32` words (`[c0,c1]`, `[c2,c3]`, `[c4,c5]`, `[c6,c7]`) under
/// `base_shr6 = (ue8m0 - 1) << 1` (`ue8m0 in 2..=252`). Pure integer SWAR: no `f16`/`f32`/`bf16`
/// casts, no floating-point multiplies, and no `byte_permute`.
#[cube(harness)]
fn e2m1_word_ue8m0_bf16(word: u32, base_shr6: u32) -> (u32, u32, u32, u32) {
    let p04 = unpack_e2m1_pair_ue8m0_bf16(word << 6u32, base_shr6);
    let p15 = unpack_e2m1_pair_ue8m0_bf16(word << 2u32, base_shr6);
    let p26 = unpack_e2m1_pair_ue8m0_bf16(word >> 2u32, base_shr6);
    let p37 = unpack_e2m1_pair_ue8m0_bf16(word >> 6u32, base_shr6);
    (
        (p04 & BF16_LOW_HALF_MASK) | (p15 << 16u32),
        (p26 & BF16_LOW_HALF_MASK) | (p37 << 16u32),
        (p04 >> 16u32) | (p15 & BF16_HIGH_HALF_MASK),
        (p26 >> 16u32) | (p37 & BF16_HIGH_HALF_MASK),
    )
}

/// Widen two `e2m1` codes placed in `half_2` (`2^-14` scaled) to `f32`, multiply by the exact
/// lifted power-of-two `scale = 2^(ue8m0 - 127 + 14)`, and return the resulting `f32` bit words.
#[cube]
fn e2m1_pair_to_scaled_f32_bits(
    h_bits: u32,
    scale: Vector<f32, Const<2>>,
) -> Vector<u32, Const<2>> {
    let h = Vector::<f16, Const<2>>::reinterpret(h_bits);
    let f = Vector::<f32, Const<2>>::cast_from(h) * scale;
    Vector::<u32, Const<2>>::reinterpret(f)
}

/// The eight `e2m1` codes of `word`, low nibble first, unpacked directly into eight `bf16` values
/// packed across four `u32` words (`[c0,c1]`, `[c2,c3]`, `[c4,c5]`, `[c6,c7]`) under
/// `scale = 2^(ue8m0 - 127 + 14)` (`ue8m0 in 2..=239`). Uses native `f16 -> f32` widening and
/// `f32` multiply on the FPU pipe, then packs the exact top 16 bits (`(u_lo >> 16) | u_hi`, zero
/// rounding and zero masking since every scaled `e2m1` value has zero low 16 bits in `f32`).
#[cube]
fn e2m1_word_ue8m0_bf16_fpu(word: u32, scale: Vector<f32, Const<2>>) -> (u32, u32, u32, u32) {
    let h04 = ((word << 9u32) & 0x0e00_0e00u32) | ((word << 12u32) & 0x8000_8000u32);
    let h15 = ((word << 5u32) & 0x0e00_0e00u32) | ((word << 8u32) & 0x8000_8000u32);
    let h26 = ((word << 1u32) & 0x0e00_0e00u32) | ((word << 4u32) & 0x8000_8000u32);
    let h37 = ((word >> 3u32) & 0x0e00_0e00u32) | (word & 0x8000_8000u32);
    let u04 = e2m1_pair_to_scaled_f32_bits(h04, scale);
    let u15 = e2m1_pair_to_scaled_f32_bits(h15, scale);
    let u26 = e2m1_pair_to_scaled_f32_bits(h26, scale);
    let u37 = e2m1_pair_to_scaled_f32_bits(h37, scale);
    (
        (u04.extract(0usize) >> 16u32) | u15.extract(0usize),
        (u26.extract(0usize) >> 16u32) | u37.extract(0usize),
        (u04.extract(1usize) >> 16u32) | u15.extract(1usize),
        (u26.extract(1usize) >> 16u32) | u37.extract(1usize),
    )
}

/// Branchless bit-exact `bf16` bits for one 4-bit `e2m1` code under any `ue8m0` exponent
/// (`0..=255`), computed purely in `u32` so subnormals (`ue8m0 in {0, 1}`), overflows
/// (`{253, 254}`), and NaN (`255`) remain IEEE-754 bit-exact even on FTZ GPUs with zero CFG
/// branching.
#[cube]
fn e2m1_code_ue8m0_bf16_exact(code: u32, ue8m0: u32) -> u32 {
    let sign = (code & 8u32) << 12u32;
    let mag_code = code & 7u32;
    let e = mag_code >> 1u32;
    let m = mag_code & 1u32;
    let mant_bit = select(e == 0u32, 0u32.runtime(), m);
    // `exp_plus_1 = biased_bf16_exp + 1` in `0..=257` avoids unsigned underflow at `ue8m0 = 0`.
    let exp_plus_1 = ue8m0 + e;
    let normal = ((exp_plus_1 - 1u32) << 7u32) | (mant_bit << 6u32);
    let mag = select(exp_plus_1 >= 256u32, 0x7f80u32.runtime(), normal);
    let mag = select(exp_plus_1 == 1u32, 0x0040u32 | (mant_bit << 5u32), mag);
    let mag = select(exp_plus_1 == 0u32, 0x0020u32.runtime(), mag);
    let mag = select(mag_code == 0u32, 0u32.runtime(), mag);
    select(ue8m0 == 255u32, 0x7fc0u32.runtime(), sign | mag)
}

/// Cold exact fallback for one 8-code `e2m1` word under any `ue8m0` byte (`0..=255`).
/// Uses scalar registers instead of a thread-local array so the compiler never reserves stack
/// slots or extra register pressure for the untaken fallback branch in hot matmul loops.
#[cube]
fn e2m1_word_ue8m0_bf16_exact(word: u32, ue8m0: u32) -> (u32, u32, u32, u32) {
    let mut p0 = 0u32.runtime();
    let mut p1 = 0u32.runtime();
    let mut p2 = 0u32.runtime();
    let mut p3 = 0u32.runtime();
    for idx in 0u32..8u32 {
        let code = (word >> (idx << 2u32)) & 0xfu32;
        let bf = e2m1_code_ue8m0_bf16_exact(code, ue8m0);
        let shifted = select((idx & 1u32) == 0u32, bf, bf << 16u32);
        let pair_idx = idx >> 1u32;
        p0 = select(pair_idx == 0u32, p0 | shifted, p0);
        p1 = select(pair_idx == 1u32, p1 | shifted, p1);
        p2 = select(pair_idx == 2u32, p2 | shifted, p2);
        p3 = select(pair_idx == 3u32, p3 | shifted, p3);
    }
    (p0, p1, p2, p3)
}

/// Harness exercising both the fast path (`f16 -> f32` FPU when native `f16` is available, else
/// integer SWAR) and the exact integer fallback path for one 8-code `e2m1` word.
#[cfg(test)]
#[cube(harness)]
fn e2m1_word_ue8m0_bf16_checked(word: u32, ue8m0: u32) -> (u32, u32, u32, u32) {
    let facts = crate::tile::packing::decoder::decode_facts();
    let native_f16 = comptime!(facts.native_f16);
    let fast_max = comptime!(if native_f16 {
        UE8M0_BF16_FPU_MAX
    } else {
        UE8M0_BF16_FAST_MAX
    });
    let in_fast_range = (ue8m0 - UE8M0_BF16_FAST_MIN) <= comptime!(fast_max - UE8M0_BF16_FAST_MIN);
    let plane_uniform = plane_all_non_uniform_supported();
    let fast = if comptime!(plane_uniform) {
        plane_all(in_fast_range)
    } else {
        in_fast_range
    };
    if fast {
        if comptime!(native_f16) {
            let scale =
                Vector::<f32, Const<2>>::cast_from(f32::reinterpret((ue8m0 + 14u32) << 23u32));
            e2m1_word_ue8m0_bf16_fpu(word, scale)
        } else {
            e2m1_word_ue8m0_bf16(word, (ue8m0 - 1u32) << 1u32)
        }
    } else {
        e2m1_word_ue8m0_bf16_exact(word, ue8m0)
    }
}

/// Normal `ue8m0` exponent range (`[105, 134]`) for which the lifted `f16` power-of-two scale
/// `2^(ue8m0 - 119)` is a normal finite `f16` (`2^-14..=2^15`). Multiplying placed `e4m3` codes
/// (`e4m3 * 2^-8`) by it in `f16` matches `f32` multiply rounded once to `f16` bit-for-bit across
/// all finite `e4m3` values (with `f16` subnormals preserved).
const UE8M0_E4M3_F16_FAST_MIN: u32 = 105;
const UE8M0_E4M3_F16_FAST_MAX: u32 = 134;
/// Offset converting `ue8m0 in 105..=134` to the normal `f16` biased exponent `1..=30`.
const UE8M0_E4M3_F16_BIAS_OFFSET: u32 = 104;
const F16_EXP_SHIFT: u32 = 10;
/// Two `e4m3` bytes spaced 16 bits apart: magnitude and sign masks, and shifts placing them onto
/// two `f16` lanes in one `u32`.
const FP8_PAIR_MAG_MASK: u32 = 0x007f_007f;
const FP8_PAIR_SIGN_MASK: u32 = 0x0080_0080;
const FP8_TO_F16_MAG_SHIFT: u32 = 7;
const FP8_TO_F16_SIGN_SHIFT: u32 = 8;
/// Byte-permute selectors interleaving `[a0, b0]` and `[a1, b1]` from two packed `f16x2` words.
const INTERLEAVE_HALVES_LOW: u32 = 0x0504_0100;
const INTERLEAVE_HALVES_HIGH: u32 = 0x0706_0302;

/// Packed `f16x2` power-of-two factor `[2^(ue8m0 - 119), 2^(ue8m0 - 119)]` for
/// `ue8m0 in 105..=134`.
#[cube]
fn ue8m0_e4m3_f16_scale_h2(ue8m0: u32) -> Vector<f16, Const<2>> {
    let exp_bits = (ue8m0 - UE8M0_E4M3_F16_BIAS_OFFSET) << F16_EXP_SHIFT;
    Vector::<f16, Const<2>>::reinterpret(exp_bits | (exp_bits << 16u32))
}

/// Whether `ue8m0` lies in the normal-scale `f16x2` fast range (`105..=134`), made wave-uniform
/// when supported so the compiler does not if-convert the cold `f32` fallback into the hot loop.
#[cube]
fn ue8m0_e4m3_f16_is_fast(ue8m0: u32) -> bool {
    let in_fast_range = (ue8m0 - UE8M0_E4M3_F16_FAST_MIN)
        <= comptime!(UE8M0_E4M3_F16_FAST_MAX - UE8M0_E4M3_F16_FAST_MIN);
    let plane_uniform = plane_all_non_uniform_supported();
    if comptime!(plane_uniform) {
        plane_all(in_fast_range)
    } else {
        in_fast_range
    }
}

/// Decode four `e4m3` bytes packed in `word` (lowest byte first) into two `u32` words holding
/// packed `f16` pairs (`[c0, c1]`, `[c2, c3]`), scaled by `scale_h2 = [2^(ue8m0 - 119); 2]`.
///
/// Assumes `e4m3` inputs contain no NaN codes (`0x7F`/`0xFF`), `ue8m0 in 105..=134`, and target
/// `f16` arithmetic preserves `f16` subnormals.
#[cube]
fn e4m3_word_ue8m0_f16_h2(word: u32, scale_h2: Vector<f16, Const<2>>) -> (u32, u32) {
    let b02 = ((word & FP8_PAIR_MAG_MASK) << FP8_TO_F16_MAG_SHIFT)
        | ((word & FP8_PAIR_SIGN_MASK) << FP8_TO_F16_SIGN_SHIFT);
    let odd = word >> 8u32;
    let b13 = ((odd & FP8_PAIR_MAG_MASK) << FP8_TO_F16_MAG_SHIFT)
        | ((odd & FP8_PAIR_SIGN_MASK) << FP8_TO_F16_SIGN_SHIFT);
    let p02 =
        Vector::<u32, Const<1>>::reinterpret(Vector::<f16, Const<2>>::reinterpret(b02) * scale_h2)
            .extract(0usize);
    let p13 =
        Vector::<u32, Const<1>>::reinterpret(Vector::<f16, Const<2>>::reinterpret(b13) * scale_h2)
            .extract(0usize);
    (
        byte_permute(p02, p13, INTERLEAVE_HALVES_LOW.runtime()),
        byte_permute(p02, p13, INTERLEAVE_HALVES_HIGH.runtime()),
    )
}

/// Decode `VW` packed `e4m3` codes from `held` starting at `offset` into `Vector<O, VW>` (`O` is
/// `f16`) under `scale_h2 = [2^(ue8m0 - 119); 2]`.
#[cube]
fn e4m3_ue8m0_f16_line<O: Numeric, I: Numeric, WP: Size, VW: Size>(
    held: Vector<I, WP>,
    #[comptime] offset: usize,
    scale_h2: Vector<f16, Const<2>>,
) -> Vector<O, VW> {
    let width = VW::value();
    let size!(VB) = comptime!(width / FLOAT16_PER_WORD_COUNT);
    let mut words = Vector::<u32, VB>::empty();
    #[unroll]
    for w in 0..comptime!(width / FP8_PER_WORD) {
        let word = u32::cast_from(held.extract(comptime!(offset / FP8_PER_WORD + w)));
        let (w0, w1) = e4m3_word_ue8m0_f16_h2(word, scale_h2);
        words.insert(2 * w, w0);
        words.insert(2 * w + 1, w1);
    }
    Vector::<O, VW>::reinterpret(words)
}

/// Decode `count` lines of packed `e4m3` codes under one `ue8m0` scale byte into `f16`, taking
/// the `f16x2` multiply fast path on `[105, 134]` and falling back to the exact `f32` path
/// outside that range.
#[cube]
fn write_ue8m0_e4m3_f16_lines<S: Numeric, O: Numeric, I: Numeric, WP: Size, VW: Size>(
    ue8m0: u32,
    held: Vector<I, WP>,
    out: &mut MaskedMut<'_, Vector<O, VW>, CoordsDyn>,
    start: &Coords<u32>,
    #[comptime] first: usize,
    #[comptime] count: usize,
    #[comptime] landed: &DecodedLanding,
    mem: &Memory,
) {
    if ue8m0_e4m3_f16_is_fast(ue8m0) {
        let scale_h2 = ue8m0_e4m3_f16_scale_h2(ue8m0);
        let vw = VW::value();
        #[unroll]
        for c in 0..count {
            let offset = comptime!((first + c) * vw);
            let decoded = e4m3_ue8m0_f16_line::<O, I, WP, VW>(held, offset, scale_h2);
            write_landed_line(out, start, offset, landed, decoded);
        }
    } else {
        let scale =
            cubecl::post_processing::minifloat::ue8m0_bits_to_f32::<Const<1>>(Vector::new(ue8m0))
                .extract(0usize);
        let decode = ScaledDecode::under::<O>(scale, ScaledDecodeMode::Generic);
        write_general_lines::<S, O, I, WP, VW>(
            &decode, held, out, start, first, count, landed, mem,
        );
    }
}

/// Harness exercising the `f16x2` fast path (`ue8m0 in 105..=134`) and `f32` fallback for one
/// 4-byte `e4m3` word.
#[cfg(test)]
#[cube(harness)]
fn e4m3_word_ue8m0_f16_checked(word: u32, ue8m0: u32) -> (u32, u32) {
    if ue8m0_e4m3_f16_is_fast(ue8m0) {
        e4m3_word_ue8m0_f16_h2(word, ue8m0_e4m3_f16_scale_h2(ue8m0))
    } else {
        let scale =
            cubecl::post_processing::minifloat::ue8m0_bits_to_f32::<Const<1>>(Vector::new(ue8m0))
                .extract(0usize);
        let placed = cubecl::post_processing::minifloat::fp8_words_to_f16_placed::<
            Const<1>,
            Const<4>,
        >(Vector::new(word), Fp8Format::E4M3);
        let scaled = Vector::<f16, Const<4>>::cast_from(
            (Vector::<f32, Const<4>>::cast_from(placed) * Vector::new(256.0f32))
                * Vector::new(scale),
        );
        let words = Vector::<u32, Const<2>>::reinterpret(scaled);
        (words.extract(0usize), words.extract(1usize))
    }
}

/// Pack two `f32` values rounded to 16-bit float `O` into one `u32` (first in low 16 bits, second
/// in high).
#[cube]
fn float16_pair_bits<O: Numeric>(a: f32, b: f32) -> u32 {
    let mut pair = Vector::<f32, Const<2>>::empty();
    pair.insert(0usize, a);
    pair.insert(1usize, b);
    let converted = Vector::<O, Const<2>>::cast_from(pair);
    Vector::<u32, Const<1>>::reinterpret(converted).extract(0usize)
}

/// Direct-conversion 16-bit float (`bf16` or `f16`) product words `([m0,m1], [m2,m3], [m4,m5],
/// [m6,m7])` of the eight `e2m1` magnitudes scaled by `scale`.
#[cube]
fn direct_16bit_product_words<O: Numeric>(scale: f32) -> (u32, u32, u32, u32) {
    (
        float16_pair_bits::<O>(0.0f32 * scale, 0.5f32 * scale),
        float16_pair_bits::<O>(1.0f32 * scale, 1.5f32 * scale),
        float16_pair_bits::<O>(2.0f32 * scale, 3.0f32 * scale),
        float16_pair_bits::<O>(4.0f32 * scale, 6.0f32 * scale),
    )
}

/// Split four packed 16-bit product words `(p01, p23, p45, p67)` into four byte-lookup words
/// `(lo_03, lo_47, hi_03, hi_47)`.
#[cube]
fn split_16bit_product_bytes(p01: u32, p23: u32, p45: u32, p67: u32) -> (u32, u32, u32, u32) {
    let lo_03 = byte_permute(p01, p23, LOW_BYTES_OF_HALVES.runtime());
    let hi_03 = byte_permute(p01, p23, HIGH_BYTES_OF_HALVES.runtime());
    let lo_47 = byte_permute(p45, p67, LOW_BYTES_OF_HALVES.runtime());
    let hi_47 = byte_permute(p45, p67, HIGH_BYTES_OF_HALVES.runtime());
    (lo_03, lo_47, hi_03, hi_47)
}

/// Direct-conversion 16-bit float (`bf16` or `f16`) product words split into byte-lookup tables
/// `(lo_03, lo_47, hi_03, hi_47)`, for devices with native `f32 -> O` conversion.
#[cube(harness)]
fn e2m1_direct_16bit_products_scaled_by<O: Numeric>(scale: f32) -> (u32, u32, u32, u32) {
    let (p01, p23, p45, p67) = direct_16bit_product_words::<O>(scale);
    split_16bit_product_bytes(p01, p23, p45, p67)
}

/// Fast-path `bf16` product words for zero or safe-normal `scale` (`exp in [3, 250]`): converts
/// only `1.0 * scale` and `1.5 * scale`, shifting the `bf16` exponent for the other powers of two.
#[cube]
fn e2m1_bf16_products_shifted(scale: f32, is_zero: bool) -> (u32, u32, u32, u32) {
    let b1_15 = float16_pair_bits::<bf16>(scale, scale * 1.5f32);
    let b1 = b1_15 & BF16_LOW_HALF_MASK;
    let step = select(is_zero, BF16_ZERO_STEP.runtime(), BF16_EXP_STEP.runtime());
    let step_pair = step | (step << 16u32);
    let m0 = b1 & BF16_SIGN_MASK;
    let m1 = b1 - step;
    (
        m0 | (m1 << 16u32),
        b1_15,
        b1_15 + step_pair,
        b1_15 + (step_pair << 1u32),
    )
}

/// The products of the eight magnitudes of an `e2m1` code with `scale`, as `bf16`, split into
/// four byte-lookup words: `(lo_03, lo_47, hi_03, hi_47)`, where `lo_*` hold each `bf16`'s low
/// byte and `hi_*` hold each `bf16`'s high byte.
///
/// For any zero or normal `scale` whose products stay normal (`exp in [3, 250]`), only `1.0 * scale`
/// and `1.5 * scale` are converted from `f32` to `bf16`; the remaining power-of-two multiples
/// (`0.5`, `2.0`, `3.0`, `4.0`, `6.0`) shift the `bf16` exponent directly, which is bit-exact with
/// round-to-nearest-even because scaling by a power of two leaves all mantissa and rounding bits
/// unchanged. Extreme exponents, subnormals, infinities and NaNs fall back to direct conversion.
#[cube(harness)]
fn e2m1_bf16_products_scaled_by(scale: f32) -> (u32, u32, u32, u32) {
    let bits = u32::reinterpret(scale);
    let exp = bits & F32_EXP_MASK;
    let is_zero = (bits & F32_ABS_MASK) == 0u32;
    let exp_in_bounds_low = exp >= F32_SAFE_BF16_EXP_MIN;
    let exp_in_bounds_high = exp <= F32_SAFE_BF16_EXP_MAX;
    let is_safe_normal = exp_in_bounds_low && exp_in_bounds_high;

    // Use a wave-uniform branch so LLVM does not if-convert the 8-element fallback into the
    // hot path (which would execute all 8 software bf16 conversions unconditionally).
    let (p01, p23, p45, p67) = if plane_all(is_zero || is_safe_normal) {
        e2m1_bf16_products_shifted(scale, is_zero)
    } else {
        direct_16bit_product_words::<bf16>(scale)
    };

    split_16bit_product_bytes(p01, p23, p45, p67)
}

/// Look up four byte-spaced `e2m1` codes packed in `codes` from the byte tables
/// `(lo_03, lo_47, hi_03, hi_47)`, flipping each code's sign bit and interleaving into two packed
/// 16-bit float `u32` words.
#[cube]
fn lookup_four_16bit_codes(
    codes: u32,
    lo_03: u32,
    lo_47: u32,
    hi_03: u32,
    hi_47: u32,
) -> (u32, u32) {
    let mag = codes & CODE_MAGNITUDES;
    let sign = (codes & CODE_SIGNS) << CODE_BITS;
    let lo = byte_permute(lo_03, lo_47, mag);
    let hi = byte_permute(hi_03, hi_47, mag) ^ sign;
    (
        byte_permute(lo, hi, INTERLEAVED_LOW.runtime()),
        byte_permute(lo, hi, INTERLEAVED_HIGH.runtime()),
    )
}

/// The eight `e2m1` codes of `word`, low nibble first, looked up as eight 16-bit IEEE float values
/// (`bf16` or `f16`) packed into four `u32` words (`[c0,c1]`, `[c2,c3]`, `[c4,c5]`, `[c6,c7]`)
/// from the byte tables `(lo_03, lo_47, hi_03, hi_47)`, with each code's sign bit flipped.
#[cube(harness)]
fn e2m1_word_looked_up_float16(
    word: u32,
    lo_03: u32,
    lo_47: u32,
    hi_03: u32,
    hi_47: u32,
) -> (u32, u32, u32, u32) {
    let odd = word >> CODE_BITS;
    let low_codes = byte_permute(word, odd, INTERLEAVED_LOW.runtime());
    let high_codes = byte_permute(word, odd, INTERLEAVED_HIGH.runtime());
    let (w0, w1) = lookup_four_16bit_codes(low_codes, lo_03, lo_47, hi_03, hi_47);
    let (w2, w3) = lookup_four_16bit_codes(high_codes, lo_03, lo_47, hi_03, hi_47);
    (w0, w1, w2, w3)
}

/// Whether `O` is an 8-bit float.
#[allow(clippy::extra_unused_type_parameters)] // Read by the expansion.
#[cube]
fn is_fp8<O: Numeric>() -> comptime_type!(bool) {
    intrinsic!(|scope| matches!(
        O::elem_type(scope),
        ElemType::Float(FloatKind::E4M3 | FloatKind::E5M2)
    ))
}

/// Whether `O` is `bf16`.
#[allow(clippy::extra_unused_type_parameters)] // Read by the expansion.
#[cube]
fn is_bf16<O: Numeric>() -> comptime_type!(bool) {
    intrinsic!(|scope| matches!(O::elem_type(scope), ElemType::Float(FloatKind::BF16)))
}

/// Whether `O` is `f16`.
#[allow(clippy::extra_unused_type_parameters)] // Read by the expansion.
#[cube]
fn is_f16<O: Numeric>() -> comptime_type!(bool) {
    intrinsic!(|scope| matches!(O::elem_type(scope), ElemType::Float(FloatKind::F16)))
}

/// Whether `byte_permute` executes natively on the scope's device.
#[cube]
fn byte_permute_native() -> comptime_type!(bool) {
    intrinsic!(|scope| scope
        .state()
        .device_properties
        .as_ref()
        .is_some_and(|device| !device
            .features
            .instruction_is_emulated(EmulatedInstruction::BytePermute)))
}

/// Which 16-bit product table `elem` uses on `device`: `Float16Direct` for `bf16` or `f16` when
/// `elem`'s conversion and `byte_permute` are native, `Bf16Shifted` for `bf16` when `bf16`
/// conversion is emulated and the device executes `byte_permute` natively with plane operations
/// under non-uniform control flow, and `None` otherwise.
fn float16_product_table_for(elem: ElemType, device: Option<&DeviceProperties>) -> ProductTable {
    let is_bf16 = matches!(elem, ElemType::Float(FloatKind::BF16));
    let is_f16 = matches!(elem, ElemType::Float(FloatKind::F16));
    if !is_bf16 && !is_f16 {
        return ProductTable::None;
    }
    let Some(device) = device else {
        return ProductTable::None;
    };
    let features = &device.features;
    if features.instruction_is_emulated(EmulatedInstruction::BytePermute)
        || !features.type_usage(elem).contains(TypeUsage::Conversion)
    {
        return ProductTable::None;
    }
    if !features.conversion_is_emulated(elem) {
        return ProductTable::Float16Direct;
    }
    let can_shift_bf16 = is_bf16
        && features.plane.contains(Plane::Ops)
        && features.plane.contains(Plane::NonUniformControlFlow);
    if can_shift_bf16 {
        ProductTable::Bf16Shifted
    } else {
        ProductTable::None
    }
}

/// Whether the device supports plane operations under non-uniform control flow, allowing a
/// wave-uniform branch so the compiler does not if-convert a slow edge fallback into the hot path.
#[cube]
fn plane_all_non_uniform_supported() -> comptime_type!(bool) {
    intrinsic!(|scope| scope
        .state()
        .device_properties
        .as_ref()
        .is_some_and(|device| {
            device.features.plane.contains(Plane::Ops)
                && device.features.plane.contains(Plane::NonUniformControlFlow)
        }))
}

/// Which 16-bit product table `O` uses on the scope's device ([`float16_product_table_for`]).
#[allow(clippy::extra_unused_type_parameters)] // Read by the expansion.
#[cube]
fn float16_product_table<O: Numeric>() -> comptime_type!(ProductTable) {
    intrinsic!(|scope| {
        float16_product_table_for(
            O::elem_type(scope),
            scope.state().device_properties.as_deref(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kind::Field;
    use cubecl::quant::scheme::QuantValue;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    fn e2m1_load(loaded: usize, line: usize) -> LoadDecode {
        LoadDecode {
            stored_as: Packing::Packed {
                field: Field::Quant(QuantValue::E2M1),
            },
            loaded,
            line,
        }
    }

    #[test]
    fn a_load_of_whole_e2m1_words_holds_them() {
        let emulated = crate::tile::packing::decoder::DecodeFacts {
            e2m1_conversion: crate::tile::packing::decoder::ConversionSupport::Emulated,
            ..Default::default()
        };
        assert!(e2m1_load(16, 8).holds_e2m1_words(Default::default()));
        assert!(e2m1_load(16, 8).holds_e2m1_words(emulated));
    }

    #[test]
    fn native_e2m1_conversion_holds_no_e2m1_words() {
        let native = crate::tile::packing::decoder::DecodeFacts {
            e2m1_conversion: crate::tile::packing::decoder::ConversionSupport::Native,
            ..Default::default()
        };
        assert!(!e2m1_load(16, 8).holds_e2m1_words(native));
    }

    #[test]
    fn a_line_of_part_of_an_e2m1_word_holds_no_whole_words() {
        assert!(!e2m1_load(16, 4).holds_e2m1_words(Default::default()));
    }

    #[test]
    fn a_load_of_part_of_an_e2m1_word_holds_no_whole_words() {
        assert!(!e2m1_load(4, 4).holds_e2m1_words(Default::default()));
    }

    #[test]
    fn plain_values_hold_no_e2m1_words() {
        let plain = LoadDecode {
            stored_as: Packing::Plain,
            ..e2m1_load(16, 8)
        };
        assert!(!plain.holds_e2m1_words(Default::default()));
    }

    /// The sixteen `e2m1` codes of two words, each looked up in bytes that name its magnitude.
    #[test]
    fn every_e2m1_code_is_its_magnitudes_byte_under_its_sign() {
        for (w, word) in [0x76543210u32, 0xFEDCBA98u32].into_iter().enumerate() {
            let (low, high) =
                e2m1_word_looked_up::harness::<TestRuntime>(word, 0x13121110, 0x17161514);
            let got: Vec<u8> = [low, high].iter().flat_map(|b| b.to_le_bytes()).collect();
            let sign = (w as u8) << 7;
            let want: Vec<u8> = (0..8).map(|code| (0x10 + code) | sign).collect();
            assert_eq!(got, want, "word {word:#010x}");
        }
    }

    #[test]
    fn e2m1_lookup_flips_sign_for_negative_scale() {
        // Products already carry the negative scale's sign bit (`0x80`): positive codes stay
        // negative (`0x90..0x97`) and negative codes flip to positive (`0x10..0x17`).
        let (low, high) = (0x9392_9190u32, 0x9796_9594u32);
        let (pos_lo, pos_hi) = e2m1_word_looked_up::harness::<TestRuntime>(0x7654_3210, low, high);
        let (neg_lo, neg_hi) = e2m1_word_looked_up::harness::<TestRuntime>(0xFEDC_BA98, low, high);
        let bytes = |lo: u32, hi: u32| -> Vec<u8> {
            [lo, hi].into_iter().flat_map(u32::to_le_bytes).collect()
        };
        assert_eq!(
            bytes(pos_lo, pos_hi),
            (0u8..8).map(|code| 0x90 + code).collect::<Vec<_>>()
        );
        assert_eq!(
            bytes(neg_lo, neg_hi),
            (0u8..8).map(|code| 0x10 + code).collect::<Vec<_>>()
        );
    }

    /// The sixteen `e2m1` codes of two words, looked up as 16-bit halves whose low and high bytes
    /// name the code's magnitude, with negative codes flipping the high byte's sign bit. Runs on
    /// every backend (pure `u32` + `byte_permute`).
    #[test]
    fn e2m1_float16_word_lookup_matches_magnitudes_and_flips_sign() {
        let lo_03 = 0x1312_1110u32;
        let lo_47 = 0x1716_1514u32;
        let hi_03 = 0x2322_2120u32;
        let hi_47 = 0x2726_2524u32;
        for (w, word) in [0x76543210u32, 0xFEDCBA98u32].into_iter().enumerate() {
            let (w0, w1, w2, w3) = e2m1_word_looked_up_float16::harness::<TestRuntime>(
                word, lo_03, lo_47, hi_03, hi_47,
            );
            let got: Vec<u16> = [w0, w1, w2, w3]
                .into_iter()
                .flat_map(|v| [(v & 0xffff) as u16, (v >> 16) as u16])
                .collect();
            let sign = (w as u16) << 15;
            let want: Vec<u16> = (0u16..8)
                .map(|c| (((0x20 + c) << 8) | (0x10 + c)) ^ sign)
                .collect();
            assert_eq!(got, want, "word {word:#010x}");
        }
    }

    fn bf16_product_table_supported() -> bool {
        let client = cubecl_runtime::test_client();
        let features = &client.properties().features;
        let supported = features
            .type_usage(ElemType::Float(FloatKind::BF16))
            .contains(TypeUsage::Conversion)
            && features.plane.contains(Plane::Ops);
        if !supported {
            eprintln!("skipped: device lacks BF16 conversion or Plane::Ops");
        }
        supported
    }

    fn direct_float16_product_table_supported(kind: FloatKind) -> bool {
        let client = cubecl_runtime::test_client();
        let supported = float16_product_table_for(ElemType::Float(kind), Some(client.properties()))
            == ProductTable::Float16Direct;
        if !supported {
            eprintln!("skipped: device does not use Float16Direct for {kind:?}");
        }
        supported
    }

    fn assert_float16_products_match_f32_rounding(
        scales: &[f32],
        build_table: impl Fn(f32) -> (u32, u32, u32, u32),
        expected_bits: impl Fn(f32) -> Option<u16>,
        is_nan_bits: impl Fn(u16) -> bool,
    ) {
        for &scale in scales {
            let (lo_03, lo_47, hi_03, hi_47) = build_table(scale);
            for (w, word) in [0x76543210u32, 0xFEDCBA98u32].into_iter().enumerate() {
                let (w0, w1, w2, w3) = e2m1_word_looked_up_float16::harness::<TestRuntime>(
                    word, lo_03, lo_47, hi_03, hi_47,
                );
                let got_bits: Vec<u16> = [w0, w1, w2, w3]
                    .into_iter()
                    .flat_map(|v| [(v & 0xffff) as u16, (v >> 16) as u16])
                    .collect();
                for (lane, &bits) in got_bits.iter().enumerate() {
                    let code = ((w * 8) + lane) as u8;
                    let product = e2m1::from_bits(code).to_f32() * scale;
                    match expected_bits(product) {
                        None => assert!(
                            is_nan_bits(bits),
                            "scale={scale} code={code}: expected NaN, got {bits:#06x}"
                        ),
                        Some(want) => assert_eq!(
                            bits, want,
                            "scale={scale} code={code}: got {bits:#06x} != want {want:#06x}"
                        ),
                    }
                }
            }
        }
    }

    fn assert_bf16_products_match_f32_rounding(
        scales: &[f32],
        build_table: impl Fn(f32) -> (u32, u32, u32, u32),
    ) {
        assert_float16_products_match_f32_rounding(
            scales,
            build_table,
            |v| {
                let want = bf16::from_f32(v);
                (!want.is_nan()).then_some(want.to_bits())
            },
            |bits| bf16::from_bits(bits).is_nan(),
        );
    }

    #[test]
    fn e2m1_bf16_products_fast_path_matches_f32_rounding() {
        if !bf16_product_table_supported() {
            return;
        }
        // Zeros, positive/negative rounding normals, and exact safe-normal exponent bounds
        // (`exp = 3`, `exp = 250` with max mantissa carrying on `1.5 * scale`).
        let scales = [
            0.0f32,
            -0.0f32,
            0.12345679f32,
            -core::f32::consts::PI,
            f32::from_bits(0x0180_0000),
            f32::from_bits(0x8180_0000),
            f32::from_bits(0x7d7f_ffff),
            f32::from_bits(0xfd7f_ffff),
        ];
        assert_bf16_products_match_f32_rounding(
            &scales,
            e2m1_bf16_products_scaled_by::harness::<TestRuntime>,
        );
    }

    #[test]
    fn e2m1_bf16_products_fallback_path_matches_f32_rounding() {
        if !bf16_product_table_supported() {
            return;
        }
        // Just outside the fast-path exponent bounds (`exp = 2`, `exp = 251`), subnormal,
        // overflow, infinities, and NaN.
        let scales = [
            f32::from_bits(0x0100_0000),
            f32::from_bits(0x7d80_0000),
            1e-40f32,
            1e38f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        assert_bf16_products_match_f32_rounding(
            &scales,
            e2m1_bf16_products_scaled_by::harness::<TestRuntime>,
        );
    }

    #[test]
    fn e2m1_direct_bf16_products_match_f32_rounding() {
        if !direct_float16_product_table_supported(FloatKind::BF16) {
            return;
        }
        let scales = [
            0.0f32,
            -0.0f32,
            0.12345679f32,
            -core::f32::consts::PI,
            1e-40f32,
            1e38f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        assert_bf16_products_match_f32_rounding(
            &scales,
            e2m1_direct_16bit_products_scaled_by::harness::<TestRuntime, bf16>,
        );
    }

    #[test]
    fn e2m1_direct_f16_products_match_f32_rounding() {
        use half::f16;
        if !direct_float16_product_table_supported(FloatKind::F16) {
            return;
        }
        let scales = [
            0.0f32,
            -0.0f32,
            0.12345679f32,
            -core::f32::consts::PI,
            1e-8f32,
            30000.0f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        assert_float16_products_match_f32_rounding(
            &scales,
            e2m1_direct_16bit_products_scaled_by::harness::<TestRuntime, f16>,
            |v| {
                let want = f16::from_f32(v);
                (!want.is_nan()).then_some(want.to_bits())
            },
            |bits| f16::from_bits(bits).is_nan(),
        );
    }

    fn float16_device(kind: FloatKind) -> DeviceProperties {
        let mut device = crate::test_scope::bare_device();
        device.register_type_usage(ElemType::Float(kind), TypeUsage::Conversion);
        device
    }

    #[test]
    fn float16_product_table_returns_none_for_non_16bit_elements() {
        let mut device = crate::test_scope::bare_device();
        device.register_type_usage(ElemType::Float(FloatKind::F32), TypeUsage::Conversion);
        device.register_type_usage(ElemType::Float(FloatKind::E4M3), TypeUsage::Conversion);
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::F32), Some(&device)),
            ProductTable::None
        );
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::E4M3), Some(&device)),
            ProductTable::None
        );
    }

    #[test]
    fn float16_product_table_returns_none_without_device_properties() {
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::BF16), None),
            ProductTable::None
        );
    }

    #[test]
    fn float16_product_table_returns_none_when_byte_permute_is_emulated() {
        let mut device = float16_device(FloatKind::BF16);
        device.register_emulated_instruction(EmulatedInstruction::BytePermute);
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::BF16), Some(&device)),
            ProductTable::None
        );
    }

    #[test]
    fn float16_product_table_returns_none_without_conversion_support() {
        let device = crate::test_scope::bare_device();
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::BF16), Some(&device)),
            ProductTable::None
        );
    }

    #[test]
    fn float16_product_table_uses_direct_for_native_bf16() {
        let device = float16_device(FloatKind::BF16);
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::BF16), Some(&device)),
            ProductTable::Float16Direct
        );
    }

    #[test]
    fn float16_product_table_uses_direct_for_native_f16() {
        let device = float16_device(FloatKind::F16);
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::F16), Some(&device)),
            ProductTable::Float16Direct
        );
    }

    #[test]
    fn float16_product_table_uses_shifted_for_emulated_bf16_with_plane_ops() {
        let mut device = float16_device(FloatKind::BF16);
        device.register_emulated_conversion(ElemType::Float(FloatKind::BF16));
        device.features.plane.insert(Plane::Ops);
        device.features.plane.insert(Plane::NonUniformControlFlow);
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::BF16), Some(&device)),
            ProductTable::Bf16Shifted
        );
    }

    #[test]
    fn float16_product_table_returns_none_for_emulated_bf16_without_plane_ops() {
        let mut ops_only = float16_device(FloatKind::BF16);
        ops_only.register_emulated_conversion(ElemType::Float(FloatKind::BF16));
        ops_only.features.plane.insert(Plane::Ops);
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::BF16), Some(&ops_only)),
            ProductTable::None
        );

        let mut non_uniform_only = float16_device(FloatKind::BF16);
        non_uniform_only.register_emulated_conversion(ElemType::Float(FloatKind::BF16));
        non_uniform_only
            .features
            .plane
            .insert(Plane::NonUniformControlFlow);
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::BF16), Some(&non_uniform_only)),
            ProductTable::None
        );
    }

    #[test]
    fn float16_product_table_returns_none_for_emulated_f16() {
        let mut device = float16_device(FloatKind::F16);
        device.register_emulated_conversion(ElemType::Float(FloatKind::F16));
        device.features.plane.insert(Plane::Ops);
        device.features.plane.insert(Plane::NonUniformControlFlow);
        assert_eq!(
            float16_product_table_for(ElemType::Float(FloatKind::F16), Some(&device)),
            ProductTable::None
        );
    }

    /// Every `(e2m1, ue8m0)` pair (`16 x 256 = 4096`) decodes bit-identically to
    /// `bf16::from_f32(e2m1.to_f32() * ue8m0.to_f32())` across both the fast integer SWAR path
    /// (`ue8m0 in 2..=252`) and the edge fallback (`0, 1, 253, 254, 255`), including `-0.0` sign
    /// bits, subnormals, overflows to `+-Inf`, and `+-0 * NaN = NaN`.
    #[test]
    fn e2m1_ue8m0_bf16_matches_f32_rounding_for_all_4096_pairs() {
        use cubecl::ue8m0;
        let client = cubecl_runtime::test_client();
        let supported = client
            .properties()
            .features
            .type_usage(ElemType::Float(FloatKind::BF16))
            .contains(cubecl_ir::features::TypeUsage::Conversion);
        if !supported {
            eprintln!("skipped: device lacks BF16 conversion");
            return;
        }
        for scale_bits in 0u32..=255 {
            let scale = ue8m0::from_bits(scale_bits as u8).to_f32();
            for (w, word) in [0x76543210u32, 0xFEDCBA98u32].into_iter().enumerate() {
                let (w0, w1, w2, w3) =
                    e2m1_word_ue8m0_bf16_checked::harness::<TestRuntime>(word, scale_bits);
                let got_bits: Vec<u16> = [w0, w1, w2, w3]
                    .into_iter()
                    .flat_map(|v| [(v & 0xffff) as u16, (v >> 16) as u16])
                    .collect();
                for (lane, &bits) in got_bits.iter().enumerate() {
                    let code = ((w * 8) + lane) as u8;
                    let want = bf16::from_f32(e2m1::from_bits(code).to_f32() * scale);
                    let got = bf16::from_bits(bits);
                    if want.is_nan() {
                        assert!(
                            got.is_nan(),
                            "ue8m0={scale_bits} code={code}: expected NaN, got {got:?} ({bits:#06x})"
                        );
                    } else {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "ue8m0={scale_bits} (scale={scale}) code={code}: got {got} ({:#06x}) != want {want} ({:#06x})",
                            got.to_bits(),
                            want.to_bits(),
                        );
                    }
                }
            }
        }
    }

    /// Exhaustive CPU proof over all `256 x 256 = 65,536` `(e4m3, ue8m0)` pairs:
    /// - Confirms exact IEEE-754 bit identity of `f16(placed) * f16(2^(ue8m0 - 119))` against
    ///   `f16::from_f32(e4m3_to_f32(b) * ue8m0_to_f32(s))` for every finite `e4m3` code (excluding
    ///   NaN codes `0x7F`/`0xFF`, which `fp8_words_to_f16_placed` does not preserve) on
    ///   `ue8m0 in 95..=134` (subnormal + normal `f16` scales) and on our normal-scale fast path
    ///   `ue8m0 in 105..=134`.
    #[test]
    fn e4m3_ue8m0_f16_scaling_is_bit_exact_over_all_65536_pairs() {
        use cubecl::{e4m3, ue8m0};
        use half::f16;

        let place_e4m3 = |b: u8| -> f16 {
            let mag = (u16::from(b & 0x7f)) << FP8_TO_F16_MAG_SHIFT;
            let sign = (u16::from(b & 0x80)) << FP8_TO_F16_SIGN_SHIFT;
            f16::from_bits(mag | sign)
        };

        let mut exact_flags = [false; 256];
        for s in 0u32..=255 {
            let scale_f32 = ue8m0::from_bits(s as u8).to_f32();
            let scale_f16 = f16::from_f32(scale_f32 * 256.0f32);
            let mut all_exact = true;
            for b in 0u8..=255 {
                if (b & 0x7f) == 0x7f {
                    // `e4m3` NaN codes are excluded by `fp8_words_to_f16_placed`'s contract.
                    continue;
                }
                let got = place_e4m3(b) * scale_f16;
                let want = f16::from_f32(e4m3::from_bits(b).to_f32() * scale_f32);
                let ok = if want.is_nan() {
                    got.is_nan()
                } else {
                    got.to_bits() == want.to_bits()
                };
                if !ok {
                    all_exact = false;
                    break;
                }
            }
            exact_flags[s as usize] = all_exact;
            if (UE8M0_E4M3_F16_FAST_MIN..=UE8M0_E4M3_F16_FAST_MAX).contains(&s) {
                let fast_scale_bits = ((s - UE8M0_E4M3_F16_BIAS_OFFSET) << F16_EXP_SHIFT) as u16;
                let fast_scale = f16::from_bits(fast_scale_bits);
                assert!(
                    fast_scale.is_normal(),
                    "ue8m0={s}: fast scale {fast_scale_bits:#06x} must be normal f16"
                );
                assert_eq!(
                    fast_scale.to_bits(),
                    scale_f16.to_bits(),
                    "ue8m0={s}: fast scale bits mismatch"
                );
                assert!(
                    all_exact,
                    "ue8m0={s} inside [{UE8M0_E4M3_F16_FAST_MIN}, {UE8M0_E4M3_F16_FAST_MAX}] was not bit-exact"
                );
            }
        }
        // Print the exact sets of non-exact and exact `ue8m0` exponents for visibility.
        let non_exact: Vec<usize> = exact_flags
            .iter()
            .enumerate()
            .filter_map(|(s, &ok)| (!ok).then_some(s))
            .collect();
        eprintln!("non-exact ue8m0 bytes: {non_exact:?}");
        // Verify our chosen normal-scale fast range is 100% bit-exact, while `95..=104` also hold
        // under IEEE-754 subnormals and the adjacent boundary exponents fail when using `f16` scale.
        assert!((95..=134).all(|s| exact_flags[s]));
        assert!(!exact_flags[94] || !exact_flags[135]);
    }

    /// Every `(e4m3, ue8m0)` pair (`256 x 256 = 65,536`, skipping `e4m3` NaN codes `0x7F`/`0xFF`)
    /// decodes through `e4m3_word_ue8m0_f16_checked` bit-identically to
    /// `f16::from_f32(e4m3.to_f32() * ue8m0.to_f32())` across both the `f16x2` fast path
    /// (`ue8m0 in 105..=134`) and the `f32` fallback.
    #[test]
    fn e4m3_ue8m0_f16_harness_matches_f32_rounding_for_all_65536_pairs() {
        use cubecl::{e4m3, ue8m0};
        use half::f16;
        let client = cubecl_runtime::test_client();
        let supported = client
            .properties()
            .features
            .type_usage(ElemType::Float(FloatKind::F16))
            .contains(TypeUsage::Conversion)
            && !client
                .properties()
                .features
                .instruction_is_emulated(EmulatedInstruction::BytePermute);
        if !supported {
            eprintln!("skipped: device lacks F16 conversion or native byte_permute");
            return;
        }
        for s in 0u32..=255 {
            let scale = ue8m0::from_bits(s as u8).to_f32();
            // Pack 4 consecutive `e4m3` codes per `u32` word (64 words cover all 256 codes).
            for base in (0u32..256).step_by(4) {
                let word = base | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24);
                let (w0, w1) = e4m3_word_ue8m0_f16_checked::harness::<TestRuntime>(word, s);
                let got_bits = [
                    (w0 & 0xffff) as u16,
                    (w0 >> 16) as u16,
                    (w1 & 0xffff) as u16,
                    (w1 >> 16) as u16,
                ];
                for (lane, bits) in got_bits.into_iter().enumerate() {
                    let code = (base + lane as u32) as u8;
                    if (code & 0x7f) == 0x7f {
                        continue;
                    }
                    let want = f16::from_f32(e4m3::from_bits(code).to_f32() * scale);
                    let got = f16::from_bits(bits);
                    if want.is_nan() {
                        assert!(
                            got.is_nan(),
                            "ue8m0={s} code={code}: expected NaN, got {got:?} ({bits:#06x})"
                        );
                    } else {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "ue8m0={s} (scale={scale}) code={code}: got {got} ({:#06x}) != want {want} ({:#06x})",
                            got.to_bits(),
                            want.to_bits(),
                        );
                    }
                }
            }
        }
    }
}
