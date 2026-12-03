//! A manual-mma fragment deeper along `k` than its instruction, loaded out of shared memory one
//! instruction step at a time, each step's registers in the instruction's own order.
//!
//! [Lane runs](super::lane_runs) reorder `k` so a unit reads its share in whole loads, which pays
//! in global memory. Out of shared memory a plain step loads as an instruction-deep fragment does,
//! through `ldmatrix` where the device offers it.
//!
//! A weight of `e2m1` codes under words of four `e4m3` block scales (NVFP4 as the block-scaled
//! instruction reads it) decodes as it loads instead. Under the 16-bit `m16n8k16` layout a unit of
//! quad place `q` holds, in register `i` of step `s`, the pair of codes at `2q + 8i + 16s` of its
//! column: byte `q` of word `2s + i` of the column's codes, under field `s % 4` of the column's
//! scale word for that step's 64 of `k`.

use cubecl::{
    cmma::{MatrixIdent, MatrixLayout, MmaDefinition},
    ir::{ElemType, FloatKind, types::Fp8Format},
    prelude::*,
};

use super::lane_runs::{E2M1_PER_WORD, LaneMap, first_refusal, instruction_depth};
use crate::*;

/// `e4m3` block scales one word of them holds.
const SCALES_PER_WORD: usize = 4;

/// Values of `k` one `e4m3` scale of a word covers: the words this decodes are NVFP4's, four
/// blocks of sixteen. Words of another field, or of another block, are refused
/// ([`steps_decline()`]): a word read whole does not say its block.
const E2M1_SCALE_BLOCK: usize = 16;

/// Why `src`, a shared-memory window of an `m × n × k` fragment of `T` in role `ident`, cannot load
/// a step at a time; `None` where it can: a fragment deeper than its instruction over a plain
/// window, each step read as a fragment of its own at its offset along `k`, whatever layout the
/// target's registers take; or deeper than a 16-bit `m16n8k16` instruction, on a target that lays
/// its registers out as [`NVIDIA_M16N8K16`](super::lane_runs::NVIDIA_M16N8K16) reads them, over a `B` of `e2m1` codes along
/// `k` under one level of words of block scales, a whole number of words deep so every window
/// starts on a word.
#[cube]
pub fn steps_decline<T: Numeric>(
    src: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] layout: MatrixLayout,
    #[comptime] shape: MmaShape,
) -> comptime_type!(Option<&'static str>) {
    let k = shape.k;
    let depth = instruction_depth::<T>(shape);
    let map = LaneMap::new(comptime!(MmaShape { k: depth, ..shape }));
    let bytes = T::size().comptime();
    let packing = src.packing();
    let levels = src.factor_levels();
    let kept = super::lane_runs::lane_run_split::<T>(src).kept_level_count;
    let word_field = src.innermost_factor().word_field();
    let e2m1_weight = comptime!(
        ident == MatrixIdent::B
            && layout == MatrixLayout::ColMajor
            && matches!(packing, Packing::Packed { field } if field.holds_e2m1())
    );
    // A plain window loads a step at a time as it lies; a packed one only as NVFP4's weight.
    let plain = comptime!(packing.as_stored() && levels == 0);
    // Each refusal, in the order they are checked: the first that holds is the one named.
    comptime!(first_refusal([
        (
            k <= depth,
            "the fragment is one instruction deep, which loads as one",
        ),
        (
            !plain && (bytes != 2 || map != Some(super::lane_runs::NVIDIA_M16N8K16)),
            "a step's registers are read off the 16-bit m16n8k16 layout, which this is not",
        ),
        (
            !plain
                && (!e2m1_weight || kept != 1 || word_field != Some(Field::Fp8(Fp8Format::E4M3))),
            "a packed window loads a step at a time only as a B of e2m1 codes along `k` \
                 under words of e4m3 block scales, every level outside them one value over the \
                 operand, which the sum takes",
        ),
        (
            !plain && !k.is_multiple_of(E2M1_SCALE_BLOCK * SCALES_PER_WORD),
            "a window under words of block scales is a whole number of words deep",
        ),
    ]))
}

/// Fill `fragment`, `ident`'s registers of every step one after another, from `src`, a
/// shared-memory window `spec.shape` deep.
#[cube]
pub fn load_in_steps<T: Numeric, N: Size>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    #[comptime] ident: MatrixIdent,
    #[comptime] spec: MmaFragmentSpec,
) {
    let MmaFragmentSpec {
        shape, layout, io, ..
    } = spec;
    let decline = steps_decline::<T>(src, ident, layout, shape);
    comptime!(if let Some(why) = decline {
        panic!(
            "MmaData::load: a fragment deeper than its instruction loads a step at a time: {why}"
        )
    });
    let MmaShape { m, n, k } = shape;
    let depth = instruction_depth::<T>(shape);
    let def = MmaDefinition::<T, T, T>::new(m, n, depth);
    let edges = comptime!(match ident {
        MatrixIdent::A => (m, k),
        _ => (k, n),
    });
    let packing = src.packing();
    match comptime!(packing) {
        Packing::Plain | Packing::Words { .. } => load_plain_steps::<T, N>(
            src,
            fragment,
            &def,
            ident,
            layout,
            io,
            edges,
            comptime!((depth, k)),
        ),
        Packing::Packed { .. } => load_e2m1_weight::<T, N>(src, fragment, &def, k, n),
    }
}

/// [`load_in_steps`] of a plain window: each of the `k / depth` steps loaded as a fragment of its
/// own, at its offset along `k`.
#[cube]
fn load_plain_steps<T: Numeric, N: Size>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<T, T, T>,
    #[comptime] ident: MatrixIdent,
    #[comptime] layout: MatrixLayout,
    #[comptime] io: MmaIo,
    #[comptime] edges: (usize, usize),
    #[comptime] depths: (usize, usize),
) {
    let (depth, k) = comptime!(depths);
    let per_step = def.vectors_per_lane(ident);
    #[unroll]
    for s in 0..k / depth {
        let mut step = Array::<Vector<T, N>>::new(per_step);
        let window = comptime!(FragmentWindow {
            ident,
            layout,
            edges,
            k_offset: s * depth,
        });
        load_fragment(src, &mut step, def, window, io);
        #[unroll]
        for i in 0..per_step {
            fragment[comptime!(s * per_step + i)] = step[i];
        }
    }
}

/// The plan of a read of `src`'s words of `e4m3` block scales, four a word, as the device decodes
/// them, under none of their own scales.
#[cube]
fn e4m3_words_plan(src: &Tile) -> comptime_type!(DecodePlan) {
    let instructions = src.decode_instructions();
    comptime!(DecodePlan::of_field(
        CodeDecode::of(
            Packing::Packed {
                field: Field::Fp8(Fp8Format::E4M3)
            },
            instructions
        ),
        ElemType::Float(FloatKind::F32)
    ))
}

/// Every step of a `B` of `e2m1` codes under words of block scales, decoded into the
/// instruction's registers: the unit reads its column's codes and scale words for the whole
/// window once, then decodes one byte of codes a register.
#[cube]
fn load_e2m1_weight<T: Numeric, N: Size>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<T, T, T>,
    #[comptime] k: usize,
    #[comptime] n: usize,
) {
    let space = comptime!(src.placement().space.clone());
    // A col-major `B`'s rows are its columns.
    let dimensions = comptime!(MatrixDimensions::new(&space, n, k).unwrap_or_else(|no| {
        panic!("MmaData::load: a stepped weight is an {n} x {k} matrix: {no:?}")
    }));
    let load = src.vector_tile();
    let values = comptime!(load.values());
    comptime!(assert!(
        values.is_multiple_of(E2M1_PER_WORD) && k.is_multiple_of(values),
        "MmaData::load: a stepped weight is read in whole words, whole lines of its {k} of `k`, \
         and this one {values} values a load"
    ));
    let per_line = comptime!(values / E2M1_PER_WORD);
    let size!(WP) = per_line;
    let words = src.nd_words::<WP>(comptime!(Guard::Checked));
    let factor = src.innermost_factor();

    // The unit's column, and its byte of every word as a shift: a runtime index into a vector of
    // registers lowers to local memory, a shift stays in registers.
    let (first, column) = def.position_of_nth(UNIT_POS_PLANE, 0u32, MatrixIdent::B);
    let shift = e2m1_pair_shift(first);

    let mut codes = Array::<Vector<u32, WP>>::new(k / values);
    #[unroll]
    for l in 0..(k / values) {
        let at = TileMatrix::value_coords(
            column,
            comptime!((l * values) as u32),
            0usize,
            &space,
            dimensions,
            1usize,
        );
        codes[l] = words.read(load.index(&at, &space));
    }
    let scale_words = comptime!(k / (E2M1_SCALE_BLOCK * SCALES_PER_WORD));
    // Each word's four scales decoded at once, the device's conversion taking several a call,
    // rather than a field selected and decoded for every step it serves.
    let scales_decoder = Decoder::new(e4m3_words_plan(src));
    let mut scales = Array::<Vector<f32, Const<4>>>::new(scale_words);
    #[unroll]
    for w in 0..scale_words {
        let at = TileMatrix::value_coords(
            column,
            comptime!((w * E2M1_SCALE_BLOCK * SCALES_PER_WORD) as u32),
            0usize,
            &space,
            dimensions,
            1usize,
        );
        let word = factor.word_at(&at, space.clone());
        scales[w] = scales_decoder.decode_words::<f32, Const<1>, Const<4>>(Vector::new(word));
    }
    // The codes as the device reads them, under their block's scale as the plan multiplies it
    // in; the sum takes the rest of the lift and every level outside.
    let decoder = src.decoder(super::lane_runs::lane_run_site::<T>());

    #[unroll]
    for s in 0..comptime!(k / E2M1_SCALE_BLOCK) {
        let scale = scales[comptime!(s / SCALES_PER_WORD)].extract(comptime!(s % SCALES_PER_WORD));
        #[unroll]
        for i in 0..2usize {
            let word = 2 * s + i;
            let line = codes[word / per_line].extract(word % per_line);
            let pair = decoder.decode_words::<T, Const<1>, Const<2>>(Vector::new(line >> shift));
            let decoded = decoder.scaled::<T, T, Const<2>>(pair, scale);
            let mut cells = Vector::<T, N>::empty();
            cells.insert(0usize, decoded.extract(0usize));
            cells.insert(1usize, decoded.extract(1usize));
            fragment[2 * s + i] = cells;
        }
    }
}

/// The shift that brings down the byte of a word of `e2m1` codes holding the pair at `k` of a
/// column: a byte holds two codes, so `k` and `k + 1` share it.
#[cube(harness)]
fn e2m1_pair_shift(k: u32) -> u32 {
    k / 2u32 * 8u32
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// Both codes of a pair sit in one byte, the word's lowest for the first pair.
    #[test]
    fn a_pair_of_codes_shares_its_byte() {
        assert_eq!(e2m1_pair_shift::harness::<TestRuntime>(0), 0);
        assert_eq!(e2m1_pair_shift::harness::<TestRuntime>(1), 0);
    }

    /// Each later pair sits one byte up, to the word's highest.
    #[test]
    fn each_later_pair_sits_one_byte_up() {
        assert_eq!(e2m1_pair_shift::harness::<TestRuntime>(2), 8);
        assert_eq!(e2m1_pair_shift::harness::<TestRuntime>(7), 24);
    }
}
