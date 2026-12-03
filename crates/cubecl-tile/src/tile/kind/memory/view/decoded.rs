//! The decoding read: a tile's window served into registers a line at a time, each line decoded
//! as [`dequantize_from`](Tile::dequantize_from) writes it ([`Tile::decoded`]).

use std::marker::PhantomData;

use cubecl::prelude::*;

use crate::*;

/// The lines of a tile's window at `O`, `W` values a line, each read decoded ([`Tile::decoded`]).
///
/// A line is named by its row, the window's lines grouped by every dimension but the innermost and
/// counted row-major, and its place in the row. Every line of a row shares the row's address and
/// scale, so a reader taking several lines of one row computes them once.
#[derive(CubeType, Clone)]
pub struct Decoded<O: Float, W: Size> {
    window: Tile,
    #[cube(comptime)]
    line: PhantomData<(O, W)>,
}

#[cube]
impl<O: Float, W: Size> Decoded<O, W> {
    /// The `line`-th line of row `row`, masked where it overhangs the operand.
    pub fn read(&self, row: usize, line: usize) -> Vector<O, W> {
        self.read_under(row, line, comptime!(Guard::Checked))
    }

    /// The `line`-th line of row `row`, untested: the reader proved it in bounds, so reading past
    /// them is out of bounds, not masked. What a reader that tests each line itself takes, so the
    /// read does not test it again.
    ///
    /// # Panics
    ///
    /// As the kernel expands, on a window with a [`Boundary::Clamp`](crate::kind::Boundary::Clamp)
    /// dimension, whose reads must be clamped, or one walked backward, whose reads must be checked.
    pub fn read_unchecked(&self, row: usize, line: usize) -> Vector<O, W> {
        let provable = self.window.guard_provable();
        comptime!(assert!(
            provable,
            "Decoded::read_unchecked: a clamped or backward window's reads are checked, never untested"
        ));
        self.read_under(row, line, comptime!(Guard::Proved))
    }
}

#[cube]
impl<O: Float, W: Size> Decoded<O, W> {
    fn read_under(&self, row: usize, line: usize, #[comptime] guard: Guard) -> Vector<O, W> {
        let packing = self.window.packing();
        match comptime!(packing) {
            Packing::Plain | Packing::Words { .. } => {
                read_plain_line::<O, W>(&self.window, row, line, guard)
            }
            Packing::Packed { .. } => read_packed_line::<O, W>(&self.window, row, line, guard),
        }
    }
}

#[cube]
pub fn decoded<O: Float, W: Size>(this: &Tile) -> Decoded<O, W> {
    let (packing, scaled) = (this.packing(), this.carried_scales().scaled());
    comptime!(assert!(
        !packing.as_stored() || !scaled,
        "Tile::decoded: plain values under scales are decoded by a copy (`dequantize_from`)"
    ));
    Decoded::<O, W> {
        window: this.clone(),
        line: PhantomData,
    }
}

/// The `line`-th line of row `row` of a plain `window`, read under `guard`.
#[cube]
fn read_plain_line<O: Float, W: Size>(
    window: &Tile,
    row: usize,
    line: usize,
    #[comptime] guard: Guard,
) -> Vector<O, W> {
    let space = comptime!(window.placement().space.clone());
    let lines = space.extent_at(space.rank() - 1) / W::value();
    let values = window.flat::<O, W>();
    match guard {
        Guard::Checked => values.read(row * lines + line),
        Guard::Proved => values.read_unchecked(row * lines + line),
    }
}

/// The `line`-th line of row `row` of a packed `window`, `W` values from the row's start: the
/// words it spans, or the fields it needs of one, each field looked up in the table it indexes
/// where it has one, and the line multiplied by its scale in `f32`, rounded to `O` once. Its
/// words are read under `guard`.
#[cube]
fn read_packed_line<O: Float, W: Size>(
    window: &Tile,
    row: usize,
    line: usize,
    #[comptime] guard: Guard,
) -> Vector<O, W> {
    let space = comptime!(window.placement().space.clone());
    let rank = space.rank();
    let along = space.dimension_at(rank - 1);
    let packing = window.packing();
    let field = comptime!(match packing {
        Packing::Packed { field } => field,
        Packing::Plain | Packing::Words { .. } =>
            unreachable!("Tile::decoded serves plain values as they lie"),
    });
    let (bits, per_word) = comptime!((field.size_bits() as u32, field.per_word()));
    // The codes as the decoder of a read under every level plans them: placed where it
    // multiplies, the lift carried by the scale.
    let into = elem_type_of::<O>();
    let decoder = window.decoder(comptime!(DecodeSite {
        into: Some(into),
        share: SumShare::Nothing,
    }));
    let plan = decoder.plan();
    let codes = comptime!(plan.codes);
    let width = W::value();
    let load = window.vector_tile();
    comptime!(assert!(
        load.extents() == [(along, per_word)],
        "Tile::decoded: packed values are read a word a load, along {along:?}; this tile loads \
         {:?}. Bind it one word wide",
        load.extents()
    ));
    let varies = window.carried_scales().varies_along(comptime!(along));
    comptime!(assert!(
        width == 1 || !varies,
        "Tile::decoded: a {width}-wide line runs along {along:?}, which the scales vary along, so \
         one line lies under several scales"
    ));
    // A line holds whole words, or sits inside one: both are powers of two.
    let fields = comptime!(core::cmp::min(width, per_word));
    let words_per_line = comptime!(width / fields);
    let size!(NF) = fields;
    let mem = window.mem("Tile::decoded");
    let looks_up = mem.codebook().present();
    let scaled = window.carried_scales().scaled();
    let words = window.nd_words::<Const<1>>(guard);
    // The row's coordinates, every dimension but the innermost; then where the line starts along
    // it.
    let rows = Coords::constant(comptime!(
        (0..rank - 1)
            .map(|p| space.extent_at(p))
            .collect::<Vec<_>>()
    ));
    let mut first = rows.unravel(row as u32);
    let start = line_start(line, width, comptime!(per_word as u32), bits);
    first.push(start.along);

    let mut values = Vector::<f32, W>::empty();
    #[unroll]
    for w in 0..words_per_line {
        let at = word_coords(&first, w, per_word, rank);
        let word = words.read(load.index(&at, &space)).extract(0usize);
        let word =
            Vector::<u32, Const<1>>::new(word_fields(word, start.shift_bits, fields, per_word));
        insert_word::<W, NF>(&mut values, word, mem, w, fields, codes, looks_up);
    }
    if comptime!(scaled) {
        let scale = window
            .carried_scales()
            .at_coords(&first, space.clone(), guard);
        decoder.scaled::<f32, O, W>(values, scale)
    } else {
        Vector::<O, W>::cast_from(values)
    }
}

/// Where a line starts along the innermost dimension of a window, and where inside its word.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineStart {
    /// The position of the line's first value along the innermost dimension.
    pub along: u32,
    /// The bits the line's first value lies up its word: zero where the line spans whole words.
    pub shift_bits: u32,
}

/// Where the `line`-th line of a row starts, `width` values a line, in words of `per_word` fields
/// of `bits` bits.
#[cube(harness)]
fn line_start(
    line: usize,
    #[comptime] width: usize,
    #[comptime] per_word: u32,
    #[comptime] bits: u32,
) -> LineStart {
    let along = (line * width) as u32;
    LineStart {
        along,
        shift_bits: (along % per_word) * bits,
    }
}

/// Where word `w` of a line starting at `first` lies: `first` moved `w` words along the innermost
/// of its `rank` dimensions.
#[cube]
fn word_coords(
    first: &Coords<u32>,
    #[comptime] w: usize,
    #[comptime] per_word: usize,
    #[comptime] rank: usize,
) -> Coords<u32> {
    let mut at = Coords::<u32>::new();
    #[unroll]
    for p in 0..rank {
        if p == rank - 1 {
            at.push(first.at(p) + comptime!((w * per_word) as u32));
        } else {
            at.push(first.at(p));
        }
    }
    at
}

/// `word` with the fields a line needs moved down to its low bits: shifted by `shift` where the
/// line sits inside one word, as it lies where it spans whole words.
#[cube]
fn word_fields(
    word: u32,
    shift: u32,
    #[comptime] fields: usize,
    #[comptime] per_word: usize,
) -> u32 {
    if fields < per_word {
        word >> shift
    } else {
        word
    }
}

/// Insert the `fields` fields of `word`, word `w` of a line, decoded as `codes`, into `values`:
/// each looked up in the codebook of `mem` where it `looks_up`, as the numbers they are where
/// not.
#[cube]
fn insert_word<W: Size, NF: Size>(
    values: &mut Vector<f32, W>,
    word: Vector<u32, Const<1>>,
    mem: &Memory,
    #[comptime] w: usize,
    #[comptime] fields: usize,
    #[comptime] codes: CodeDecode,
    #[comptime] looks_up: bool,
) {
    if looks_up {
        insert_entries::<W, NF>(values, word, mem, w, fields, codes);
    } else {
        insert_fields::<W, NF>(values, word, w, fields, codes);
    }
}

/// Insert the `fields` fields of `word`, word `w` of a line, into `values`, each looked up in the
/// codebook of `mem`.
#[cube]
fn insert_entries<W: Size, NF: Size>(
    values: &mut Vector<f32, W>,
    word: Vector<u32, Const<1>>,
    mem: &Memory,
    #[comptime] w: usize,
    #[comptime] fields: usize,
    #[comptime] codes: CodeDecode,
) {
    let indices = unpack_line::<u32, Const<1>, NF>(word, codes);
    #[unroll]
    for j in 0..fields {
        values.insert(w * fields + j, mem.codebook().entry(indices.extract(j)));
    }
}

/// Insert the `fields` fields of `word`, word `w` of a line, into `values` as the numbers they
/// are.
#[cube]
fn insert_fields<W: Size, NF: Size>(
    values: &mut Vector<f32, W>,
    word: Vector<u32, Const<1>>,
    #[comptime] w: usize,
    #[comptime] fields: usize,
    #[comptime] codes: CodeDecode,
) {
    let fields_of_word = unpack_line::<f32, Const<1>, NF>(word, codes);
    #[unroll]
    for j in 0..fields {
        values.insert(w * fields + j, fields_of_word.extract(j));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// A line narrower than a word sits up the word by the bits of the fields before it.
    #[test]
    fn a_line_inside_a_word_sits_up_it() {
        // Lines of two 4-bit fields, eight to a word: line 3 starts at field 6.
        let start = line_start::harness::<TestRuntime>(3, 2, 8, 4);
        let want = LineStart {
            along: 6,
            shift_bits: 24,
        };
        assert_eq!(start, want);
    }

    /// A line of whole words starts at the bottom of its first word.
    #[test]
    fn a_line_of_whole_words_starts_at_a_words_bottom() {
        // Lines of sixteen 4-bit fields, two words each: line 2 starts at field 32.
        let start = line_start::harness::<TestRuntime>(2, 16, 8, 4);
        let want = LineStart {
            along: 32,
            shift_bits: 0,
        };
        assert_eq!(start, want);
    }
}
