//! The decoding read: a tile's window served into registers a line at a time, each line decoded
//! as [`dequantize_from`](Tile::dequantize_from) writes it ([`Tile::decoded`]).

use crate::tile::kind::memory::base::Guard;
use std::marker::PhantomData;

use cubecl::prelude::*;

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::packing::{Field, Packing};
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::tile::base::Tile;
use crate::tile::kind::memory::codebook::Codebook;
use crate::tile::packing::decoder::{DecodeSite, Decoder};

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
        assert_read_untested(&self.window);
        self.read_under(row, line, comptime!(Guard::Proved))
    }

    /// The `lines` lines of row `row` from `first_line` on, kept as the words that store them and
    /// the scale they lie under ([`HeldLines`]) for [`held_line`](Self::held_line) to decode where
    /// each is used. Nothing is read where not `seen`, and such a row's lines decode to zeros, nor
    /// of the lines from `end_line` on, which decode to values nobody should use; `None` where the
    /// run holds no such line.
    ///
    /// # Assumptions
    ///
    /// - `first_line` is a multiple of `lines`.
    /// - The lines of a `seen` row lie in bounds of the operand, up to `end_line` where there is
    ///   one, which starts a load.
    /// - The tile's values are packed.
    ///
    /// # Panics
    ///
    /// As the kernel expands, on scales that vary along a row, and on a window
    /// [`read_unchecked`](Self::read_unchecked) refuses.
    pub fn hold(
        &self,
        row: usize,
        first_line: usize,
        #[comptime] lines: usize,
        seen: bool,
        #[comptime] end_line: Option<usize>,
    ) -> HeldLines {
        assert_read_untested(&self.window);
        hold_lines::<W>(&self.window, row, first_line, lines, seen, end_line)
    }

    /// The lines `held` keeps, for this tile to decode: the same words, read through this tile's
    /// table and under its scale of row `row`. What a reader takes of one run of words that two
    /// tiles read.
    ///
    /// # Assumptions
    ///
    /// - `held` was read by [`hold`](Self::hold), with the same `row` and `seen`, from a tile that
    ///   reads the words this one does, at lines this wide.
    ///
    /// # Panics
    ///
    /// As the kernel expands, on scales that vary along a row.
    pub fn hold_again(&self, held: &HeldLines, row: usize, seen: bool) -> HeldLines {
        HeldLines {
            words: held.words,
            scale: held_row_scale(&self.window, row, seen),
            blocks: comptime!(held.blocks),
        }
    }

    /// Line `line` of `held`, counted from the first it holds, decoded as
    /// [`read_unchecked`](Self::read_unchecked) serves it: under its row's scale.
    ///
    /// # Assumptions
    ///
    /// - `held` was read by this tile's [`hold`](Self::hold) or [`hold_again`](Self::hold_again),
    ///   or by a window's of it, at lines this wide.
    pub fn held_line(&self, held: &HeldLines, #[comptime] line: usize) -> Vector<O, W> {
        decode_held_line::<O, W>(&self.window, held, line)
    }
}

/// A run of one row's lines in registers as the words that store them, each line decoded where it
/// is used ([`Decoded::held_line`]): a value takes its code's bits, not a register of its own.
#[derive(CubeType)]
pub struct HeldLines {
    words: Array<u32>,
    /// What every value of the row is multiplied by: every level of its scales, one where it lies
    /// under none, and zero where the row was not seen.
    scale: f32,
    #[cube(comptime)]
    blocks: LineBlocks,
}

/// A run of lines cut into blocks that share no load: the lines one load holds, or one line of
/// whole loads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct LineBlocks {
    block_count: usize,
    lines_per_block: usize,
    words_per_block: usize,
    loads_per_block: usize,
}

impl LineBlocks {
    /// The blocks of `lines` lines of `width` values, in words of `per_word` values read
    /// `per_load` values a load. A block's lines are a power of two dividing the run's, so a run
    /// starting on a multiple of `lines` starts each block on a multiple of its own size, where it
    /// straddles no load.
    fn new(lines: usize, width: usize, per_word: usize, per_load: usize) -> Self {
        let lines_per_load = (per_load / width).max(1);
        let lines_per_block = lines_per_load.min(1 << lines.trailing_zeros());
        let values_per_block = lines_per_block * width;
        LineBlocks {
            block_count: lines / lines_per_block,
            lines_per_block,
            words_per_block: (values_per_block / per_word).max(1),
            loads_per_block: (values_per_block / per_load).max(1),
        }
    }

    fn word_count(self) -> usize {
        self.block_count * self.words_per_block
    }

    /// Words of each load a block takes: every one, but where the block is a part of its load.
    fn words_per_load(self) -> usize {
        self.words_per_block / self.loads_per_block
    }

    /// Where line `line` of the run, `width` values wide in words of `per_word`, lies in it: its
    /// first word, and the first of its values among that word's.
    fn place_of(self, line: usize, width: usize, per_word: usize) -> (usize, usize) {
        let block = line / self.lines_per_block;
        let value = line % self.lines_per_block * width;
        (
            block * self.words_per_block + value / per_word,
            value % per_word,
        )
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

/// Panics as the kernel expands where `window`'s reads must be checked.
#[cube]
fn assert_read_untested(window: &Tile) {
    let provable = window.guard_provable();
    comptime!(assert!(
        provable,
        "Tile::decoded: a clamped or backward window's reads are checked, never untested"
    ));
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
/// where it has one, and the line under its scale as registers take it
/// ([`DecodeSite::Registers`]). Its words are read under `guard`.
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
    let field = comptime!(packed_field(packing));
    let (bits, per_word) = comptime!((field.size_bits() as u32, field.per_word()));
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
    let decoder = Decoder::new(packing, comptime!(DecodeSite::Registers));
    let scaled = window.carried_scales().scaled();
    let words = window.nd_words::<Const<1>>(guard);
    let mut first = row_coords(row, &space);
    let start = line_start(line, width, comptime!(per_word as u32), bits);
    first.push(start.along);

    let mut values = Vector::<f32, W>::empty();
    #[unroll]
    for w in 0..words_per_line {
        let at = coords_past(&first, w * per_word, rank);
        let word = words.read(load.index(&at, &space)).extract(0usize);
        let word =
            Vector::<u32, Const<1>>::new(word_fields(word, start.shift_bits, fields, per_word));
        let values_of_word = values_of_fields::<NF>(mem.codebook(), &decoder, word, 0usize);
        #[unroll]
        for j in 0..fields {
            values.insert(w * fields + j, values_of_word.extract(j));
        }
    }
    if comptime!(scaled) {
        decoder.scaled::<f32, O, W>(
            values,
            window
                .carried_scales()
                .at_coords(&first, space.clone(), guard),
        )
    } else {
        Vector::<O, W>::cast_from(values)
    }
}

/// [`Decoded::hold`] of lines `W` values wide, read a load at a time at the width the words are
/// bound at.
#[cube]
fn hold_lines<W: Size>(
    window: &Tile,
    row: usize,
    first_line: usize,
    #[comptime] lines: usize,
    seen: bool,
    #[comptime] end_line: Option<usize>,
) -> HeldLines {
    let space = comptime!(window.placement().space.clone());
    let rank = space.rank();
    let packing = window.packing();
    let field = comptime!(packed_field(packing));
    let (bits, per_word) = comptime!((field.size_bits() as u32, field.per_word()));
    let width = W::value();
    let load = load_along_row(window);
    let per_load = comptime!(load.values());
    let blocks = comptime!(LineBlocks::new(lines, width, per_word, per_load));
    let words_per_load = blocks.words_per_load();
    let fields = comptime!((blocks.lines_per_block * width).min(per_word));
    let size!(WP) = per_load / per_word;
    let loads = window.nd_words::<WP>(comptime!(Guard::Proved));

    let mut held = Array::<u32>::new(blocks.word_count());
    #[unroll]
    for w in 0..blocks.word_count() {
        held[w] = 0u32;
    }
    if seen {
        let coords = row_coords(row, &space);
        #[unroll]
        for b in 0..blocks.block_count {
            let line = first_line + b * blocks.lines_per_block;
            let ended = match end_line {
                Some(end_line) => line >= end_line,
                None => false.runtime(),
            };
            if !ended {
                let start = line_start(line, width, comptime!(per_word as u32), bits);
                let first_word = word_in_load(
                    start.along,
                    comptime!(per_word as u32),
                    comptime!(per_load as u32),
                );
                let mut first = coords.clone();
                first.push(start.along);
                #[unroll]
                for l in 0..blocks.loads_per_block {
                    let at = coords_past(&first, l * per_load, rank);
                    let loaded = loads.read(load.index(&at, &space));
                    #[unroll]
                    for w in 0..words_per_load {
                        let word = word_of_load::<WP>(loaded, first_word, w, words_per_load);
                        held[b * blocks.words_per_block + l * words_per_load + w] =
                            word_fields(word, start.shift_bits, fields, per_word);
                    }
                }
            }
        }
    }
    HeldLines {
        words: held,
        scale: held_row_scale(window, row, seen),
        blocks,
    }
}

/// [`Decoded::held_line`] of the words `window` reads.
#[cube]
fn decode_held_line<O: Float, W: Size>(
    window: &Tile,
    held: &HeldLines,
    #[comptime] line: usize,
) -> Vector<O, W> {
    let packing = window.packing();
    let blocks = comptime!(held.blocks);
    let width = W::value();
    let per_word = comptime!(packed_field(packing).per_word());
    let fields = comptime!(per_word.min(width));
    let words_per_line = comptime!(width / fields);
    let (first_word, first_field) = comptime!(blocks.place_of(line, width, per_word));
    let size!(NF) = fields;
    let mem = window.mem("Decoded::held_line");
    let decoder = Decoder::new(packing, comptime!(DecodeSite::Registers));

    let mut values = Vector::<f32, W>::empty();
    #[unroll]
    for w in 0..words_per_line {
        let word = Vector::<u32, Const<1>>::new(held.words[first_word + w]);
        let values_of_word = values_of_fields::<NF>(mem.codebook(), &decoder, word, first_field);
        #[unroll]
        for j in 0..fields {
            values.insert(w * fields + j, values_of_word.extract(j));
        }
    }
    decoder.scaled::<f32, O, W>(values, held.scale)
}

/// [`HeldLines::scale`] of `window`'s row `row`.
#[cube]
fn held_row_scale(window: &Tile, row: usize, seen: bool) -> f32 {
    let space = comptime!(window.placement().space.clone());
    let along = space.dimension_at(space.rank() - 1);
    let varies = window.carried_scales().varies_along(along);
    comptime!(assert!(
        !varies,
        "Decoded::hold: the scales vary along {along:?}, so a held row lies under several"
    ));
    let scaled = window.carried_scales().scaled();
    let mut scale = 0.0f32;
    if seen {
        if comptime!(scaled) {
            let mut first = row_coords(row, &space);
            first.push(0u32);
            scale =
                window
                    .carried_scales()
                    .at_coords(&first, space.clone(), comptime!(Guard::Proved));
        } else {
            scale = 1.0;
        }
    }
    scale
}

/// What one load of a packed `window` covers: whole words along the innermost dimension.
#[cube]
fn load_along_row(window: &Tile) -> comptime_type!(VectorTile) {
    let load = window.vector_tile();
    let along = comptime!({
        let space = &window.placement().space;
        space.dimension_at(space.rank() - 1)
    });
    comptime!(assert!(
        load.extents()
            .iter()
            .all(|&(dimension, _)| dimension == along),
        "Decoded::hold: a run of lines is read along {along:?}; this tile loads {:?}",
        load.extents()
    ));
    load
}

/// The field a packed window's words hold.
fn packed_field(packing: Packing) -> Field {
    match packing {
        Packing::Packed { field } => field,
        Packing::Plain | Packing::Words { .. } => {
            unreachable!("Tile::decoded serves plain values as they lie")
        }
    }
}

/// The values of one packed word's fields from `first_field` on, each looked up in `codebook`
/// where the fields index one.
#[cube]
fn values_of_fields<NF: Size>(
    codebook: &Codebook,
    decoder: &Decoder,
    word: Vector<u32, Const<1>>,
    #[comptime] first_field: usize,
) -> Vector<f32, NF> {
    let looked_up = codebook.present();
    if looked_up {
        codebook.entries_of(decoder.decode::<u32, u32, Const<1>, NF>(word, first_field))
    } else {
        decoder.decode::<f32, u32, Const<1>, NF>(word, first_field)
    }
}

/// The coordinates of row `row` of `space`, every dimension but the innermost.
#[cube]
fn row_coords(row: usize, #[comptime] space: &Space) -> Coords<u32> {
    let rows = Coords::constant(comptime!(
        (0..space.rank() - 1)
            .map(|p| space.extent_at(p))
            .collect::<Vec<_>>()
    ));
    rows.unravel(row as u32)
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

/// Which word of its load holds the value at `along`, in loads of `per_load` values.
#[cube(harness)]
fn word_in_load(along: u32, #[comptime] per_word: u32, #[comptime] per_load: u32) -> u32 {
    (along % per_load) / per_word
}

/// Word `w` of the `words_per_load` a block takes of `loaded`: as it lies where the block takes
/// every word, counted from `first_word` where it takes a part of them.
#[cube]
fn word_of_load<WP: Size>(
    loaded: Vector<u32, WP>,
    first_word: u32,
    #[comptime] w: usize,
    #[comptime] words_per_load: usize,
) -> u32 {
    let words_wide = WP::value();
    if words_per_load < words_wide {
        loaded.extract_dynamic(first_word.cast::<usize>() + w)
    } else {
        loaded.extract(w)
    }
}

/// `first` moved `values` values along the innermost of its `rank` dimensions.
#[cube]
fn coords_past(
    first: &Coords<u32>,
    #[comptime] values: usize,
    #[comptime] rank: usize,
) -> Coords<u32> {
    let mut at = Coords::<u32>::new();
    #[unroll]
    for p in 0..rank {
        if p == rank - 1 {
            at.push(first.at(p) + comptime!(values as u32));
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

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    fn blocks(
        block_count: usize,
        lines_per_block: usize,
        words_per_block: usize,
        loads_per_block: usize,
    ) -> LineBlocks {
        LineBlocks {
            block_count,
            lines_per_block,
            words_per_block,
            loads_per_block,
        }
    }

    /// Lines narrower than a load share one, as many as it holds.
    #[test]
    fn held_lines_share_their_load() {
        assert_eq!(LineBlocks::new(4, 4, 8, 8), blocks(2, 2, 1, 1));
        assert_eq!(LineBlocks::new(4, 4, 8, 16), blocks(1, 4, 2, 1));
        assert_eq!(LineBlocks::new(1, 4, 8, 8), blocks(1, 1, 1, 1));
    }

    /// A run of three lines starts on odd ones too, where two lines straddle a load: each line
    /// keeps a load of its own.
    #[test]
    fn held_lines_never_straddle_a_load() {
        assert_eq!(LineBlocks::new(3, 4, 8, 8), blocks(3, 1, 1, 1));
        assert_eq!(LineBlocks::new(6, 2, 8, 8), blocks(3, 2, 1, 1));
        assert_eq!(LineBlocks::new(6, 4, 8, 32), blocks(3, 2, 1, 1));
    }

    #[test]
    fn a_held_line_wider_than_a_load_takes_every_load() {
        assert_eq!(LineBlocks::new(2, 8, 4, 4), blocks(2, 1, 2, 2));
    }

    /// A line starts at the values of the lines before it in its block, past the words they fill.
    #[test]
    fn a_held_line_is_placed_in_its_block() {
        assert_eq!(blocks(2, 2, 1, 1).place_of(3, 4, 8), (1, 4));
        assert_eq!(blocks(1, 4, 2, 1).place_of(3, 4, 8), (1, 4));
        assert_eq!(blocks(2, 1, 2, 2).place_of(1, 8, 4), (2, 0));
    }

    #[test]
    fn a_value_lies_in_a_word_of_its_load() {
        // Loads of two words of eight values: value 26 is in the second word of the second load.
        assert_eq!(word_in_load::harness::<TestRuntime>(26, 8, 16), 1);
        assert_eq!(word_in_load::harness::<TestRuntime>(18, 8, 16), 0);
    }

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
