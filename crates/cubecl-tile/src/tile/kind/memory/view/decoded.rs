//! The decoding read: a tile's window served into registers a line at a time, each line decoded
//! as [`dequantize_from`](Tile::dequantize_from) writes it ([`Tile::decoded`]).

use crate::tile::kind::memory::base::Guard;
use std::marker::PhantomData;

use cubecl::prelude::*;
use cubecl_std::tensor::layout::CoordsDyn;

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::packing::{Field, Packing};
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::tile::base::Tile;
use crate::tile::kind::memory::codebook::Codebook;
use crate::tile::kind::memory::view::masked::Masked;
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
    ///   or by a window's of it, at lines this wide, and holds more than `line` of them.
    pub fn held_line(&self, held: &HeldLines, #[comptime] line: usize) -> Vector<O, W> {
        decode_held_line::<O, W>(&self.window, held, line)
    }
}

/// A run of one row's lines in registers as the words that store them, each line decoded where it
/// is used ([`Decoded::held_line`]): a value takes its code's bits, not a register of its own.
#[derive(CubeType)]
pub struct HeldLines {
    pub words: Array<u32>,
    /// What every value of the row is multiplied by: every level of its scales, one where it lies
    /// under none, and zero where the row was not seen.
    pub scale: f32,
    #[cube(comptime)]
    pub blocks: LineBlocks,
}

/// A run of lines cut into blocks that share no load: the lines one load holds, or one line of
/// whole loads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LineBlocks {
    pub block_count: usize,
    pub lines_per_block: usize,
    pub words_per_block: usize,
    pub loads_per_block: usize,
    pub values_per_line: usize,
    pub values_per_word: usize,
}

impl LineBlocks {
    /// The blocks of `lines` lines of `values_per_line`, in words of `values_per_word` read
    /// `values_per_load` a load. A block's lines are a power of two dividing the run's, so a run
    /// starting on a multiple of `lines` starts each block on a multiple of its own size, where it
    /// straddles no load.
    ///
    /// # Assumptions
    ///
    /// - `lines` is not zero.
    /// - The values of a line, of a word and of a load are powers of two, and a load is whole words.
    fn new(
        lines: usize,
        values_per_line: usize,
        values_per_word: usize,
        values_per_load: usize,
    ) -> Self {
        let lines_per_load = (values_per_load / values_per_line).max(1);
        let lines_per_block = lines_per_load.min(1 << lines.trailing_zeros());
        let values_per_block = lines_per_block * values_per_line;
        LineBlocks {
            block_count: lines / lines_per_block,
            lines_per_block,
            words_per_block: (values_per_block / values_per_word).max(1),
            loads_per_block: (values_per_block / values_per_load).max(1),
            values_per_line,
            values_per_word,
        }
    }

    fn word_count(self) -> usize {
        self.block_count * self.words_per_block
    }

    /// Words of each load a block takes: every one, but where the block is a part of its load.
    fn words_per_load(self) -> usize {
        self.words_per_block / self.loads_per_block
    }

    /// Values of each word a block takes: every one, but where the block is a part of its word.
    fn block_values_per_word(self) -> usize {
        self.values_per_word
            .min(self.lines_per_block * self.values_per_line)
    }

    /// Where line `line` of the run lies in it: its first word, and the first of its values among
    /// that word's.
    fn place_of_line(self, line: usize) -> (usize, usize) {
        let block = line / self.lines_per_block;
        let value = line % self.lines_per_block * self.values_per_line;
        (
            block * self.words_per_block + value / self.values_per_word,
            value % self.values_per_word,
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
        insert_from::<W, NF>(&mut values, w * fields, values_of_word);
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
    let packing = window.packing();
    let per_word = comptime!(packed_field(packing).per_word());
    let load = load_along_row(window);
    let per_load = comptime!(load.values());
    let width = W::value();
    let blocks = comptime!(LineBlocks::new(lines, width, per_word, per_load));
    let size!(WP) = per_load / per_word;
    // Hot path: `Decoded::hold` assumes a seen row's lines in bounds, so no load is tested.
    let stored = window.nd_words::<WP>(comptime!(Guard::Proved));

    let mut words = Array::<u32>::new(blocks.word_count());
    #[unroll]
    for word in 0..blocks.word_count() {
        words[word] = 0u32;
    }
    if seen {
        hold_blocks::<WP>(
            window, &stored, row, first_line, end_line, blocks, &mut words,
        );
    }
    HeldLines {
        words,
        scale: held_row_scale(window, row, seen),
        blocks,
    }
}

/// Into `words`, each of the `blocks` of row `row`'s lines from `first_line` on, but those from
/// `end_line` on.
///
/// # Assumptions
///
/// - Those of [`Decoded::hold`], on a row that is seen.
#[cube]
fn hold_blocks<WP: Size>(
    window: &Tile,
    stored: &Masked<'_, Vector<u32, WP>, CoordsDyn>,
    row: usize,
    first_line: usize,
    #[comptime] end_line: Option<usize>,
    #[comptime] blocks: LineBlocks,
    words: &mut Array<u32>,
) {
    let space = comptime!(window.placement().space.clone());
    let row_start = row_coords(row, &space);
    #[unroll]
    for block in 0..blocks.block_count {
        let line = first_line + block * blocks.lines_per_block;
        let ended = match end_line {
            Some(end_line) => line >= end_line,
            None => false.runtime(),
        };
        if !ended {
            let first_held = comptime!(block * blocks.words_per_block);
            hold_block::<WP>(window, stored, &row_start, line, first_held, blocks, words);
        }
    }
}

/// Into `words` from word `first_held` on, the one of `blocks` that starts at line `line` of the
/// row at `row_start`.
///
/// # Assumptions
///
/// - `line` starts a block, all of it in bounds of the operand.
#[cube]
fn hold_block<WP: Size>(
    window: &Tile,
    stored: &Masked<'_, Vector<u32, WP>, CoordsDyn>,
    row_start: &Coords<u32>,
    line: usize,
    #[comptime] first_held: usize,
    #[comptime] blocks: LineBlocks,
    words: &mut Array<u32>,
) {
    let space = comptime!(window.placement().space.clone());
    let packing = window.packing();
    let bits = comptime!(packed_field(packing).size_bits() as u32);
    let per_word = comptime!(blocks.values_per_word as u32);
    let load = window.vector_tile();
    let per_load = comptime!(load.values());
    let start = line_start(line, blocks.values_per_line, per_word, bits);
    let first_word = word_in_load(start.along, per_word, comptime!(per_load as u32));
    let mut first = row_start.clone();
    first.push(start.along);
    #[unroll]
    for loads in 0..blocks.loads_per_block {
        let at = coords_past(&first, loads * per_load, space.rank());
        let loaded = stored.read(load.index(&at, &space));
        let first_held = comptime!(first_held + loads * blocks.words_per_load());
        spread_load::<WP>(
            loaded,
            first_word,
            start.shift_bits,
            first_held,
            blocks,
            words,
        );
    }
}

/// Into `words` from word `first_held` on, the words one of `blocks` takes of `loaded`, the block's
/// values moved down to their low bits. A block that is a part of its load starts at word
/// `first_word` of it, and one that is a part of its word, `shift_bits` up that word.
#[cube]
fn spread_load<WP: Size>(
    loaded: Vector<u32, WP>,
    first_word: u32,
    shift_bits: u32,
    #[comptime] first_held: usize,
    #[comptime] blocks: LineBlocks,
    words: &mut Array<u32>,
) {
    let word_count = blocks.words_per_load();
    let taken = blocks.block_values_per_word();
    #[unroll]
    for word in 0..word_count {
        let stored = word_of_load::<WP>(loaded, first_word, word, word_count);
        words[first_held + word] = word_fields(stored, shift_bits, taken, blocks.values_per_word);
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
    let fields = comptime!(blocks.values_per_word.min(width));
    let words_per_line = comptime!(width / fields);
    let (first_word, first_field) = comptime!(blocks.place_of_line(line));
    let size!(NF) = fields;
    let mem = window.mem("Decoded::held_line");
    let decoder = Decoder::new(packing, comptime!(DecodeSite::Registers));

    let mut values = Vector::<f32, W>::empty();
    #[unroll]
    for w in 0..words_per_line {
        let word = Vector::<u32, Const<1>>::new(held.words[first_word + w]);
        let values_of_word = values_of_fields::<NF>(mem.codebook(), &decoder, word, first_field);
        insert_from::<W, NF>(&mut values, w * fields, values_of_word);
    }
    decoder.scaled::<f32, O, W>(values, held.scale)
}

/// [`HeldLines::scale`] of `window`'s row `row`.
#[cube]
fn held_row_scale(window: &Tile, row: usize, seen: bool) -> f32 {
    let mut scale = 0.0f32;
    if seen {
        scale = row_scale(window, row);
    }
    scale
}

/// The one scale the values of `window`'s row `row` lie under, one where they lie under none.
///
/// # Assumptions
///
/// - The row lies in bounds of the operand.
#[cube]
fn row_scale(window: &Tile, row: usize) -> f32 {
    let along = comptime!(dimension_along_row(&window.placement().space));
    let varies = window.carried_scales().varies_along(along);
    comptime!(assert!(
        !varies,
        "Decoded::hold: the scales vary along {along:?}, so a held row lies under several"
    ));
    let scaled = window.carried_scales().scaled();
    if comptime!(scaled) {
        carried_row_scale(window, row)
    } else {
        1.0f32.runtime()
    }
}

/// [`row_scale`] of a `window` that carries scales.
#[cube]
fn carried_row_scale(window: &Tile, row: usize) -> f32 {
    let space = comptime!(window.placement().space.clone());
    let mut first = row_coords(row, &space);
    first.push(0u32);
    window
        .carried_scales()
        .at_coords(&first, space, comptime!(Guard::Proved))
}

/// What one load of a packed `window` covers: whole words along the innermost dimension.
#[cube]
fn load_along_row(window: &Tile) -> comptime_type!(VectorTile) {
    let load = window.vector_tile();
    let along = comptime!(dimension_along_row(&window.placement().space));
    comptime!(assert!(
        load.extents()
            .iter()
            .all(|&(dimension, _)| dimension == along),
        "Decoded::hold: a run of lines is read along {along:?}; this tile loads {:?}",
        load.extents()
    ));
    load
}

/// The dimension the rows of `space` run along.
fn dimension_along_row(space: &Space) -> Dimension {
    space.dimension_at(space.rank() - 1)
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

/// Every value of `part` put in `values`, from place `first` on.
#[cube]
fn insert_from<W: Size, NF: Size>(
    values: &mut Vector<f32, W>,
    #[comptime] first: usize,
    part: Vector<f32, NF>,
) {
    #[unroll]
    for place in 0..NF::value() {
        values.insert(first + place, part.extract(place));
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

    /// The blocks of a run, and the lines, words and loads of each.
    fn counts(blocks: LineBlocks) -> [usize; 4] {
        [
            blocks.block_count,
            blocks.lines_per_block,
            blocks.words_per_block,
            blocks.loads_per_block,
        ]
    }

    /// Lines narrower than a load share one, as many as it holds.
    #[test]
    fn held_lines_share_their_load() {
        assert_eq!(counts(LineBlocks::new(4, 4, 8, 8)), [2, 2, 1, 1]);
        assert_eq!(counts(LineBlocks::new(4, 4, 8, 16)), [1, 4, 2, 1]);
        assert_eq!(counts(LineBlocks::new(1, 4, 8, 8)), [1, 1, 1, 1]);
    }

    /// A run of three lines starts on odd ones too, where two lines straddle a load: each line
    /// keeps a load of its own.
    #[test]
    fn held_lines_never_straddle_a_load() {
        assert_eq!(counts(LineBlocks::new(3, 4, 8, 8)), [3, 1, 1, 1]);
        assert_eq!(counts(LineBlocks::new(6, 2, 8, 8)), [3, 2, 1, 1]);
        assert_eq!(counts(LineBlocks::new(6, 4, 8, 32)), [3, 2, 1, 1]);
    }

    #[test]
    fn a_held_line_wider_than_a_load_takes_every_load() {
        assert_eq!(counts(LineBlocks::new(2, 8, 4, 4)), [2, 1, 2, 2]);
    }

    /// A line starts at the values of the lines before it in its block, past the words they fill.
    #[test]
    fn a_held_line_is_placed_in_its_block() {
        assert_eq!(LineBlocks::new(4, 4, 8, 8).place_of_line(3), (1, 4));
        assert_eq!(LineBlocks::new(4, 4, 8, 16).place_of_line(3), (1, 4));
        assert_eq!(LineBlocks::new(2, 8, 4, 4).place_of_line(1), (2, 0));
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
