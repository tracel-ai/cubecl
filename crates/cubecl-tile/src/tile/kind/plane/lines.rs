//! A tile the plane holds in its units: loaded once, coalesced, and shared by shuffle.
//! Unit `t` holds line `t`, so the box must not hold more lines than the plane has units.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::accumulator::base::plane_windows;
use crate::tile::kind::memory::base::Guard;
use crate::tile::kind::memory::span::plane_span;
use cubecl::{ir::ElemType, prelude::*};

use cubecl_std::tensor::layout::CoordsDyn;

use crate::layout::projection::base::Projection;
use crate::operand::packing::{Field, Packing};
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::partition::level::Level;
use crate::space::step::Step;
use crate::stage::base::UnitRead;
use crate::tile::base::Tile;
use crate::tile::packing::decoder::{DecodeSite, Decoder};

// Words one line holds, bound where the tile is opened.
define_size!(pub LW);

/// Bind the line width `LW` for the rest of the kernel's scope.
#[cube]
fn register_line_words(#[comptime] words: usize) {
    intrinsic!(|scope| {
        scope.register_size::<LW>(words);
    });
}

/// The lines a plane holds in its units, and where inside them a window sits.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Lines {
    /// This unit's line, as words (unit `t` holds line `t`); filled under [`UnitRead::Shuffle`].
    /// One entry, read and written at position zero.
    line: Array<Vector<u32, LW>>,
    /// Every line, in this plane's shared-memory window; only under [`UnitRead::PlaneShared`].
    /// Read and written by position, a line's words after the lines before it.
    window: ComptimeOption<Shared<[u32]>>,
    /// Where this window starts inside the box, in scalars, one entry per dimension of it, read
    /// by the dimension's position.
    origin: Coords<u32>,
    /// The box the lines were loaded as: the lines' dimensions, then the line's.
    #[cube(comptime)]
    loaded: Space,
    /// What a coordinate along each dimension of the box counts in lines; zero if not addressed.
    /// Read by the dimension's position.
    #[cube(comptime)]
    strides: Vec<usize>,
    /// Lines the box holds, which is the units it takes.
    #[cube(comptime)]
    lines: usize,
    /// The projection of the operand these lines stage.
    #[cube(comptime)]
    projection: Projection,
    /// The slot one value occupies in a word.
    #[cube(comptime)]
    field: Field,
    /// Words one line holds.
    #[cube(comptime)]
    words: usize,
    /// How a value gets from the unit that loaded its line to the unit that asks.
    #[cube(comptime)]
    read: UnitRead,
}

#[cube]
impl Lines {
    /// The empty box one region of `level` over `operand` fills, one line per unit.
    pub fn new(operand: &Tile, #[comptime] level: &Level, #[comptime] read: UnitRead) -> Lines {
        let loaded = comptime!(level.child(&operand.placement().space));
        let rank = loaded.rank();
        let line = loaded.extent_at(rank - 1);
        let projection = operand.projection();
        comptime!(assert!(
            projection.addresses(loaded.dimension_at(rank - 1)),
            "Lines: the line runs along the operand's innermost dimension, which it must address"
        ));
        let (strides, lines) = comptime!(Lines::line_strides(&loaded, &projection));
        let packing = operand.packing();
        let served = comptime!(operand.element());
        let field = comptime!(match packing {
            Packing::Packed { field } => field,
            Packing::Plain | Packing::Words { .. } => match served {
                ElemType::Float(kind) if Field::float_bits(kind) == 32 => Field::Float(kind),
                other => panic!(
                    "Lines: a plain operand is held as whole 32-bit words, and {other:?} is not \
                     one; bind the operand packed, or serve it as `f32`"
                ),
            },
        });
        let per_word = field.per_word();
        comptime!(assert!(
            line.is_multiple_of(per_word),
            "Lines: a line of {line} values is not whole words of {per_word}"
        ));
        let words = line / per_word;
        register_line_words(words);
        let window = match read {
            UnitRead::Shuffle => ComptimeOption::new_None(),
            UnitRead::PlaneShared => plane_window(operand, lines, words),
        };
        let mut origin = Coords::<u32>::new();
        #[unroll]
        for _dimension in 0..rank {
            origin.push(0u32.runtime());
        }
        Lines {
            line: Array::<Vector<u32, LW>>::new(1usize),
            window,
            origin,
            loaded,
            strides,
            lines,
            projection,
            field,
            words,
            read,
        }
    }

    /// Values one line holds: what a read of the operand these lines stage serves.
    pub fn line(&self) -> comptime_type!(usize) {
        let rank = comptime!(self.loaded.rank());
        comptime!(self.loaded.extent_at(rank - 1))
    }

    /// The projection of the operand these lines stage.
    pub fn projection(&self) -> comptime_type!(Projection) {
        comptime!(self.projection.clone())
    }

    /// How the operand these lines stage is packed, as they hold it.
    pub fn packing(&self) -> comptime_type!(Packing) {
        comptime!(Packing::Packed { field: self.field })
    }

    /// Load from `src`, the box's memory window: unit `t` reads line `t`.
    pub fn load<S: Numeric>(&mut self, src: &Tile) {
        let words = comptime!(self.words);
        register_line_words(words);
        let line = self.line();
        let lines = self.lines();
        let served = src.vector_size();
        comptime!(assert!(
            line.is_multiple_of(served),
            "Lines::load: a unit reads its line of {line} values in whole reads, and the source \
             serves {served} a read"
        ));
        let reads = comptime!(line / served);
        let per_read = words / reads;
        let size!(WR) = per_read;
        let unit = UNIT_POS_PLANE;
        let mut held = Vector::<u32, LW>::empty();
        if unit < comptime!(lines as u32) {
            self.gather_line::<S, WR>(src, unit, &mut held, reads, served, per_read);
        }
        match comptime!(self.read) {
            UnitRead::Shuffle => self.line[0usize] = held,
            UnitRead::PlaneShared => self.share_held(held, unit, lines, words),
        }
    }

    /// This window one level down, to `step`'s box: only the origin moves.
    pub fn at(&self, step: &Step, #[comptime] space: &Space) -> Lines {
        let rank = space.rank();
        let mut origin = Coords::<u32>::new();
        #[unroll]
        for p in 0..rank {
            let dimension = space.dimension_at(p);
            let edge = comptime!(step.level.extent_in(space, dimension).get());
            origin.push(
                self.origin
                    .at(p)
                    .plus(step.coord(dimension).times(edge).cast::<u32>()),
            );
        }
        Lines {
            line: self.line,
            window: self.window.clone(),
            origin,
            loaded: comptime!(self.loaded.clone()),
            strides: comptime!(self.strides.clone()),
            lines: comptime!(self.lines),
            projection: comptime!(self.projection.clone()),
            field: comptime!(self.field),
            words: comptime!(self.words),
            read: comptime!(self.read),
        }
    }

    /// The value at `coords` of this window, one entry per dimension of the box, as `E`.
    /// The shuffle is the whole plane's, so a caller keeps its units converged around this.
    #[allow(dead_code)] // Reached through its expand, from [`Tile::scale_at`].
    pub fn read<E: Numeric>(&self, coords: &Coords<u32>) -> E {
        let rank = comptime!(self.loaded.rank());
        let line = box_line(
            self.origin.clone(),
            coords.clone(),
            comptime!(self.strides.clone()),
            rank,
        );
        let byte = self.origin.at(rank - 1).plus(coords.at(rank - 1));
        let per_word = comptime!(self.field.per_word() as u32);
        let place = word_field(byte, per_word);
        let held = match comptime!(self.read) {
            UnitRead::Shuffle => self.shuffled_word(line, place.word),
            UnitRead::PlaneShared => self.window_word(line, place.word),
        };
        let only = self.field_shifted_down(held, place.field);
        let field = comptime!(self.field);
        let decoder = Decoder::new(
            comptime!(Packing::Packed { field }),
            comptime!(DecodeSite::Registers),
        );
        decoder.decode_field::<E>(only)
    }
}

#[cube]
impl Lines {
    /// Lines the box holds.
    fn lines(&self) -> comptime_type!(usize) {
        comptime!(self.lines)
    }

    /// `held`, the line unit `unit` loaded, shared through the plane's window, which a
    /// plane-shared read holds.
    fn share_held(
        &mut self,
        held: Vector<u32, LW>,
        unit: u32,
        #[comptime] lines: usize,
        #[comptime] words: usize,
    ) {
        #[comptime]
        match &mut self.window {
            ComptimeOption::Some(window) => share_line(window, held, unit, lines, words),
            ComptimeOption::None => {}
        }
    }

    /// Read line `unit` of the box out of `src` into `held`, in `reads` reads of `served` values,
    /// `per_read` words each.
    #[allow(clippy::too_many_arguments)]
    fn gather_line<S: Numeric, WR: Size>(
        &self,
        src: &Tile,
        unit: u32,
        held: &mut Vector<u32, LW>,
        #[comptime] reads: usize,
        #[comptime] served: usize,
        #[comptime] per_read: usize,
    ) {
        let rank = comptime!(self.loaded.rank());
        let packing = src.packing();
        #[unroll]
        for r in 0..reads {
            // Coordinates along addressed dimensions, zero elsewhere, the read `r` along the
            // line.
            let mut at = CoordsDyn::new();
            #[unroll]
            for p in 0..rank - 1 {
                let stride = comptime!(self.strides[p]);
                if stride > 0 {
                    at.push(
                        unit.divided_by(comptime!(stride as u32))
                            .remainder(comptime!(self.loaded.extent_at(p) as u32)),
                    );
                } else {
                    at.push(0u32.runtime());
                }
            }
            at.push(comptime!(r as u32).runtime());
            let got = match comptime!(packing) {
                Packing::Packed { field: _ } => {
                    src.nd_words::<WR>(comptime!(Guard::Checked)).read(at)
                }
                Packing::Plain | Packing::Words { .. } => {
                    plain_words::<S, WR>(src, at, served, per_read)
                }
            };
            #[unroll]
            for j in 0..per_read {
                held.insert(r * per_read + j, got.extract(j));
            }
        }
    }

    /// Word `word` of line `line`, read from the window the plane shares.
    fn window_word(&self, line: u32, word: u32) -> u32 {
        let words = comptime!(self.words);
        #[comptime]
        match &self.window {
            ComptimeOption::Some(window) => {
                window[(line.times(comptime!(words as u32)).plus(word)) as usize]
            }
            ComptimeOption::None => panic!("Lines: no window was opened"),
        }
    }

    /// `held` with its field `field` shifted down to its lowest bits, where a word holds several.
    fn field_shifted_down(&self, held: u32, field: u32) -> u32 {
        // Shift the wanted field down first: decoding the whole word costs `per_word` decodes.
        let per_word = comptime!(self.field.per_word());
        let bits = comptime!(self.field.size_bits() as u32);
        if per_word > 1 {
            held >> field.times(bits)
        } else {
            held
        }
    }

    /// The word `word` of the line unit `line` holds, shuffled across the plane: `word` is
    /// runtime, so every word is shuffled and one kept.
    fn shuffled_word(&self, line: u32, word: u32) -> u32 {
        let words = comptime!(self.words);
        register_line_words(words);
        let mine = self.line[0usize];
        let mut got = Vector::<u32, LW>::empty();
        #[unroll]
        for j in 0..words {
            got.insert(j, plane_shuffle(mine.extract(j), line));
        }
        if words > 1 {
            got.extract_dynamic(word.cast::<usize>())
        } else {
            got.extract(0usize)
        }
    }
}

impl Lines {
    /// Each dimension of `loaded` counted in lines, and the total line count.
    fn line_strides(loaded: &Space, projection: &Projection) -> (Vec<usize>, usize) {
        let rank = loaded.rank();
        let mut strides = vec![0; rank];
        let mut lines = 1;
        #[allow(clippy::needless_range_loop)]
        for p in (0..rank - 1)
            .rev()
            .filter(|&p| projection.addresses(loaded.dimension_at(p)))
        {
            strides[p] = lines;
            lines *= loaded.extent_at(p);
        }
        (strides, lines)
    }
}

/// Where a value at `position` of a line lies among words of `per_word` fields each.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordField {
    /// The word of the line that holds the value.
    pub word: u32,
    /// The field of that word the value fills.
    pub field: u32,
}

/// The word and field the value at `position` of a line fills, `per_word` fields a word.
#[cube(harness)]
fn word_field(position: u32, #[comptime] per_word: u32) -> WordField {
    WordField {
        word: position.divided_by(per_word),
        field: position.remainder(per_word),
    }
}

/// The line of a box of `rank` dimensions that `coords` of a window at `origin` fall in, each
/// dimension but the line's counted in `strides` lines, zero where the box does not address it.
#[cube(harness)]
fn box_line(
    origin: Coords<u32>,
    coords: Coords<u32>,
    #[comptime] strides: Vec<usize>,
    #[comptime] rank: usize,
) -> u32 {
    let mut line = 0u32.runtime();
    // `#[unroll]` needs a range loop.
    #[allow(clippy::needless_range_loop)]
    #[unroll]
    for p in 0..rank - 1 {
        let stride = comptime!(strides[p] as u32);
        if stride > 0 {
            line = line.plus(origin.at(p).plus(coords.at(p)).times(stride));
        }
    }
    line
}

/// This plane's window of the shared memory every plane's `lines` lines of `words` words lie in.
#[cube]
fn plane_window(
    operand: &Tile,
    #[comptime] lines: usize,
    #[comptime] words: usize,
) -> ComptimeOption<Shared<[u32]>> {
    let planes = comptime!(plane_windows(
        &operand.placement().space,
        &operand.placement().levels
    ));
    let cells = lines * words;
    let span = plane_span(PLANE_POS, cells, cells);
    ComptimeOption::new_Some(
        Shared::<[u32]>::new_slice(cells * planes).map(|all| &all[span.start..span.end]),
    )
}

/// One read of `served` plain values at `at` of `src`, as the `per_read` words that hold their
/// bits.
#[cube]
fn plain_words<S: Numeric, WR: Size>(
    src: &Tile,
    at: CoordsDyn,
    #[comptime] served: usize,
    #[comptime] per_read: usize,
) -> Vector<u32, WR> {
    let size!(SV) = served;
    let values = src.nd_packed::<S, SV>(comptime!(Guard::Checked)).read(at);
    let mut bits = Vector::<u32, WR>::empty();
    #[unroll]
    for j in 0..per_read {
        bits.insert(j, u32::reinterpret(values.extract(j)));
    }
    bits
}

/// `held`, the line unit `unit` loaded, written into the plane's `window` where the box holds
/// that line, the plane then met so every unit reads every line.
#[cube]
fn share_line(
    window: &mut Shared<[u32]>,
    held: Vector<u32, LW>,
    unit: u32,
    #[comptime] lines: usize,
    #[comptime] words: usize,
) {
    if unit < comptime!(lines as u32) {
        store_line(window, held, unit, words);
    }
    sync_plane();
}

/// `held`, the line unit `unit` loaded, written at its place in `window`.
#[cube]
fn store_line(
    window: &mut Shared<[u32]>,
    held: Vector<u32, LW>,
    unit: u32,
    #[comptime] words: usize,
) {
    let base = (unit * comptime!(words as u32)) as usize;
    #[unroll]
    for j in 0..words {
        window[base + j] = held.extract(j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// The first values of a line fill the fields of its first word in turn.
    #[test]
    fn the_first_values_fill_the_first_word() {
        let place = word_field::harness::<TestRuntime>(3, 4);
        assert_eq!(place, WordField { word: 0, field: 3 });
    }

    /// A value past a whole word starts the next word's fields.
    #[test]
    fn a_value_past_a_word_starts_the_next() {
        let place = word_field::harness::<TestRuntime>(9, 4);
        assert_eq!(place, WordField { word: 2, field: 1 });
    }

    /// The window's origin and the coordinates add up along each dimension but the line's.
    #[test]
    fn a_line_counts_each_dimension_in_its_strides() {
        let line = box_line::harness::<TestRuntime>(vec![1, 2, 0], vec![0, 1, 5], vec![4, 1, 0], 3);
        assert_eq!(line, 7);
    }

    #[test]
    fn a_dimension_the_box_does_not_address_adds_nothing() {
        let line = box_line::harness::<TestRuntime>(vec![5, 2, 0], vec![5, 1, 0], vec![0, 1, 0], 3);
        assert_eq!(line, 3);
    }

    #[test]
    fn a_box_of_one_dimension_has_one_line() {
        assert_eq!(
            box_line::harness::<TestRuntime>(vec![3], vec![4], vec![0], 1),
            0
        );
    }

    /// A word of one field holds one value, which fills it whole.
    #[test]
    fn a_word_of_one_field_holds_one_value() {
        let place = word_field::harness::<TestRuntime>(6, 1);
        assert_eq!(place, WordField { word: 6, field: 0 });
    }
}
