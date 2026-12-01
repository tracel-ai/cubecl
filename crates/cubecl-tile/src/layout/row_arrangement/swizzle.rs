//! Where a [`RowChunks::Swizzled`] stage keeps each line of a block row ([`ChunkSwizzle`]).

use cubecl::prelude::*;

use crate::*;

/// The XOR chunk swizzle a [`RowChunks::Swizzled`] stage resolves to: a line's chunk is
/// `XORed` with a key read off its row, so rows read together start on distinct banks.
///
/// A row is the block's innermost axis, and the axes before it the block holds whole while the
/// row stays within one bank period: a block split along `K` into `(KB, KI)` keeps its blocks of
/// `K` side by side as one row, as a box over the matrix it splits lands them, and its rows are
/// keyed on the axis before them, the rows a fragment reads together.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ChunkSwizzle {
    /// The first of the physical axes a block row's lines span, the last of them the innermost.
    line_axis: usize,
    /// Physical axes a block row's lines span: the innermost, and those merged before it.
    span: usize,
    /// Lines a block row holds along each axis it spans, outermost first; `1` past its span.
    span_lines: [usize; Self::MAX_SPAN],
    /// Lines one chunk holds.
    lines_per_chunk: usize,
    /// Consecutive rows taking one key: the rows one bank period holds.
    rows_per_key: usize,
    /// How many keys the rows cycle through, a power of two dividing the row's chunks.
    keys: usize,
    /// Chunks one block row holds.
    row_chunks: usize,
    /// Bytes one chunk holds: a line where that is wider than a bank chunk.
    chunk_bytes: usize,
}

impl ChunkSwizzle {
    /// Bytes one pass over every bank covers: 32 banks of four bytes.
    const BANK_PERIOD_BYTES: usize = 128;

    /// Physical axes one block row spans at most.
    const MAX_SPAN: usize = 3;

    /// Rows the keys repeat within, whatever the row's length: every row's period of keys divides
    /// it.
    pub const ROWS_PER_PERIOD: usize = Self::BANK_PERIOD_BYTES / RowChunks::CHUNK_BYTES;

    /// The swizzle of a stage with line `extents`, its innermost block's `block_axes` last, `None`
    /// where there is nothing to permute. A row spans the innermost axis, and each axis before it
    /// whose lines fit one bank period with the row's, leaving the block an axis of rows.
    pub fn new(extents: &[usize], line: LineBytes, block_axes: usize) -> Option<Self> {
        let LineBytes(line_bytes) = line;
        let rank = extents.len();
        assert!(
            rank >= 2,
            "ChunkSwizzle: a swizzled stage permutes the chunks of a row, and a rank-{rank} stage \
             has no rows"
        );
        assert!(
            line_bytes.is_power_of_two(),
            "ChunkSwizzle: a {line_bytes}-byte line does not tile a chunk"
        );
        let chunk_bytes = RowChunks::CHUNK_BYTES.max(line_bytes);
        let lines_per_chunk = chunk_bytes / line_bytes;
        let mut span = 1;
        let mut row_lines = extents[rank - 1];
        while span < Self::MAX_SPAN && span + 1 < block_axes.min(rank) {
            let next = extents[rank - 1 - span];
            if next < 2 || row_lines * next * line_bytes > Self::BANK_PERIOD_BYTES {
                break;
            }
            row_lines *= next;
            span += 1;
        }
        let mut span_lines = [1; Self::MAX_SPAN];
        for (s, lines) in span_lines.iter_mut().enumerate().take(span) {
            *lines = extents[rank - span + s];
        }
        if row_lines * line_bytes <= chunk_bytes || !row_lines.is_multiple_of(lines_per_chunk) {
            return None;
        }
        let chunks = row_lines / lines_per_chunk;
        let period_chunks = Self::BANK_PERIOD_BYTES / chunk_bytes;
        // A key below the largest power of two dividing the row's chunks flips only the bits
        // below it, so it moves a chunk within its aligned group and never past the row's end:
        // a row of twelve chunks, as a head dim of 96 `f16` values is, cycles four keys.
        let keys = (1 << chunks.trailing_zeros()).min(period_chunks);
        if keys < 2 {
            return None;
        }
        Some(Self {
            line_axis: rank - span,
            span,
            span_lines,
            lines_per_chunk,
            rows_per_key: (period_chunks / chunks).max(1),
            keys,
            row_chunks: chunks,
            chunk_bytes,
        })
    }

    /// The swizzle a TMA descriptor applies to land a box's rows where this one keeps them, where
    /// one does: a row of one 32, 64 or 128-byte span. The engine XORs a row's chunk with the
    /// address bits above the bank period, which for such a row are the row's own bits this
    /// swizzle keys on, provided the stage starts on a span of the bank period's rows
    /// (the TMA stage alignment). A longer row has no descriptor
    /// swizzle: the engine's spans stop at 128 bytes. Neither has one of lines wider than the 16
    /// bytes the engine moves together.
    pub fn tma(&self) -> Option<TensorMapSwizzle> {
        if self.chunk_bytes != RowChunks::CHUNK_BYTES {
            return None;
        }
        match self.row_chunks * RowChunks::CHUNK_BYTES {
            32 => Some(TensorMapSwizzle::B32),
            64 => Some(TensorMapSwizzle::B64),
            128 => Some(TensorMapSwizzle::B128),
            _ => None,
        }
    }

    /// The physical axis holding a block's rows, whose coordinate keys the swizzle: the one
    /// before the row's lines.
    pub fn row_axis(&self) -> usize {
        self.line_axis - 1
    }

    /// The first of the physical axes a block row's lines span, whose coordinates the swizzle
    /// moves.
    pub fn line_axis(&self) -> usize {
        self.line_axis
    }

    /// Physical axes a block row's lines span: the innermost, and those merged before it.
    pub fn span(&self) -> usize {
        self.span
    }

    /// Lines a block row holds along the `s`-th axis it spans, outermost first.
    pub fn span_lines(&self, s: usize) -> usize {
        self.span_lines[s]
    }
}

/// Where line `line` of block row `row` is kept under `swizzle`; its own inverse.
#[cube(harness)]
pub fn swizzled_line(#[comptime] swizzle: ChunkSwizzle, line: u32, row: u32) -> u32 {
    let key = row
        .divided_by(comptime!(swizzle.rows_per_key as u32).runtime())
        .remainder(comptime!(swizzle.keys as u32).runtime());
    line ^ key.times(comptime!(swizzle.lines_per_chunk as u32).runtime())
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// Swizzles of rows short and long, of a power of two of chunks or not, of lines narrower
    /// and wider than a chunk, one TMA span long or longer, and of blocks of `K` merged into one
    /// row.
    fn swizzles() -> impl Iterator<Item = ChunkSwizzle> {
        let stages: [(&[usize], usize, usize); 13] = [
            (&[16, 16], 4, 2),
            (&[16, 96], 2, 2),
            (&[16, 48], 2, 2),
            (&[16, 12], 16, 2),
            (&[64, 16], 2, 2),
            (&[64, 2], 16, 2),
            (&[64, 32], 2, 2),
            (&[64, 64], 2, 2),
            (&[64, 8], 16, 2),
            (&[64, 128], 2, 2),
            (&[64, 4], 32, 2),
            (&[64, 4, 2], 16, 3),
            (&[64, 4, 1], 8, 3),
        ];
        stages
            .into_iter()
            .filter_map(|(extents, line_bytes, block_axes)| {
                ChunkSwizzle::new(extents, LineBytes(line_bytes), block_axes)
            })
    }

    /// Lines one block row of `swizzle` holds.
    fn row_lines(swizzle: &ChunkSwizzle) -> u32 {
        (swizzle.row_chunks * swizzle.lines_per_chunk) as u32
    }

    /// Where the TMA engine lands line `line` of row `row` under `swizzle`'s descriptor swizzle:
    /// CUTLASS's `Swizzle<B, 4, 3>`, the 16-byte chunk bits `XORed` with the address bits above
    /// the 128-byte bank period.
    fn tma_line(swizzle: &ChunkSwizzle, line: u32, row: u32) -> u32 {
        let lines_per_chunk = swizzle.lines_per_chunk as u32;
        let chunk = (line / lines_per_chunk) as usize;
        let address = (row as usize * swizzle.row_chunks + chunk) * RowChunks::CHUNK_BYTES;
        let key = (address >> 7) & ((1 << swizzle.row_chunks.trailing_zeros()) - 1);
        (chunk ^ key) as u32 * lines_per_chunk + line % lines_per_chunk
    }

    /// Where `swizzle` keeps line `line` of block row `row`, as the kernel places it.
    fn line_of(swizzle: &ChunkSwizzle, line: usize, row: usize) -> usize {
        swizzled_line::harness::<TestRuntime>(*swizzle, line as u32, row as u32) as usize
    }

    /// The byte a line starts at, within its bank period.
    fn bank_offset(
        swizzle: &ChunkSwizzle,
        line_bytes: usize,
        row_lines: usize,
        row: usize,
    ) -> usize {
        let line = line_of(swizzle, 0, row);
        (row * row_lines + line) * line_bytes % ChunkSwizzle::BANK_PERIOD_BYTES
    }

    /// Eight rows of a 64-byte block start on distinct 16-byte bank slots.
    #[test]
    fn eight_rows_of_a_64_byte_block_start_on_distinct_banks() {
        let swizzle = ChunkSwizzle::new(&[2, 16, 4], LineBytes(16), 3).unwrap();
        let mut slots: Vec<usize> = (0..8)
            .map(|row| bank_offset(&swizzle, 16, 4, row))
            .collect();
        slots.sort();
        slots.dedup();
        assert_eq!(slots.len(), 8);
    }

    #[test]
    fn rows_short_and_long_start_on_distinct_banks() {
        for (row_lines, line_bytes) in [(2, 16), (16, 16), (8, 8), (16, 4)] {
            let swizzle = ChunkSwizzle::new(&[16, row_lines], LineBytes(line_bytes), 2)
                .expect("a row of several chunks is swizzled");
            let rows = ChunkSwizzle::BANK_PERIOD_BYTES / RowChunks::CHUNK_BYTES;
            let mut slots: Vec<usize> = (0..rows)
                .map(|row| {
                    bank_offset(&swizzle, line_bytes, row_lines, row) / RowChunks::CHUNK_BYTES
                })
                .collect();
            slots.sort();
            slots.dedup();
            assert_eq!(slots.len(), rows, "{row_lines} lines of {line_bytes} bytes");
        }
    }

    /// [`swizzled_line`] once and twice: a line stays in its row and in its place in its chunk,
    /// and the swizzle is its own inverse, so it permutes each row a chunk at a time. A swizzle
    /// the TMA engine has a descriptor for lands each line where the engine does.
    #[cube(harness)]
    fn swizzled_line_twice(#[comptime] swizzle: ChunkSwizzle, line: u32, row: u32) -> (u32, u32) {
        let moved = swizzled_line(swizzle, line, row);
        (moved, swizzled_line(swizzle, moved, row))
    }

    check!(name = a_swizzle_permutes_each_row_within_its_chunks, swizzled_line_twice,
    comptime(swizzle in swizzles()),
    line in 0..row_lines(&swizzle),
    row in 0..64u32,
    holds = |(moved, back)| {
        let lines_per_chunk = swizzle.lines_per_chunk as u32;
        back == line
            && moved < row_lines(&swizzle)
            && moved % lines_per_chunk == line % lines_per_chunk
    });

    check!(name = a_tma_swizzle_lands_where_the_engine_does, swizzled_line_twice,
        comptime(swizzle in swizzles()),
        line in 0..row_lines(&swizzle),
        row in 0..64u32,
        requires = swizzle.tma().is_some(),
        holds = |(moved, _)| moved == tma_line(&swizzle, line, row));

    /// A row cycles the keys the largest power of two dividing its chunks allows: four for the
    /// twelve chunks of a head dim of 96 `f16` values, two for the six of 48.
    #[test]
    fn a_row_cycles_the_keys_its_chunks_allow() {
        for (row_lines, line_bytes, keys) in [(16, 4, 4), (96, 2, 4), (48, 2, 2), (12, 16, 4)] {
            let swizzle = ChunkSwizzle::new(&[16, row_lines], LineBytes(line_bytes), 2).unwrap();
            assert_eq!(
                swizzle.keys, keys,
                "{row_lines} lines of {line_bytes} bytes"
            );
        }
    }

    /// A row of an odd count of chunks has no key to cycle, and one that ends mid-chunk no whole
    /// chunks to move: both stay in order.
    #[test]
    fn a_row_no_xor_permutes_is_left_in_order() {
        assert!(ChunkSwizzle::new(&[16, 24], LineBytes(2), 2).is_none());
        assert!(ChunkSwizzle::new(&[16, 100], LineBytes(2), 2).is_none());
    }

    /// A row of one 32, 64 or 128-byte span has the descriptor swizzle the TMA engine lands it
    /// with, which the check of `swizzled_line_twice` holds it to; a longer row has none, nor one of
    /// lines wider than the chunks the engine moves.
    #[test]
    fn a_row_of_one_tma_span_has_its_descriptor_swizzle() {
        for (row_lines, line_bytes, mode) in [
            (16, 2, Some(TensorMapSwizzle::B32)),
            (2, 16, Some(TensorMapSwizzle::B32)),
            (32, 2, Some(TensorMapSwizzle::B64)),
            (64, 2, Some(TensorMapSwizzle::B128)),
            (8, 16, Some(TensorMapSwizzle::B128)),
            (128, 2, None),
            (4, 32, None),
        ] {
            let swizzle = ChunkSwizzle::new(&[64, row_lines], LineBytes(line_bytes), 2).unwrap();
            assert_eq!(
                swizzle.tma(),
                mode,
                "{row_lines} lines of {line_bytes} bytes"
            );
        }
    }

    /// A stage of K-major rows one TMA span long lies as a plane group MMA reads a tile under the
    /// same swizzle, so a descriptor over the stage reads what the TMA engine landed.
    #[test]
    fn a_tma_span_row_is_the_plane_group_mma_tile() {
        use cubecl::wgmma::{Major, Swizzle, WgmmaTileLayout};

        const F16_BYTES: usize = 2;
        for (row_bytes, swizzle) in [(32, Swizzle::B32), (64, Swizzle::B64), (128, Swizzle::B128)] {
            let row_lines = row_bytes / F16_BYTES;
            let stage = ChunkSwizzle::new(&[64, row_lines], LineBytes(F16_BYTES), 2).unwrap();
            let tile = WgmmaTileLayout {
                major: Major::K,
                swizzle,
                rows: 64,
                k: row_lines,
            };
            assert_eq!(tile.validate(F16_BYTES), Ok(()), "{tile:?}");
            for row in 0..64 {
                for k in 0..row_lines {
                    assert_eq!(
                        row * row_lines + line_of(&stage, k, row),
                        tile.offset(row, k, F16_BYTES),
                        "{row_bytes}-byte rows, row {row}, k {k}"
                    );
                }
            }
        }
    }

    /// A block split along `K` into `(KB, KI)` keeps its blocks of `K` side by side as one row,
    /// keyed on the rows before them: four blocks of sixteen `f16` values are one 128-byte row,
    /// swizzled as the TMA engine lands a box of the matrix they split (the check of
    /// `swizzled_line_twice` holds its lines to the engine's); four blocks of two
    /// 4-byte words are one 32-byte row. A row past a bank period merges no further.
    #[test]
    fn blocks_of_k_side_by_side_are_one_row() {
        let f16 = ChunkSwizzle::new(&[64, 4, 2], LineBytes(16), 3).unwrap();
        assert_eq!((f16.row_axis(), f16.line_axis(), f16.span()), (0, 1, 2));
        assert_eq!(f16.tma(), Some(TensorMapSwizzle::B128));
        let words = ChunkSwizzle::new(&[64, 4, 1], LineBytes(8), 3).unwrap();
        assert_eq!((words.row_axis(), words.span()), (0, 2));
        assert_eq!(words.tma(), Some(TensorMapSwizzle::B32));
        let long = ChunkSwizzle::new(&[16, 4, 8], LineBytes(16), 3).unwrap();
        assert_eq!((long.row_axis(), long.span()), (1, 1));
        // A block of one axis has no row to key on, so nothing merges into one.
        assert!(ChunkSwizzle::new(&[4, 2], LineBytes(16), 1).is_some_and(|s| s.span() == 1));
    }

    #[test]
    fn a_row_of_one_chunk_is_left_in_order() {
        assert!(ChunkSwizzle::new(&[16, 1], LineBytes(16), 2).is_none());
        assert!(ChunkSwizzle::new(&[16, 2], LineBytes(8), 2).is_none());
        assert!(ChunkSwizzle::new(&[16, 4], LineBytes(128), 2).is_none());
    }
}
