//! Where a stage keeps each line of a block row ([`RowArrangement`]).

use cubecl::prelude::TensorMapSwizzle;

use super::swizzle::ChunkSwizzle;

/// How a [`Tiled`](crate::StageStorage::Tiled) block lays each row down, in 16-byte chunks.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
pub enum RowChunks {
    /// Each row one contiguous run, in order; readable by `cmma` and TMA.
    InOrder,
    /// Each row's chunks XOR-permuted by a row key; read by units addressing their own chunks, and by
    /// a plane group MMA through its descriptor.
    Swizzled,
    /// Each row in order followed by one unused chunk, so rows start on distinct banks.
    Padded,
}

impl RowChunks {
    /// Bytes one chunk holds: the widest read one unit issues.
    pub const CHUNK_BYTES: usize = 16;

    /// Bytes a stage's buffer starts on at least: one pass over the banks, the period the
    /// chunks' swizzle repeats on. A chunk is not enough. The copy engine moves a stage's lines
    /// 16 bytes a unit (`cp.async`), and into a stage that starts mid-sector each copy is split,
    /// so every global sector it reads is fetched twice.
    pub const STAGE_ALIGNMENT_BYTES: usize = 128;
}

/// Bytes one physical line of a buffer holds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LineBytes(pub usize);

/// Where a stage keeps each line of its innermost block's rows, resolved from [`RowChunks`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RowArrangement {
    /// Each row one run, the next right after it: line `i` sits at offset `i`.
    InOrder,
    /// In order, each row's chunks permuted ([`ChunkSwizzle`]).
    Swizzled(ChunkSwizzle),
    /// Each row followed by `lines` unread lines, so each row starts further round the banks.
    Padded { lines: usize },
}

impl RowArrangement {
    /// Resolves `chunks` for a stage of line `extents`, its innermost block's `block_axes` last:
    /// swizzled rows span the block's innermost axis and those [`ChunkSwizzle`] merges beside it,
    /// padded ones its innermost axis.
    pub fn new(chunks: RowChunks, extents: &[usize], line: LineBytes, block_axes: usize) -> Self {
        match chunks {
            RowChunks::InOrder => Self::InOrder,
            RowChunks::Swizzled => {
                ChunkSwizzle::new(extents, line, block_axes).map_or(Self::InOrder, Self::Swizzled)
            }
            RowChunks::Padded => padded_rows(extents, line),
        }
    }

    /// Whether a row is followed by padding, so line `i` is not at offset `i`.
    pub fn is_pitched(&self) -> bool {
        match self {
            Self::InOrder | Self::Swizzled(_) => false,
            Self::Padded { .. } => true,
        }
    }

    /// Whether each row is one run a stride after the previous one.
    pub fn rows_are_runs(&self) -> bool {
        match self {
            Self::InOrder | Self::Padded { .. } => true,
            Self::Swizzled(_) => false,
        }
    }

    /// The swizzle a TMA descriptor lands a box's rows with, so they sit as this stage keeps them:
    /// none for rows in order, the engine's own for a swizzled row of one span
    /// ([`ChunkSwizzle::tma`]).
    ///
    /// # Errors
    ///
    /// Padded rows, which a box lands dense, and a swizzled row longer than the engine swizzles.
    pub fn tma_swizzle(&self) -> Result<TensorMapSwizzle, &'static str> {
        match self {
            Self::InOrder => Ok(TensorMapSwizzle::None),
            Self::Swizzled(swizzle) => swizzle
                .tma()
                .ok_or("a swizzled row longer than 128 bytes, which no descriptor swizzle spans"),
            Self::Padded { .. } => Err("padded rows, which a descriptor lands dense"),
        }
    }

    /// Panics unless the rows are in order; `reader` and `why` go in the message.
    pub fn assert_in_order(&self, reader: &str, why: &str) {
        assert!(
            *self == Self::InOrder,
            "{reader}: {why}, so a {self:?} stage cannot be read by it; stage it RowChunks::InOrder"
        );
    }

    /// Panics if the rows are swizzled; `reader` goes in the message.
    pub fn assert_rows_are_runs(&self, reader: &str) {
        assert!(
            self.rows_are_runs(),
            "{reader}: a swizzled stage keeps a row's chunks out of order, so a fragment API \
             reading rows off a pointer and a stride (cmma) cannot read it; stage it as \
             ProductStep::stage_storage arranges it, or RowChunks::InOrder or RowChunks::Padded"
        );
    }

    /// Lines of padding after each row.
    pub fn padding(&self) -> usize {
        match self {
            Self::InOrder | Self::Swizzled(_) => 0,
            Self::Padded { lines } => *lines,
        }
    }

    /// The swizzle moving a block row's lines, if any.
    pub fn swizzle(&self) -> Option<ChunkSwizzle> {
        match self {
            Self::Swizzled(swizzle) => Some(*swizzle),
            Self::InOrder | Self::Padded { .. } => None,
        }
    }
}

/// Padded rows for a stage of line `extents`: in order where a row is one chunk, which no padding
/// moves round the banks.
fn padded_rows(extents: &[usize], line: LineBytes) -> RowArrangement {
    let row_bytes = extents.last().copied().unwrap_or(0) * line.0;
    if row_bytes <= RowChunks::CHUNK_BYTES.max(line.0) {
        RowArrangement::InOrder
    } else {
        RowArrangement::Padded {
            lines: RowChunks::CHUNK_BYTES.div_ceil(line.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn swizzled() -> RowArrangement {
        RowArrangement::new(RowChunks::Swizzled, &[16, 4], LineBytes(16), 2)
    }

    fn padded() -> RowArrangement {
        RowArrangement::new(RowChunks::Padded, &[16, 4], LineBytes(16), 2)
    }

    #[test]
    #[should_panic(expected = "stage it RowChunks::InOrder")]
    fn a_dense_reader_refuses_a_swizzled_stage() {
        RowArrangement::InOrder.assert_in_order("reader", "why");
        swizzled().assert_in_order("reader", "why");
    }

    #[test]
    #[should_panic(expected = "stage it RowChunks::InOrder")]
    fn a_dense_reader_refuses_a_padded_stage() {
        padded().assert_in_order("reader", "why");
    }

    #[test]
    #[should_panic(expected = "a swizzled stage keeps a row's chunks out of order")]
    fn a_fragment_api_refuses_a_swizzled_stage() {
        RowArrangement::InOrder.assert_rows_are_runs("cmma");
        padded().assert_rows_are_runs("cmma");
        swizzled().assert_rows_are_runs("cmma");
    }

    #[test]
    fn a_request_resolves_against_the_rows_it_lays_down() {
        let extents = [2, 16, 4];
        assert_eq!(
            RowArrangement::new(RowChunks::InOrder, &extents, LineBytes(16), 3),
            RowArrangement::InOrder
        );
        assert!(matches!(
            RowArrangement::new(RowChunks::Swizzled, &extents, LineBytes(16), 3),
            RowArrangement::Swizzled(_)
        ));
        assert_eq!(
            RowArrangement::new(RowChunks::Padded, &extents, LineBytes(16), 3),
            RowArrangement::Padded { lines: 1 }
        );
        assert_eq!(
            RowArrangement::new(RowChunks::Padded, &[16, 1], LineBytes(16), 2),
            RowArrangement::InOrder
        );
        assert_eq!(
            RowArrangement::new(RowChunks::Padded, &[16, 16], LineBytes(4), 2),
            RowArrangement::Padded { lines: 4 }
        );
        assert_eq!(
            RowArrangement::new(RowChunks::Padded, &[16, 4], LineBytes(32), 2),
            RowArrangement::Padded { lines: 1 }
        );
    }
}
