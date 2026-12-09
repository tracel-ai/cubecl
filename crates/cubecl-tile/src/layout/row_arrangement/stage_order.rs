//! The order in which a shared-memory stage lays its axes down ([`StageOrder`]).

use crate::space::dimension::Dimension;

/// The order in which a shared-memory stage lays its axes down.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StageOrder {
    /// The order of the stage's Space, as the source holds it: its last dimension innermost.
    AsSource,
    /// The order of the stage's Space with `dimension`, the one a contraction sums the operand
    /// along, moved innermost, one value a line: the run of it a fragment's lane holds lies
    /// contiguous whatever the source's order. Its fill reads blocks of consecutive source lines
    /// along `dimension`, transposes each in registers, and stores each column with one store of
    /// at most `run` values, the widest that divides the stage's rows
    /// (`stored_run`). Only the Lowering lays a stage in this order
    /// ([`StageStorage::ordered_for_fragments`](crate::StageStorage::ordered_for_fragments)).
    #[non_exhaustive]
    AlongRun { dimension: Dimension, run: usize },
}

impl StageOrder {
    /// The bytes one store of a fill transposing into a stage laid along a run writes, widest
    /// first: a chunk ([`RowChunks::CHUNK_BYTES`](super::base::RowChunks::CHUNK_BYTES)), then half
    /// and a quarter of one.
    const STORED_RUN_BYTES: [usize; 3] = [16, 8, 4];

    /// The values one line of a stage laid in this order holds, its source served `source_width`
    /// wide: the source's width in the source's order, one value where each source line's values
    /// are laid apart.
    pub(crate) fn line_width(self, source_width: usize) -> usize {
        match self {
            StageOrder::AsSource => source_width,
            StageOrder::AlongRun { .. } => 1,
        }
    }

    /// The values of `elem_bits` bits each store of a transposing fill writes along a run whose
    /// rows are `edge` values long: the widest of [`STORED_RUN_BYTES`](Self::STORED_RUN_BYTES)
    /// that holds at least two values and divides the row, so no store crosses a row or its
    /// padding. `None` where none does: the fill would store values one at a time, so the stage
    /// keeps its source's order.
    pub(crate) fn stored_run(elem_bits: usize, edge: usize) -> Option<usize> {
        Self::STORED_RUN_BYTES
            .into_iter()
            .map(|bytes| bytes * 8 / elem_bits)
            .find(|&run| run >= 2 && edge >= run && edge.is_multiple_of(run))
    }
}
