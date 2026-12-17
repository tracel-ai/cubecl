//! What an operand's index table entry places ([`Indexing`]), validated against its [`TileSpec`].

use crate::layout::projection::{Projection, Witness};
use crate::operand::decline::Decline;
use crate::space::dimension::Dimension;
use crate::space::partition::level::Level;

use super::base::TileSpec;

/// What an operand's table entry places. The table's own axes are its keys
/// ([`TileTensorLaunch::indexed`](crate::TileTensorLaunch::indexed)).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Indexing {
    /// The entry is the operand's coordinate along `dimension`, which no level may cut: each row's
    /// expert, keyed by the row; each tile's group, keyed by the row dimension a level cuts in
    /// tiles. The dimension is one wide below it, so a contraction sees one slab. An entry past the
    /// dimension names nothing: the tile holds nothing to walk ([`Region::walk_within`](crate::Region::walk_within)), and a
    /// read of it outside a walk reads the last coordinate, unless the operand checks the dimension
    /// with [`Boundary::Zero`](crate::kind::Boundary::Zero), where it reads zero.
    Coordinate(Dimension),
    /// The entry is where the operand's run along `dimension` ends, and the one before it along the
    /// key where it starts (`0` for the first): each group's rows packed end to end, the table
    /// their cumulative ends. The operand reads zero past the run, and a walk over its window along
    /// `dimension` steps the run alone where the dimension is dynamic. A run that ends before it
    /// starts is empty, and holds nothing to walk. No level at or above the key's may cut
    /// `dimension`.
    Run(Dimension),
}

impl Indexing {
    /// The dimension the entry places.
    pub fn dimension(&self) -> Dimension {
        match self {
            Indexing::Coordinate(dimension) | Indexing::Run(dimension) => *dimension,
        }
    }
}

impl Indexing {
    /// What an operand of `values` owes an index keyed by `keys`, checked as the table is bound.
    ///
    /// # Errors
    ///
    /// The [`Decline`] naming the first rule the statement breaks.
    pub(crate) fn validate(
        &self,
        values: &TileSpec,
        width: usize,
        keys: &[Dimension],
    ) -> Result<(), Decline> {
        let dimension = self.dimension();
        if !values.dimensions().contains(&dimension) {
            return Err(Decline::IndexOfADimensionNotSpanned(dimension));
        }
        if keys.is_empty() || keys.contains(&dimension) {
            return Err(Decline::IndexKeyedByItsDimension(dimension));
        }
        if matches!(self, Indexing::Run(_)) && keys.len() != 1 {
            return Err(Decline::RunKeyedByMany(keys.len()));
        }
        self.places(values, width)
    }

    /// What an operand bound `width` values a line owes where an entry moves its window, the
    /// values' or a scale's spanning the placed dimension: a buffer that is not paged, one axis of
    /// which is the dimension alone, read one value a line where that axis is the innermost, since
    /// an entry is an element and a line would straddle two. A coordinate moves that one axis by its
    /// stride, so the buffer may be storage-tiled along its other axes, as a stack of matrices
    /// stored in tiles is, slab by slab; no stored tile may span the dimension. A run is placed over
    /// a buffer's labelled axes alone, as [`Tile::within`](crate::Tile::within) places, never a storage-tiled one.
    ///
    /// # Errors
    ///
    /// The [`Decline`] naming the first rule `spec` breaks.
    pub(crate) fn places(&self, spec: &TileSpec, width: usize) -> Result<(), Decline> {
        let projection = &spec.projection();
        if spec.paging().is_some() || self.meets_stated_layout(spec) {
            return Err(Decline::IndexOfAStatedLayout);
        }
        let Some(axis) = placed_axis(projection, self.dimension()) else {
            return Err(Decline::IndexOfAStatedLayout);
        };
        if axis + 1 == projection.physical_rank() && (width > 1 || !spec.packing().as_stored()) {
            Err(Decline::IndexAlongALine(self.dimension()))
        } else {
            Ok(())
        }
    }

    /// Where in `levels` the table is read: the first level that cuts a key, which must cut them
    /// all, and below which (for a run, at or above which) no level cuts the placed dimension;
    /// `None` where no level cuts the keys, which are then one tile, read as the tile is served.
    ///
    /// # Errors
    ///
    /// The [`Decline`] naming the first rule the nest breaks.
    pub(crate) fn read_at(
        &self,
        keys: &[Dimension],
        levels: &[Level],
    ) -> Result<Option<usize>, Decline> {
        let cuts = |level: &Level, dimension: Dimension| level.count(dimension).is_some();
        let at = levels
            .iter()
            .position(|level| keys.iter().any(|&key| cuts(level, key)));
        if let Some(at) = at
            && !keys.iter().all(|&key| cuts(&levels[at], key))
        {
            return Err(Decline::IndexKeysCutApart(keys.to_vec()));
        }
        let dimension = self.dimension();
        if self.placed_by_a_level(levels, at) {
            Err(Decline::IndexedDimensionCut(dimension))
        } else {
            Ok(at)
        }
    }

    /// The dimension a run places, none for a coordinate.
    pub(crate) fn run_dimension(&self) -> Option<Dimension> {
        match self {
            Indexing::Run(dimension) => Some(*dimension),
            Indexing::Coordinate(_) => None,
        }
    }

    /// Whether `spec` states a layout of its own along what this places: a stored tile spanning
    /// the placed dimension for a coordinate; for a run, any storage tiling or gather.
    fn meets_stated_layout(&self, spec: &TileSpec) -> bool {
        let projection = &spec.projection();
        match self {
            Indexing::Coordinate(dimension) => {
                spec.stored_tiles().iter().any(|&(d, _)| d == *dimension)
            }
            Indexing::Run(_) => {
                projection.is_tiled() || !spec.stored_tiles().is_empty() || !projection.is_direct()
            }
        }
    }

    /// Whether a level of `levels` cuts the placed dimension: any for a coordinate, for a run one
    /// at or above `at`, the level the table is read at.
    fn placed_by_a_level(&self, levels: &[Level], at: Option<usize>) -> bool {
        let dimension = self.dimension();
        let cuts = |level: &Level| level.count(dimension).is_some();
        match (self, at) {
            (Indexing::Coordinate(_), _) => levels.iter().any(cuts),
            (Indexing::Run(_), Some(at)) => levels[..=at].iter().any(cuts),
            (Indexing::Run(_), None) => false,
        }
    }
}

/// The buffer axis that is `dimension` alone, which an entry moves the window along.
pub(crate) fn placed_axis(projection: &Projection, dimension: Dimension) -> Option<usize> {
    Witness::new(projection, dimension).map(|witness| witness.axis())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::paging::Paging;
    use crate::layout::projection::PhysicalAxisMap;
    use crate::operand::packing::Field;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const EXPERT: Dimension = Dimension(3);

    fn rows_per_tile(tile: usize) -> Level {
        Level::every(&[(M, tile)])
    }

    #[test]
    fn a_table_is_read_at_the_first_level_cutting_its_keys() {
        let levels = [Level::every(&[(N, 4)]), rows_per_tile(2), rows_per_tile(1)];
        let read = Indexing::Coordinate(EXPERT).read_at(&[M], &levels);
        assert_eq!(read, Ok(Some(1)));
    }

    /// No level cuts the keys, so they are one tile: the table's first entry is the one, read as
    /// the tile is served, as a grouped product of a single group reads its one run.
    #[test]
    fn a_table_no_level_cuts_is_read_as_the_tile_is_served() {
        let levels = [Level::every(&[(N, 4)])];
        let read = Indexing::Coordinate(EXPERT).read_at(&[M], &levels);
        assert_eq!(read, Ok(None));
        let walked = [Level::every(&[(K, 4)])];
        assert_eq!(Indexing::Run(K).read_at(&[M], &walked), Ok(None));
    }

    #[test]
    fn keys_cut_at_two_levels_are_refused() {
        let levels = [rows_per_tile(1), Level::every(&[(N, 1)])];
        let read = Indexing::Coordinate(EXPERT).read_at(&[M, N], &levels);
        assert_eq!(read, Err(Decline::IndexKeysCutApart(vec![M, N])));
    }

    #[test]
    fn a_coordinate_a_level_cuts_is_refused() {
        let levels = [rows_per_tile(1), Level::every(&[(EXPERT, 1)])];
        let read = Indexing::Coordinate(EXPERT).read_at(&[M], &levels);
        assert_eq!(read, Err(Decline::IndexedDimensionCut(EXPERT)));
    }

    /// A run is placed whole: a level cutting its dimension at or above the key's would have cut a
    /// window the run has not placed yet.
    #[test]
    fn a_run_cut_before_it_is_placed_is_refused() {
        let above = [rows_per_tile(2), Level::every(&[(EXPERT, 1)])];
        assert_eq!(
            Indexing::Run(M).read_at(&[EXPERT], &above),
            Err(Decline::IndexedDimensionCut(M))
        );
    }

    /// Below the key's level, the run is what a level cutting its dimension walks.
    #[test]
    fn a_run_cut_after_it_is_placed_is_read() {
        let below = [Level::every(&[(EXPERT, 1)]), rows_per_tile(2)];
        assert_eq!(Indexing::Run(M).read_at(&[EXPERT], &below), Ok(Some(0)));
    }

    #[test]
    fn a_coordinate_keyed_by_itself_is_refused() {
        let spec = TileSpec::direct(&[EXPERT, K, N]);
        let refused = Indexing::Coordinate(EXPERT).validate(&spec, 1, &[EXPERT]);
        assert_eq!(refused, Err(Decline::IndexKeyedByItsDimension(EXPERT)));
        let unkeyed = Indexing::Coordinate(EXPERT).validate(&spec, 1, &[]);
        assert_eq!(unkeyed, Err(Decline::IndexKeyedByItsDimension(EXPERT)));
    }

    #[test]
    fn a_paged_operand_is_refused() {
        let mut spec = TileSpec::direct(&[EXPERT, K, N]);
        *spec.paging_mut() = Some(Paging {
            sequence: EXPERT,
            position: K,
            page_position_count: 4,
        });
        let refused = Indexing::Coordinate(EXPERT).validate(&spec, 1, &[M]);
        assert_eq!(refused, Err(Decline::IndexOfAStatedLayout));
    }

    /// The innermost axis may be placed where the operand reads it one value a line: a run along
    /// the rows of a transposed operand.
    #[test]
    fn the_innermost_axis_is_placed_one_value_a_line() {
        let spec = TileSpec::direct(&[N, K]);
        assert_eq!(Indexing::Run(K).validate(&spec, 1, &[M]), Ok(()));
    }

    /// Read in wider lines, a line along the innermost axis would straddle two entries.
    #[test]
    fn the_innermost_axis_read_in_wide_lines_is_refused() {
        let spec = TileSpec::direct(&[N, K]);
        assert_eq!(
            Indexing::Run(K).validate(&spec, 4, &[M]),
            Err(Decline::IndexAlongALine(K))
        );
    }

    /// Packed, a word along the innermost axis would straddle two entries.
    #[test]
    fn the_innermost_axis_of_a_packed_operand_is_refused() {
        let packed =
            TileSpec::direct(&[N, K]).packed(Field::from(cubecl::quant::scheme::QuantValue::Q8S));
        assert_eq!(
            Indexing::Run(K).validate(&packed, 1, &[M]),
            Err(Decline::IndexAlongALine(K))
        );
    }

    /// A stack of matrices stored in tiles, each slab one axis of its own the tiling leaves whole.
    fn tiled_stack(pieces: &[(Dimension, usize)]) -> TileSpec {
        TileSpec::new(Projection::tiled(&[EXPERT, N, K], pieces))
    }

    /// Slabs the tiling leaves whole, each stored tile within one slab.
    fn whole_slabs() -> TileSpec {
        let mut slabs = tiled_stack(&[(EXPERT, 0), (N, 0), (K, 0), (N, 1), (K, 1)]);
        *slabs.stored_tiles_mut() = vec![(K, 8), (N, 8)];
        slabs
    }

    /// A coordinate moves a slab's axis by its stride, so it places one slab.
    #[test]
    fn a_coordinate_places_a_dim_the_storage_tiling_leaves_whole() {
        assert_eq!(
            Indexing::Coordinate(EXPERT).validate(&whole_slabs(), 1, &[M]),
            Ok(())
        );
    }

    #[test]
    fn a_run_over_a_tiled_buffer_is_refused() {
        assert_eq!(
            Indexing::Run(EXPERT).validate(&whole_slabs(), 1, &[M]),
            Err(Decline::IndexOfAStatedLayout)
        );
    }

    #[test]
    fn a_coordinate_the_storage_tiling_splits_is_refused() {
        let split = tiled_stack(&[(EXPERT, 0), (N, 0), (K, 0), (EXPERT, 1), (N, 1), (K, 1)]);
        assert_eq!(
            Indexing::Coordinate(EXPERT).validate(&split, 1, &[M]),
            Err(Decline::IndexOfAStatedLayout)
        );
    }

    #[test]
    fn a_coordinate_a_stored_tile_spans_is_refused() {
        let mut spanned = tiled_stack(&[(EXPERT, 0), (N, 0), (K, 0), (N, 1), (K, 1)]);
        *spanned.stored_tiles_mut() = vec![(EXPERT, 2)];
        assert_eq!(
            Indexing::Coordinate(EXPERT).validate(&spanned, 1, &[M]),
            Err(Decline::IndexOfAStatedLayout)
        );
    }

    /// A packed weight blocks its columns over two dimensions, so its projection is not direct; the
    /// expert is still one axis of its own, which is all a coordinate moves.
    #[test]
    fn a_coordinate_places_a_whole_axis_of_a_gathered_operand_and_a_run_does_not() {
        let block = Dimension(4);
        let spec = TileSpec::new(Projection::new(
            &[EXPERT, K, N, block],
            &[
                PhysicalAxisMap::of(EXPERT),
                PhysicalAxisMap::of(K),
                PhysicalAxisMap::disjoint(&[(N, 4), (block, 1)]),
            ],
        ));
        assert_eq!(
            Indexing::Coordinate(EXPERT).validate(&spec, 1, &[M]),
            Ok(())
        );
        assert_eq!(
            Indexing::Run(EXPERT).validate(&spec, 1, &[M]),
            Err(Decline::IndexOfAStatedLayout)
        );
    }
}
