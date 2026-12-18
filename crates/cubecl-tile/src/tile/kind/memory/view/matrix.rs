//! The 2-D matrix views over a [`Tile`]: [`TileMatrix`] and its masked [`MatrixView`].

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::memory::base::Guard;
use crate::tile::kind::memory::view::projected::line_extents;
use cubecl::prelude::*;

use cubecl_std::tensor::layout::{Coords2d, CoordsDyn, Layout, LayoutExpand};

use crate::layout::storage::vector_tile::VectorTile;
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::matrix::MatrixDimensions;
use crate::tile::base::Tile;
use crate::tile::kind::memory::view::masked::Masked;
use crate::tile::kind::memory::view::masked_mut::MaskedMut;
use crate::tile::kind::memory::view::projected::Projected;

/// A masked 2-D view: one matrix of a [`Tile`].
pub type MatrixView<'a, T> = Masked<'a, T, Coords2d>;
/// The mutable twin of [`MatrixView`].
pub type MatrixViewMut<'a, T> = MaskedMut<'a, T, Coords2d>;

/// A [`Layout`] presenting a tile's logical box as one `(row, col)` matrix: a pinned batch
/// prefix, then the dimensions `row` unravels over, then those `col` unravels over (in lines).
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct TileMatrix {
    /// Leading coordinates, already resolved to this matrix, read by position.
    batches: Coords<u32>,
    /// The group `row` unravels over, in the space's dimension order, read by position.
    row_extents: Coords<u32>,
    /// The group `col` unravels over, the innermost a line count, read by position.
    col_extents: Coords<u32>,
    tile_shape: Coords2d,
}

/// A [`TileMatrix`] over the operand's mapping.
pub type ProjectedMatrix = Projected<TileMatrix>;

#[cube]
impl TileMatrix {
    pub fn new(
        batches: Coords<u32>,
        row_extents: Coords<u32>,
        col_extents: Coords<u32>,
        #[comptime] rows: usize,
        #[comptime] cols: usize,
    ) -> Self {
        TileMatrix {
            batches,
            row_extents,
            col_extents,
            tile_shape: (rows as u32, cols as u32).runtime(),
        }
    }

    /// The `i`-th matrix of a tile whose window is `bound`, over the dimensions
    /// [`MatrixDimensions`] names, each dimension counted in `load`s: a run along the innermost
    /// dimension for a plain buffer, and for one stored in tiles, every dimension the load spans
    /// ([`StatedVectorTile::counts`]).
    ///
    /// [`StatedVectorTile::counts`]: crate::layout::storage::vector_tile::StatedVectorTile::counts
    pub fn batch(
        bound: &Coords<u32>,
        #[comptime] space: &Space,
        #[comptime] window_sizes_dimensions: bool,
        #[comptime] load: &VectorTile,
        #[comptime] dimensions: MatrixDimensions,
        i: usize,
    ) -> Self {
        let rank = space.rank();
        // Rounded up like the buffer's own load count, so a checked read covers a partial last
        // load.
        let counts = load.as_stated().counts(space);
        // A row, or a column, steps its group in linear order, so a load may consume a contiguous
        // trailing prefix of dimensions in each group and no batch dimension.
        comptime!(assert!(
            (0..dimensions.row_split).all(|p| counts[p] == space.extent_at(p))
                && TileMatrix::load_runs_along_group(
                    space,
                    &counts,
                    dimensions.row_split..dimensions.col_split
                )
                && TileMatrix::load_runs_along_group(space, &counts, dimensions.col_split..rank),
            "TileMatrix::batch: a load of {:?} over {space:?} reaches along a dimension that is not \
             a contiguous trailing run of the matrix's rows or columns",
            load.extents()
        ));
        let rows = comptime!(
            counts[dimensions.row_split..dimensions.col_split]
                .iter()
                .product::<usize>()
        );
        let cols = comptime!(counts[dimensions.col_split..rank].iter().product::<usize>());
        let extents = Self::leading_extents(
            bound,
            comptime!(space),
            window_sizes_dimensions,
            dimensions.row_split,
        );

        Self::new(
            extents.unravel(i.cast::<u32>()),
            Coords::constant(comptime!(
                counts[dimensions.row_split..dimensions.col_split].to_vec()
            )),
            Coords::constant(comptime!(counts[dimensions.col_split..rank].to_vec())),
            rows,
            cols,
        )
    }

    /// The logical coordinate, in scalars, of the first value of line `(row, col)` of matrix `i`.
    pub fn value_coords(
        row: u32,
        col: u32,
        i: usize,
        #[comptime] space: &Space,
        #[comptime] dimensions: MatrixDimensions,
        #[comptime] vector_size: usize,
    ) -> Coords<u32> {
        let rank = space.rank();
        let mut coords = Coords::<u32>::new();
        let batches = Coords::constant(comptime!(
            (0..dimensions.row_split)
                .map(|p| space.extent_at(p))
                .collect::<Vec<_>>()
        ))
        .unravel(i.cast::<u32>());
        #[unroll]
        for p in 0..batches.len() {
            coords.push(batches.at(p));
        }
        let rows = Coords::constant(comptime!(
            (dimensions.row_split..dimensions.col_split)
                .map(|p| space.extent_at(p))
                .collect::<Vec<_>>()
        ))
        .unravel(row);
        #[unroll]
        for p in 0..rows.len() {
            coords.push(rows.at(p));
        }
        // The innermost column coordinate is a line index.
        let cols = Coords::constant(comptime!(line_extents(
            space,
            vector_size,
            dimensions.col_split,
            rank
        )))
        .unravel(col);
        let n = cols.len();
        #[unroll]
        for p in 0..n {
            if comptime!(p == n - 1) {
                coords.push(cols.at(p).times(comptime!(vector_size as u32)));
            } else {
                coords.push(cols.at(p));
            }
        }
        coords
    }

    /// The logical coordinate, in scalars, of the first value of load `(row, col)` of matrix `i`,
    /// where `load` gives each column dimension's step per load.
    pub fn value_coords_in_loads(
        row: u32,
        col: u32,
        i: usize,
        #[comptime] space: &Space,
        #[comptime] dimensions: MatrixDimensions,
        #[comptime] load: &VectorTile,
    ) -> Coords<u32> {
        let rank = space.rank();
        let mut coords = Coords::<u32>::new();
        let batches = Coords::constant(comptime!(
            (0..dimensions.row_split)
                .map(|p| space.extent_at(p))
                .collect::<Vec<_>>()
        ))
        .unravel(i.cast::<u32>());
        #[unroll]
        for p in 0..batches.len() {
            coords.push(batches.at(p));
        }
        let rows = Coords::constant(comptime!(
            (dimensions.row_split..dimensions.col_split)
                .map(|p| space.extent_at(p))
                .collect::<Vec<_>>()
        ))
        .unravel(row);
        #[unroll]
        for p in 0..rows.len() {
            coords.push(rows.at(p));
        }
        let col_counts = comptime!(
            (dimensions.col_split..rank)
                .map(|p| {
                    space
                        .extent_at(p)
                        .div_ceil(load.extent_along(space.dimension_at(p)))
                })
                .collect::<Vec<_>>()
        );
        let cols = Coords::constant(col_counts).unravel(col);
        let n = cols.len();
        #[unroll]
        for p in 0..n {
            let step = comptime!(load.extent_along(space.dimension_at(dimensions.col_split + p)));
            if comptime!(step > 1) {
                coords.push(cols.at(p).times(comptime!(step as u32)));
            } else {
                coords.push(cols.at(p));
            }
        }
        coords
    }

    /// The tile's whole logical box as one `rows x cols` matrix; `cols` is in scalars.
    pub fn whole(
        #[comptime] space: &Space,
        #[comptime] vector_size: usize,
        #[comptime] rows: usize,
        #[comptime] cols: usize,
    ) -> Self {
        let rank = space.rank();
        let split = comptime!(MatrixDimensions::whole(space, rows, cols, vector_size).col_split);

        Self::new(
            Coords::<u32>::new(),
            Coords::constant(comptime!(line_extents(space, vector_size, 0, split))),
            Coords::constant(comptime!(line_extents(space, vector_size, split, rank))),
            rows,
            cols / vector_size,
        )
    }
}

#[cube]
impl TileMatrix {
    /// The leading (batch) extents a matrix index unravels over, in the space's dimension order.
    fn leading_extents(
        bound: &Coords<u32>,
        #[comptime] space: &Space,
        #[comptime] window_sizes_dimensions: bool,
        #[comptime] upto: usize,
    ) -> Coords<u32> {
        let mut out = Coords::<u32>::new();

        #[unroll]
        for p in 0..upto {
            if window_sizes_dimensions {
                out.push(bound.at(p));
            } else {
                out.push(comptime!(space.extent_at(p) as u32));
            }
        }

        out
    }
}

impl TileMatrix {
    /// Whether `counts` consumes a contiguous trailing prefix of `group`'s dimensions in `space`:
    /// every dimension strictly inside the outermost divided one is consumed whole (`count == 1`).
    fn load_runs_along_group(
        space: &Space,
        counts: &[usize],
        group: core::ops::Range<usize>,
    ) -> bool {
        let mut stopped = false;
        for p in group.rev() {
            let extent = space.extent_at(p);
            let count = counts[p];
            if !stopped && count == 1 {
                continue;
            }
            if stopped && count != extent {
                return false;
            }
            stopped = true;
        }
        true
    }
}

#[cube]
impl Layout for TileMatrix {
    type Coordinates = Coords2d;
    type SourceCoordinates = CoordsDyn;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        let (row, col) = pos;
        let mut coords = self.batches.clone();
        coords.extend(&self.row_extents.unravel(row));
        coords.extend(&self.col_extents.unravel(col));
        coords.to_dyn()
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        let in_bounds = self.is_in_bounds(pos);
        (self.to_source_pos(pos), in_bounds)
    }

    fn shape(&self) -> Self::Coordinates {
        self.tile_shape
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        let (row, col) = pos;
        let (rows, cols) = self.tile_shape;
        row < rows && col < cols
    }
}

#[cube]
pub fn matrix_packed<T: Numeric, W: Size>(
    this: &Tile,
    #[comptime] dimensions: MatrixDimensions,
    i: usize,
) -> MatrixView<'_, Vector<T, W>> {
    let g = this.mem("matrix");
    let layout = g.batch_matrix(&this.placement().space, dimensions, i);
    g.packed::<T, W, Coords2d, ProjectedMatrix>(layout, comptime!(Guard::Checked))
}

#[cube]
pub fn matrix_words<WP: Size>(
    this: &Tile,
    #[comptime] dimensions: MatrixDimensions,
    i: usize,
) -> MatrixView<'_, Vector<u32, WP>> {
    let overhangs = this.overhangs();
    let guard = comptime!(if overhangs {
        Guard::Checked
    } else {
        Guard::Proved
    });
    let g = this.mem("matrix_words");
    let layout = g.batch_matrix(&this.placement().space, dimensions, i);
    g.words_view::<WP, Coords2d, ProjectedMatrix>(layout, guard)
}

#[cube]
pub fn fragment_matrix_packed<T: Numeric, W: Size>(
    this: &Tile,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) -> MatrixView<'_, Vector<T, W>> {
    let g = this.mem("fragment_matrix");
    let layout = g.whole_matrix(&this.placement().space, rows, cols);
    g.packed::<T, W, Coords2d, ProjectedMatrix>(layout, comptime!(Guard::Checked))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::dimension::Dimension;

    const N: Dimension = Dimension(0);
    const KB: Dimension = Dimension(1);
    const KI: Dimension = Dimension(2);

    #[test]
    fn load_runs_along_group_accepts_contiguous_multi_dim_and_rejects_gaps() {
        let space = Space::new(&[(N, 8), (KB, 4), (KI, 16)]);
        // 1D load along KI: counts = [8, 4, 1].
        assert!(TileMatrix::load_runs_along_group(&space, &[8, 4, 1], 1..3));
        // 2-block load spanning KI (whole) and KB (partial): counts = [8, 2, 1].
        assert!(TileMatrix::load_runs_along_group(&space, &[8, 2, 1], 1..3));
        // Gap: skips KI while dividing KB: counts = [8, 2, 16].
        assert!(!TileMatrix::load_runs_along_group(
            &space,
            &[8, 2, 16],
            1..3
        ));
        // Partial KI and partial KB together: counts = [8, 2, 2].
        assert!(!TileMatrix::load_runs_along_group(&space, &[8, 2, 2], 1..3));
        // Partial KI with whole KB (gap along KI): counts = [8, 1, 2].
        assert!(!TileMatrix::load_runs_along_group(&space, &[8, 1, 2], 1..3));
        // Extent-1 innermost dimension does not block dividing its neighbour.
        let unit_inner = Space::new(&[(N, 8), (KB, 4), (KI, 1)]);
        assert!(TileMatrix::load_runs_along_group(
            &unit_inner,
            &[8, 2, 1],
            1..3
        ));
    }
}
