//! An operand's extents and strides on the host ([`Geometry`]); the kernel reads them as a
//! [`RuntimeGeometry`](super::RuntimeGeometry).

use crate::MAX_RANK;
use cubecl::prelude::*;

use core::fmt::{self, Display, Formatter};

use cubecl::zspace::{SmallVec, Tiling};

use crate::{Decline, Dimension, StoragePartitioning, TileMisfit};

/// One operand's physical `(extent, stride)` per axis, in scalars, and its storage tiling.
///
/// # Assumptions
///
/// Its tiling fits its rank.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Geometry {
    axes: Axes,
    tiling: Tiling,
}

/// A buffer's physical axes, coarsest first: each one's extent and the stride that steps it, in
/// scalars.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Axes {
    /// Each axis's extent: a Position Usage by axis.
    pub shape: Vec<usize>,
    /// Each axis's stride: a Position Usage by axis.
    pub strides: Vec<usize>,
}

impl Geometry {
    /// One `(extent, stride)` per physical axis, coarsest first, both in scalars.
    pub fn new(axes: &[(usize, usize)]) -> Self {
        Self {
            axes: Axes {
                shape: axes.iter().map(|&(extent, _)| extent).collect(),
                strides: axes.iter().map(|&(_, stride)| stride).collect(),
            },
            tiling: Tiling::UNTILED,
        }
    }

    /// A dense row-major buffer of `shape`, coarsest first: what an output with no tensor behind it
    /// is counted in.
    pub fn row_major(shape: &[usize]) -> Self {
        let mut strides = vec![1; shape.len()];
        for axis in (0..shape.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * shape[axis + 1];
        }
        Self {
            axes: Axes {
                shape: shape.to_vec(),
                strides,
            },
            tiling: Tiling::UNTILED,
        }
    }

    /// Elements from the first it addresses to past its last: its extents' product where its axes
    /// lie back to back, more where a stride pads one apart; zero for a buffer of no element.
    pub fn span(&self) -> usize {
        self.axes.span()
    }

    /// Which axes are pieces of one logical axis: untiled unless the binding said otherwise.
    pub fn tiling(&self) -> Tiling {
        self.tiling
    }

    /// Its trailing axes, each named by the dimension it is a piece of: the names of its
    /// [`pieces`](Self::pieces).
    ///
    /// # Errors
    ///
    /// As [`pieces`](Self::pieces).
    ///
    /// # Panics
    ///
    /// As [`pieces`](Self::pieces).
    pub fn labels(&self, dimensions: &[Dimension]) -> Result<Vec<Dimension>, Decline> {
        Ok(names_of_pieces(self.pieces(dimensions)?))
    }

    /// Its trailing axes, each the dimension it is a piece of and how many of that dimension's
    /// pieces are coarser. `dimensions` name the trailing logical axes in the tensor's order: each
    /// is as many axes as the tiling stores it as, wherever it lists them. The axes ahead of them
    /// are batch axes, one each. An untiled buffer is named axis by axis, a dimension that names
    /// several its coarsest piece first.
    ///
    /// # Errors
    ///
    /// [`Decline::RankBelowLabels`] for a buffer that stands for fewer logical axes than
    /// `dimensions` name, and [`Decline::BatchAxesInPieces`] for a tiling that stores a batch axis
    /// anywhere but ahead, one axis.
    ///
    /// # Panics
    ///
    /// Where the tiling breaks the type's Assumption.
    pub fn pieces(&self, dimensions: &[Dimension]) -> Result<Vec<(Dimension, usize)>, Decline> {
        self.as_stated().pieces(dimensions)
    }

    /// The extents, coarsest first.
    pub fn shape(&self) -> &[usize] {
        &self.axes.shape
    }

    /// The strides that step them, in scalars.
    pub fn strides(&self) -> &[usize] {
        &self.axes.strides
    }

    /// How many physical axes the operand has.
    pub fn rank(&self) -> usize {
        self.as_stated().rank()
    }

    /// Whether this buffer can be read a `tile` at a time, `tile` finest first over the dimensions
    /// `labels` name, right-aligned to the axes.
    /// A plain line wider than one must fit its dimension's innermost physical axis:
    /// the axis has unit stride and its extent is a positive multiple of the line width.
    ///
    /// # Assumptions
    ///
    /// `labels` are at most as many as the buffer's axes.
    ///
    /// # Panics
    ///
    /// Where a tile of more than one value is asked through labels that break that Assumption, or
    /// the tiling does not fit the rank.
    pub fn serves(
        &self,
        tile: &[(Dimension, usize)],
        labels: &[Dimension],
    ) -> Result<(), LineMisfit> {
        self.as_stated().serves(tile, labels)
    }
}

impl Geometry {
    /// This geometry with its axes stated as pieces of logical axes, as `tiling` says.
    pub(crate) fn with_tiling(mut self, tiling: Tiling) -> Self {
        self.tiling = tiling;
        self
    }

    /// Reorder an untiled buffer's trailing labelled axes by stride, keeping leading batch axes in place.
    /// A folded dimension is ordered by its innermost non-singleton axis. Its singleton
    /// pieces move outward, preserving the coordinate order of the remaining pieces.
    ///
    /// # Assumptions
    ///
    /// The buffer has at least as many axes as `labels` names.
    ///
    /// # Panics
    ///
    /// Where it has fewer.
    pub(crate) fn in_stride_order(&self, labels: &[Dimension]) -> (Geometry, Vec<Dimension>) {
        self.as_stated().in_stride_order(labels)
    }

    pub(crate) fn axes(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.axes.pairs()
    }

    /// Whether no two positions land on one cell, each axis by stride stepping past every finer
    /// one ([`Axes::nest`]).
    pub(crate) fn nests(&self) -> bool {
        self.axes.nest()
    }

    /// Each labelled dimension's extent: the product of the axes it labels.
    pub(crate) fn extents(&self, labels: &[Dimension]) -> Vec<(Dimension, usize)> {
        self.as_stated().extents(labels)
    }

    /// Elements that lie back to back from the first ([`Axes::dense_run`]).
    pub(crate) fn dense_run(&self) -> usize {
        self.axes.dense_run()
    }
}

impl Geometry {
    /// This geometry's axes and tiling, as its queries read them.
    pub(crate) fn as_stated(&self) -> StatedGeometry<'_> {
        StatedGeometry {
            axes: &self.axes,
            tiling: self.tiling,
        }
    }
}

/// A geometry's axes and tiling as data: the queries a [`Geometry`] answers.
#[derive(Clone, Copy, Debug)]
pub struct StatedGeometry<'a> {
    pub axes: &'a Axes,
    pub tiling: Tiling,
}

impl<'a> StatedGeometry<'a> {
    /// As [`Geometry::rank`](crate::Geometry::rank).
    pub fn rank(&self) -> usize {
        self.axes.shape.len()
    }

    /// As [`Geometry::shape`](crate::Geometry::shape).
    pub fn shape(&self) -> &[usize] {
        &self.axes.shape
    }

    /// As [`Geometry::strides`](crate::Geometry::strides).
    pub fn strides(&self) -> &[usize] {
        &self.axes.strides
    }

    /// As [`Geometry::pieces`](crate::Geometry::pieces).
    pub fn pieces(&self, dimensions: &[Dimension]) -> Result<Vec<(Dimension, usize)>, Decline> {
        if !self.tiling.is_tiled() && dimensions.len() > self.rank() {
            return Err(Decline::RankBelowLabels {
                rank: self.rank(),
                block: dimensions.len(),
            });
        }
        if self.tiling.is_tiled() {
            self.tiled_pieces(dimensions)
        } else {
            Ok(pieces_named(dimensions))
        }
    }

    /// As [`Geometry::serves`](crate::Geometry::serves).
    pub fn serves(
        &self,
        tile: &[(Dimension, usize)],
        labels: &[Dimension],
    ) -> Result<(), LineMisfit> {
        let values: usize = tile.iter().map(|&(_, count)| count).product();
        if values == 1 {
            return Ok(());
        }
        if self.rank() == 0 {
            return Err(LineMisfit::NoAxes);
        }
        self.assert_labels_fit("Geometry::serves", labels.len());
        let storage = StoragePartitioning::new(*self, labels).ok_or(LineMisfit::NotPartitioned)?;
        let plain_line = plain_line_dimension(self.tiling, tile).map(|dim| (dim, values));
        let tile = plain_line.as_ref().map_or(tile, core::slice::from_ref);
        storage
            .holds(tile, &self.extents(labels))
            .map_err(LineMisfit::Tile)?;
        let inside = match plain_line {
            Some((dimension, width)) => plain_line_axes(*self, labels, dimension, width)?,
            None => self.axes.run_axes(self.rank() - labels.len(), values)?,
        };
        self.axes.steps_whole_lines(&inside, values)
    }

    /// For each of its trailing axes, which `labels` name, how many of the named dimension's pieces
    /// are coarser.
    pub fn pieces_of_axes(&self, labels: &[Dimension]) -> SmallVec<[usize; MAX_RANK]> {
        if self.tiling.is_tiled() {
            self.pieces_of_tiled_axes(labels.len())
        } else {
            pieces_named(labels)
                .into_iter()
                .map(|(_, piece)| piece)
                .collect()
        }
    }

    pub fn axes(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.axes.pairs()
    }

    /// As [`Geometry::extents`](crate::Geometry::extents).
    pub fn extents(&self, labels: &[Dimension]) -> Vec<(Dimension, usize)> {
        let unlabelled = self.rank() - labels.len();
        let mut extents: Vec<(Dimension, usize)> = Vec::new();
        for (axis, extent) in self.axes.shape.iter().copied().enumerate().skip(unlabelled) {
            let dimension = labels[axis - unlabelled];
            match extents.iter_mut().find(|(a, _)| *a == dimension) {
                Some((_, product)) => *product *= extent,
                None => extents.push((dimension, extent)),
            }
        }
        extents
    }

    /// As [`Geometry::in_stride_order`](crate::Geometry::in_stride_order).
    pub fn in_stride_order(&self, labels: &[Dimension]) -> (Geometry, Vec<Dimension>) {
        assert!(
            labels.len() <= self.rank(),
            "Geometry::in_stride_order: the buffer should have an axis for each of {} labels, \
             not {}",
            labels.len(),
            self.rank()
        );
        let batch_axes = self.rank() - labels.len();
        let labelled_axes = || labels.iter().copied().zip(self.axes().skip(batch_axes));
        let mut ordered: Vec<_> = labelled_axes().collect();
        ordered.sort_by_cached_key(|&(label, (extent, _))| {
            // On a tie max_by_key takes the last piece, the finest in coordinate order.
            let (_, finest) = labelled_axes()
                .filter(|&(dimension, _)| dimension == label)
                .max_by_key(|&(_, (extent, _))| extent != 1)
                .expect("a labelled axis should belong to its dimension");
            (stride_order(finest), extent != 1)
        });
        let axes: Vec<_> = self
            .axes()
            .take(batch_axes)
            .chain(ordered.iter().map(|&(_, axis)| axis))
            .collect();
        let labels = ordered.into_iter().map(|(label, _)| label).collect();
        (Geometry::new(&axes), labels)
    }

    /// [`pieces_of_axes`](StatedGeometry::pieces_of_axes) of the trailing `labelled` axes of a tiled buffer.
    pub fn pieces_of_tiled_axes(&self, labelled: usize) -> SmallVec<[usize; MAX_RANK]> {
        let unlabelled = self.rank() - labelled;
        self.tiled_axes()[unlabelled..]
            .iter()
            .map(|&(_, piece)| piece)
            .collect()
    }

    /// For each axis of a tiled buffer, the logical axis it is a piece of and how many of that
    /// logical axis's pieces are coarser.
    pub fn tiled_axes(&self) -> SmallVec<[(usize, usize); MAX_RANK]> {
        let mut axes = SmallVec::from_elem((0, 0), self.rank());
        let logical_axes = self.tiling.physical_dims(self.tiled_logical_rank());
        for (logical, pieces) in logical_axes.into_iter().enumerate() {
            for (piece, axis) in pieces.into_iter().enumerate() {
                axes[axis] = (logical, piece);
            }
        }
        axes
    }

    /// How many logical axes a tiled buffer stands for.
    pub fn tiled_logical_rank(&self) -> usize {
        self.tiling
            .logical_rank(self.rank())
            .unwrap_or_else(|e| panic!("Geometry: the tiling does not fit the rank: {e:?}"))
    }

    /// [`pieces`](StatedGeometry::pieces) of a tiled buffer.
    pub fn tiled_pieces(
        &self,
        dimensions: &[Dimension],
    ) -> Result<Vec<(Dimension, usize)>, Decline> {
        let logical_rank = self.tiled_logical_rank();
        let batches =
            logical_rank
                .checked_sub(dimensions.len())
                .ok_or(Decline::RankBelowLabels {
                    rank: logical_rank,
                    block: dimensions.len(),
                })?;
        let axes = self.tiling.physical_dims(logical_rank);
        let ahead = &axes[..batches];
        if !ahead.iter().flatten().copied().eq(0..batches) {
            return Err(Decline::BatchAxesInPieces(self.tiling));
        }
        let named_axes = &self.tiled_axes()[batches..];
        let name = |&(logical, piece): &(usize, usize)| (dimensions[logical - batches], piece);
        Ok(named_axes.iter().map(name).collect())
    }

    /// Panics, naming `site`, where `labels` labels are more than the buffer's axes.
    pub fn assert_labels_fit(&self, site: &str, labels: usize) {
        assert!(
            labels <= self.rank(),
            "{site}: the buffer should have an axis for each of {labels} labels, not {}",
            self.rank()
        );
    }
}

impl Axes {
    /// Each axis's `(extent, stride)`, coarsest first.
    pub fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.shape.iter().copied().zip(self.strides.iter().copied())
    }

    /// Elements from the first the axes address to past their last; zero for no element.
    pub fn span(&self) -> usize {
        if self.shape.contains(&0) {
            return 0;
        }
        self.pairs()
            .map(|(extent, stride)| (extent - 1) * stride)
            .sum::<usize>()
            + 1
    }

    /// The axes with extent above one and non-zero stride, as `(index, (extent, stride))`,
    /// coarsest stride first.
    pub fn addressing_by_stride(&self) -> SmallVec<[(usize, (usize, usize)); MAX_RANK]> {
        let mut axes: SmallVec<[(usize, (usize, usize)); MAX_RANK]> = self
            .pairs()
            .enumerate()
            .filter(|&(_, (extent, stride))| extent > 1 && stride > 0)
            .collect();
        axes.sort_by_key(|&(_, (_, stride))| core::cmp::Reverse(stride));
        axes
    }

    /// Elements that lie back to back from the first: the axes taken finest stride first, each
    /// while it steps by what the finer ones hold. A stride padded past that run ends it.
    pub fn dense_run(&self) -> usize {
        let mut run = 1;
        for (_, (extent, stride)) in self.addressing_by_stride().into_iter().rev() {
            if stride != run {
                break;
            }
            run *= extent;
        }
        run
    }

    /// Whether every addressing axis, taken by stride, steps past every cell of the next finer
    /// one, so no two positions land on one cell.
    pub fn nest(&self) -> bool {
        self.addressing_by_stride().windows(2).all(|pair| {
            let (_, (_, stride)) = pair[0];
            let (_, (finer_extent, finer_stride)) = pair[1];
            stride >= finer_extent * finer_stride
        })
    }

    /// Whether every axis but the ones `inside` a line of `values` steps by whole lines.
    ///
    /// # Errors
    ///
    /// [`LineMisfit::StrideInsideLine`] naming the first stride that lands inside a line.
    pub fn steps_whole_lines(&self, inside: &[usize], values: usize) -> Result<(), LineMisfit> {
        // An axis of one element steps nowhere, so its stride lands no value inside a line.
        match self.pairs().enumerate().find(|&(axis, (extent, stride))| {
            extent > 1 && !inside.contains(&axis) && !stride.is_multiple_of(values)
        }) {
            Some((_, (_, stride))) => Err(LineMisfit::StrideInsideLine(stride)),
            None => Ok(()),
        }
    }

    /// The axes from `first` on that a run of `values` lies inside, finest stride first.
    ///
    /// # Errors
    ///
    /// [`LineMisfit::InnermostStrided`] where the finest axis steps by more than one, and
    /// [`LineMisfit::Gap`] where an axis inside the run steps past what the finer ones hold.
    pub fn run_axes(
        &self,
        first: usize,
        values: usize,
    ) -> Result<SmallVec<[usize; MAX_RANK]>, LineMisfit> {
        let mut inside = SmallVec::new();
        let mut run = 1;
        for (axis, (extent, stride)) in self
            .addressing_by_stride()
            .into_iter()
            .rev()
            .filter(|(axis, _)| *axis >= first)
        {
            if run >= values {
                break;
            }
            if stride != run {
                return Err(match run {
                    1 => LineMisfit::InnermostStrided(stride),
                    _ => LineMisfit::Gap(stride),
                });
            }
            inside.push(axis);
            run *= extent;
        }
        Ok(inside)
    }
}

/// All non-singleton factors of a plain line advance the same logical coordinate.
fn plain_line_dimension(tiling: Tiling, tile: &[(Dimension, usize)]) -> Option<Dimension> {
    if tiling.is_tiled() {
        return None;
    }
    let mut dimensions = tile
        .iter()
        .filter(|(_, count)| *count != 1)
        .map(|&(dim, _)| dim);
    let dimension = dimensions.next()?;
    if dimensions.all(|other| other == dimension) {
        Some(dimension)
    } else {
        None
    }
}

fn plain_line_axes(
    geometry: StatedGeometry<'_>,
    labels: &[Dimension],
    dimension: Dimension,
    width: usize,
) -> Result<SmallVec<[usize; MAX_RANK]>, LineMisfit> {
    let axis = labels
        .iter()
        .rev()
        .zip((0..geometry.rank()).rev())
        .find(|&(&label, _)| label == dimension)
        .map(|(_, axis)| axis)
        .ok_or(LineMisfit::Tile(TileMisfit::RunsOut { wanted: dimension }))?;
    let stride = geometry.strides()[axis];
    if stride != 1 {
        return Err(LineMisfit::InnermostStrided(stride));
    }
    let extent = geometry.shape()[axis];
    if extent < width || !extent.is_multiple_of(width) {
        return Err(LineMisfit::Tile(TileMisfit::Unwhole {
            dimension,
            extent,
            tile: width,
        }));
    }
    Ok(SmallVec::from_slice(&[axis]))
}

/// Why a [`Geometry`] cannot be read a tile at a time ([`Geometry::serves`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineMisfit {
    /// The finest axis's own stride, when it is not 1: consecutive values are not one run.
    InnermostStrided(usize),
    /// An axis inside the tile that does not step by what is finer than it: a gap in the run.
    Gap(usize),
    /// The storage partitioning does not hold the tile: see [`TileMisfit`].
    Tile(TileMisfit),
    /// A stride outside the tile that is not a whole number of tiles.
    StrideInsideLine(usize),
    /// The buffer's order is no partitioning: a stated piece coarser than the rest of a dimension.
    NotPartitioned,
    /// No axes at all, so only a single value fits.
    NoAxes,
}

impl Display for LineMisfit {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::InnermostStrided(stride) => write!(
                f,
                "its finest axis steps by {stride} rather than 1, so consecutive values are not \
                 one run"
            ),
            Self::Gap(stride) => write!(
                f,
                "an axis inside the tile steps by {stride}, leaving a gap in its run"
            ),
            Self::Tile(why) => write!(f, "its storage does not hold the tile: {why}"),
            Self::StrideInsideLine(stride) => write!(
                f,
                "its stride {stride} is not a whole number of tiles, so a coarser step lands \
                 inside one"
            ),
            Self::NotPartitioned => write!(
                f,
                "a stated piece sits coarser than the rest of a dimension, so its order is no \
                 partitioning"
            ),
            Self::NoAxes => write!(f, "it has no axes, so only a single value fits"),
        }
    }
}

impl From<&TensorBinding> for Geometry {
    fn from(binding: &TensorBinding) -> Self {
        Self {
            axes: Axes {
                shape: binding.shape.to_vec(),
                strides: binding.strides.to_vec(),
            },
            tiling: binding.tiling,
        }
    }
}

/// The dimension each of `pieces` is a piece of.
pub fn names_of_pieces(pieces: impl IntoIterator<Item = (Dimension, usize)>) -> Vec<Dimension> {
    pieces.into_iter().map(|(dimension, _)| dimension).collect()
}

/// The [`pieces`](Geometry::pieces) of an untiled buffer's axes, which `labels` name.
pub fn pieces_named(labels: &[Dimension]) -> Vec<(Dimension, usize)> {
    let named = |(axis, &label): (usize, &Dimension)| {
        let coarser = labels[..axis].iter().filter(|&&other| other == label);
        (label, coarser.count())
    };
    labels.iter().enumerate().map(named).collect()
}

/// A broadcast axis steps nowhere and belongs outside a vector read. Order the remaining axes
/// by decreasing stride, with singleton axes first on ties so the line runs along a varying axis.
pub fn stride_order((extent, stride): (usize, usize)) -> (bool, core::cmp::Reverse<usize>, bool) {
    (stride != 0, core::cmp::Reverse(stride), extent != 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StorageLevels;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    /// A geometry's span is the elements its strides reach, padding included, and zero when it
    /// holds none.
    #[test]
    fn a_span_reaches_past_the_last_element_its_strides_address() {
        assert_eq!(Geometry::row_major(&[3, 4]).span(), 12);
        assert_eq!(Geometry::new(&[(3, 5), (4, 1)]).span(), 14);
        assert_eq!(Geometry::new(&[(0, 5), (4, 1)]).span(), 0);
    }

    /// A line along a labelled axis takes no step of an axis no label names.
    #[test]
    fn an_unlabelled_axis_holds_no_value_of_a_line() {
        let batched = Geometry::new(&[(8, 1), (64, 8)]);
        assert_eq!(
            batched.serves(&[(N, 4)], &[N]),
            Err(LineMisfit::InnermostStrided(8))
        );
    }

    #[test]
    fn singleton_tile_extents_do_not_change_a_plain_line() {
        let geometry = Geometry::row_major(&[1, 2, 2]);
        for tile in [&[(N, 4)][..], &[(N, 4), (K, 1)], &[(K, 1), (N, 4)]] {
            assert_eq!(
                geometry.serves(tile, &[K, N, N]),
                Err(LineMisfit::Tile(TileMisfit::Unwhole {
                    dimension: N,
                    extent: 2,
                    tile: 4,
                })),
                "{tile:?}"
            );
        }
    }

    #[test]
    fn split_factors_use_the_full_plain_line_width() {
        let labels = [K, K];
        for tile in [&[(K, 4)][..], &[(K, 2), (K, 2)]] {
            assert!(
                Geometry::new(&[(2, 1), (2, 0)])
                    .serves(tile, &labels)
                    .is_err()
            );
            assert_eq!(
                Geometry::row_major(&[2, 2]).serves(tile, &labels),
                Err(LineMisfit::Tile(TileMisfit::Unwhole {
                    dimension: K,
                    extent: 2,
                    tile: 4
                }))
            );
            assert_eq!(Geometry::row_major(&[2, 4]).serves(tile, &labels), Ok(()));
        }
    }

    #[test]
    fn a_multidimensional_tile_cannot_span_a_folded_broadcast_piece() {
        let (geometry, labels) =
            Geometry::new(&[(2, 0), (2, 1), (4, 2)]).in_stride_order(&[K, K, N]);
        assert_eq!(geometry.serves(&[(K, 2), (N, 2)], &labels), Ok(()));
        assert_eq!(
            geometry.serves(&[(K, 4), (N, 2)], &labels),
            Err(LineMisfit::Tile(TileMisfit::Interleaved {
                wanted: K,
                found: N,
            }))
        );
    }

    #[test]
    fn a_dense_operand_declines_a_zero_width() {
        let geometry = Geometry::row_major(&[1]);
        assert_eq!(
            geometry.serves(&[(K, 0)], &[K]),
            Err(LineMisfit::Tile(TileMisfit::Unwhole {
                dimension: K,
                extent: 1,
                tile: 0
            })),
        );
    }

    #[test]
    fn stride_order_reorders_the_axes_and_their_labels() {
        // `[n, k]` behind a `[k, n]` view: `k` strides by one.
        let (axes, labels) = Geometry::new(&[(4096, 1), (6144, 4096)]).in_stride_order(&[K, N]);
        assert_eq!(labels, vec![N, K]);
        assert_eq!(axes, Geometry::new(&[(6144, 4096), (4096, 1)]));

        // Already in order: nothing moves.
        let (axes, labels) = Geometry::new(&[(4096, 6144), (6144, 1)]).in_stride_order(&[K, N]);
        assert_eq!(labels, vec![K, N]);
        assert_eq!(axes, Geometry::new(&[(4096, 6144), (6144, 1)]));

        // A broadcast batch axis strides by zero and stays first all the same.
        let (axes, labels) =
            Geometry::new(&[(8, 0), (4096, 1), (6144, 4096)]).in_stride_order(&[K, N]);
        assert_eq!(labels, vec![N, K]);
        assert_eq!(axes, Geometry::new(&[(8, 0), (6144, 4096), (4096, 1)]));
    }

    /// On untiled buffers, `serves` agrees with the one-axis line rule ([`line_rule_serves`]).
    #[test]
    fn a_line_is_served_where_the_line_rule_served_it() {
        let geometries: Vec<(Geometry, Vec<Dimension>)> = vec![
            (Geometry::new(&[(64, 128), (128, 1)]), vec![M, N]),
            (Geometry::new(&[(64, 136), (128, 1)]), vec![M, N]),
            (Geometry::new(&[(64, 130), (130, 1)]), vec![M, N]),
            (Geometry::new(&[(64, 1), (128, 64)]), vec![M, N]),
            (Geometry::new(&[(3, 0), (64, 128), (128, 1)]), vec![M, N]),
            (Geometry::new(&[(1, 5), (64, 128), (128, 1)]), vec![M, N]),
            (Geometry::new(&[(2, 4096), (32, 1)]), vec![K, N]),
            (
                Geometry::new(&[(4, 2048), (4, 512), (16, 32), (32, 1)]),
                vec![K, N, K, N],
            ),
            // Folding a broadcast piece into K repeats each scalar before K advances.
            (Geometry::new(&[(2, 1), (3, 0)]), vec![K, K]),
            // A plain vector must fit the final physical piece, even in a dense fold.
            (Geometry::row_major(&[2, 2]), vec![K, K]),
            (Geometry::row_major(&[4, 1]), vec![K, K]),
            // The folded axis along the line is empty.
            (Geometry::new(&[(4, 2), (0, 1)]), vec![K, K]),
            // An empty outer dimension still permits a pair along the inner axis.
            (Geometry::new(&[(0, 3), (2, 1)]), vec![M, N]),
            (Geometry::new(&[(6, 1)]), vec![N]),
            // A row viewed out of a column: its single row keeps the column's stride.
            (Geometry::new(&[(1, 1), (8, 1)]), vec![M, N]),
        ];
        for (geometry, labels) in &geometries {
            let line = *labels.last().unwrap();
            for width in [1, 2, 3, 4, 8, 16, 32] {
                assert_eq!(
                    geometry.serves(&[(line, width)], labels).is_ok(),
                    line_rule_serves(geometry, width),
                    "{geometry:?} at {width}"
                );
            }
        }
    }

    #[test]
    fn a_tiled_buffer_serves_the_reads_it_was_stored_for() {
        let storage = StorageLevels::new(&[(N, 4)])
            .tile(&[(N, 8), (K, 32)])
            .grid(&[N, K]);
        let geometry = storage.physical(&[(K, 64), (N, 64)]).unwrap();
        let labels = geometry.labels(&[K, N]).unwrap();
        assert_eq!(geometry.serves(&[(N, 4)], &labels), Ok(()));
        assert_eq!(geometry.serves(&[(N, 32), (K, 32)], &labels), Ok(()));
        assert!(geometry.serves(&[(N, 2)], &labels).is_err());
        assert!(geometry.serves(&[(N, 8)], &labels).is_err());
    }

    /// Each axis is the piece the tiling states, behind batch axes of their own.
    #[test]
    fn pieces_are_those_the_tiling_states() {
        let tiling = Tiling::from_physical_dims(&[&[0][..], &[1, 5, 3], &[2, 4, 6]]).unwrap();
        let geometry = Geometry::row_major(&[7, 3, 5, 8, 8, 2, 2]).with_tiling(tiling);
        assert_eq!(
            geometry.pieces(&[M, K]),
            Ok(vec![(M, 0), (K, 0), (M, 2), (K, 1), (M, 1), (K, 2)])
        );
    }

    #[test]
    fn a_batch_axis_among_the_pieces_is_declined() {
        let tiling = Tiling::from_physical_dims(&[&[1][..], &[0, 3], &[2, 4]]).unwrap();
        let geometry = Geometry::row_major(&[3, 7, 5, 8, 8]).with_tiling(tiling);
        assert_eq!(
            geometry.pieces(&[M, K]),
            Err(Decline::BatchAxesInPieces(tiling))
        );
    }

    /// With no dimension named, every logical axis is a batch axis, and a tiled one is stored as
    /// several axes.
    #[test]
    fn a_tiled_buffer_named_by_no_dimension_is_declined() {
        let tiling = Tiling::from_physical_dims(&[&[0][..], &[1, 2]]).unwrap();
        let geometry = Geometry::row_major(&[3, 5, 8]).with_tiling(tiling);
        assert_eq!(
            geometry.pieces(&[]),
            Err(Decline::BatchAxesInPieces(tiling))
        );
    }

    #[test]
    fn more_dimensions_than_a_tiled_buffer_stands_for_are_declined() {
        let geometry = Geometry::row_major(&[5, 8])
            .with_tiling(Tiling::new(&[2]).expect("two pieces should be a tiling"));
        assert_eq!(
            geometry.pieces(&[M, K]),
            Err(Decline::RankBelowLabels { rank: 1, block: 2 })
        );
    }

    /// A vector line requires a contiguous innermost axis whose extent is a positive multiple
    /// of `width`. Each outer axis with more than one element must step by whole lines.
    fn line_rule_serves(geometry: &Geometry, width: usize) -> bool {
        if width == 1 {
            return true;
        }
        let Some(last) = geometry.rank().checked_sub(1) else {
            return false;
        };
        geometry.strides()[last] == 1
            && geometry.shape()[last] >= width
            && geometry.shape()[last].is_multiple_of(width)
            && geometry.strides()[..last]
                .iter()
                .zip(geometry.shape())
                .all(|(s, &extent)| extent <= 1 || s.is_multiple_of(width))
    }

    /// An untiled buffer of fewer axes than its labels stands for fewer logical axes than they
    /// name.
    #[test]
    fn an_untiled_buffer_of_fewer_axes_than_labels_is_declined() {
        assert_eq!(
            Geometry::row_major(&[4, 8]).pieces(&[M, K, N]),
            Err(Decline::RankBelowLabels { rank: 2, block: 3 })
        );
    }

    /// Labels past the buffer's axes would label its axes from the wrong end.
    #[test]
    #[should_panic(expected = "Geometry::serves: the buffer should have an axis for each of 3")]
    fn serving_through_more_labels_than_axes_panics() {
        let _ = Geometry::row_major(&[4, 8]).serves(&[(N, 4)], &[M, K, N]);
    }

    /// Axes each stepping past every cell of the next finer one nest.
    #[test]
    fn row_major_axes_nest() {
        assert!(Geometry::row_major(&[4, 8]).nests());
    }

    /// An axis stepping inside the next finer one lands two positions on one cell.
    #[test]
    fn overlapping_axes_do_not_nest() {
        assert!(!Geometry::new(&[(4, 2), (8, 1)]).nests());
    }
}
