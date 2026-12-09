//! [`StoragePartitioning`]: how a tensor's values are laid down in memory, as nested tiles.

use crate::MAX_RANK;
use core::fmt::{self, Display, Formatter};

use cubecl::zspace::{SmallVec, Tiling};

use super::{Stagger, names_of_pieces};
use crate::layout::storage::geometry::StatedGeometry;
use crate::{Decline, Dimension, Geometry, Space};

/// The most pieces a statement keeps on the stack: a few stated tiles and the rest of each
/// dimension.
const MAX_PIECE_COUNT: usize = 12;

/// A list of pieces, or of what each piece gives, without a heap allocation.
pub type PieceList<T> = SmallVec<[T; MAX_PIECE_COUNT]>;

/// How a tensor's values are laid down: stated tiles, finest first, then the rest's order.
///
/// ```ignore
/// // 32 x 32 tiles of a [k, n] weight, stored for a four-wide read, the tiles along N
/// let storage = StorageLevels::new(&[(N, 4)])
///     .tile(&[(N, 8), (K, 32)])
///     .grid(&[N, K]);
/// ```
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct StoragePartitioning {
    /// Stated tiles, finest first: each `(dimension, count)` holds `count` of the piece below it.
    /// An Arrival Usage, read in that order, and a Membership Usage, searched for the tiles of a
    /// dimension.
    tiles: PieceList<(Dimension, usize)>,
    /// The rest of each dimension, finest first; its counts are what the extents leave. Read in
    /// that order, and searched for how often it names a dimension.
    order: SmallVec<[Dimension; MAX_RANK]>,
    /// The count of each piece of `order` read off a buffer where its dimension spans several
    /// axes, each piece its own axis's extent; `None` where the extents leave it. Read by the
    /// piece's place in `order`.
    rest_counts: SmallVec<[Option<usize>; MAX_RANK]>,
    /// How far apart its padded pieces start, and the dimension whose pieces it pads where one is
    /// named ([`staggered`](Self::staggered)): back to back where `None`.
    stagger: Option<(Stagger, Option<Dimension>)>,
    /// The dimension of the finest piece that some finer piece of its own lies outside of, where a
    /// buffer's order has one: the tiles and the order stop before it, as no tile holds it.
    unnested: Option<Dimension>,
}

impl StoragePartitioning {
    /// The stated tiles, finest first.
    pub fn tiles(&self) -> &[(Dimension, usize)] {
        &self.tiles
    }

    /// The order the rest of each dimension follows, finest first.
    pub fn order(&self) -> &[Dimension] {
        &self.order
    }

    /// How far apart its padded pieces start, the coarsest of more than one, and the dimension
    /// whose rest they are where one is named ([`staggered`](Self::staggered)): back to back
    /// where `None`.
    pub fn stagger(&self) -> Option<(Stagger, Option<Dimension>)> {
        self.stagger
    }

    /// This partitioning with pieces laid `stagger` apart: the coarsest piece of more than one of
    /// `along`'s rest where it names a dimension, of any dimension otherwise.
    ///
    /// # Assumptions
    ///
    /// `along`, where it names a dimension, is in the [`order`](Self::order).
    ///
    /// # Guarantees
    ///
    /// The padded piece steps by the stagger's pitch over the run of what is finer, and every
    /// coarser piece by whole padded pieces: the runs a coarser piece groups lie as they would
    /// with that piece folded into `along`'s, each run a pitch from the last. Where `along` names
    /// a dimension, no stated tile is padded, and where its rest is a single piece, nothing is.
    pub fn staggered(self, stagger: Stagger, along: Option<Dimension>) -> Self {
        Self {
            stagger: Some((stagger, along)),
            ..self
        }
    }

    /// The buffer's axes, coarsest first, each named by the dimension it is a piece of.
    pub fn labels(&self, dimensions: &[Dimension]) -> Vec<Dimension> {
        self.as_stated().labels(dimensions)
    }

    /// The buffer storing a tensor of `extents`: its axes in [`labels`](Self::labels)' order and
    /// its [`Tiling`]. Each piece steps by the run of every piece finer than it, the piece its
    /// [`stagger`](Self::stagger) pads by its pitch over that run where it has one.
    ///
    /// # Guarantees
    ///
    /// The geometry spans the full requested extents.
    ///
    /// # Errors
    ///
    /// [`Decline::StorageOrderUnmatched`] for a folded broadcast whose retained
    /// [`order`](Self::order) does not hold the requested dimensions exactly, each once,
    /// [`Decline::StoredTileUnwhole`] where a
    /// stored tile does not divide its extent, and [`Decline::StoragePiecesUnrecordable`] where
    /// the pieces cannot be recorded as a tiling.
    pub fn physical(&self, extents: &[(Dimension, usize)]) -> Result<Geometry, Decline> {
        self.as_stated().physical(extents)
    }
}

impl StoragePartitioning {
    /// The statement a bound buffer was written from, read off its axes by stride; `labels` name
    /// the trailing axes. Read as far as each dimension's finer pieces lie inside its coarser ones,
    /// which in a tensor core's layout may be its finest piece alone. `None` where the buffer's order
    /// is no partitioning. Its
    /// [`stagger`](Self::stagger) is not read back: a padded stride orders the pieces as a
    /// dense one does, so the tiles and their order read the same, but a reader asking where runs
    /// are contiguous asks the geometry's strides (`Axes::dense_run`).
    pub(crate) fn new(geometry: StatedGeometry<'_>, labels: &[Dimension]) -> Option<Self> {
        let rank = geometry.rank();
        let unlabelled = rank - labels.len();
        let tiling = geometry.tiling;
        let pieces = geometry.pieces_of_axes(labels);
        let label = |axis: usize| labels[axis - unlabelled];
        // Every piece a tiling stores a dimension as but the coarsest is a stated tile.
        let is_stated = |axis: usize| tiling.is_tiled() && pieces[axis - unlabelled] > 0;
        let mut axes: PieceList<(usize, usize, usize)> = geometry
            .axes()
            .enumerate()
            .filter(|&(axis, (extent, stride))| {
                axis >= unlabelled && (extent == 1 && is_stated(axis) || extent > 1 && stride > 0)
            })
            .map(|(axis, (extent, stride))| (axis, extent, stride))
            .collect();
        // On a tie, the finest piece first.
        axes.sort_by_key(|&(axis, extent, stride)| {
            let piece = pieces[axis - unlabelled];
            (stride, extent > 1, core::cmp::Reverse((piece, axis)))
        });
        // Whether every finer piece of a piece's dimension lies inside it.
        let nests = |at: usize, axis: usize| {
            (unlabelled..rank)
                .filter(|&other| label(other) == label(axis))
                .filter(|&other| pieces[other - unlabelled] > pieces[axis - unlabelled])
                .filter(|&other| geometry.shape()[other] > 1)
                .all(|other| axes[..at].iter().any(|&(inside, _, _)| inside == other))
        };
        let nested = axes
            .iter()
            .enumerate()
            .position(|(at, &(axis, _, _))| !nests(at, axis));
        let unnested = nested.map(|at| label(axes[at].0));
        axes.truncate(nested.unwrap_or(axes.len()));
        let (stated, rest): (PieceList<_>, PieceList<_>) = axes
            .iter()
            .copied()
            .partition(|&(axis, _, _)| is_stated(axis));
        let finest_rest = rest.first().map_or(usize::MAX, |&(_, _, stride)| stride);
        if stated
            .iter()
            .any(|&(_, extent, stride)| extent > 1 && stride > finest_rest)
        {
            return None;
        }
        // A folded dimension's logical extent includes broadcast pieces. Keep its physical
        // piece counts even when only one piece addresses the buffer.
        let rest_counts: SmallVec<[Option<usize>; MAX_RANK]> = rest
            .iter()
            .map(|&(axis, extent, _)| {
                let folded = (unlabelled..rank).any(|other| {
                    other != axis
                        && label(other) == label(axis)
                        && !is_stated(other)
                        && geometry.shape()[other] > 1
                });
                if folded { Some(extent) } else { None }
            })
            .collect();
        let rest_counts = kept_rest_counts(rest_counts);
        Some(Self {
            tiles: stated
                .iter()
                .map(|&(axis, extent, _)| (label(axis), extent))
                .collect(),
            order: rest.iter().map(|&(axis, _, _)| label(axis)).collect(),
            rest_counts,
            stagger: None,
            unnested,
        })
    }
}

/// The rest's piece counts `counts`, one per rest axis, kept where any is known: "none known" has
/// one form, the empty list.
fn kept_rest_counts(
    counts: SmallVec<[Option<usize>; MAX_RANK]>,
) -> SmallVec<[Option<usize>; MAX_RANK]> {
    if counts.iter().any(Option::is_some) {
        counts
    } else {
        SmallVec::new()
    }
}

impl StoragePartitioning {
    /// The partitioning of the stated `tiles`, finest first, the rest of each dimension following
    /// `order`, finest first.
    pub(crate) fn stated(tiles: PieceList<(Dimension, usize)>, order: &[Dimension]) -> Self {
        StoragePartitioning {
            tiles,
            order: SmallVec::from_slice(order),
            rest_counts: SmallVec::new(),
            stagger: None,
            unnested: None,
        }
    }
}

/// Where a tile stops being held by a [`StoragePartitioning`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileMisfit {
    /// A piece of another dimension sits inside a wanted piece: the wanted tile is not one run.
    Interleaved { wanted: Dimension, found: Dimension },
    /// A piece reaches past the wanted count.
    Overshoots {
        dimension: Dimension,
        wanted: usize,
        piece: usize,
    },
    /// The partitioning ends before the wanted piece closes.
    RunsOut { wanted: Dimension },
    /// A finer piece of the dimension lies coarser than the next one of it: no tile holds them.
    Unnested { dimension: Dimension },
    /// The stated tiles do not close the dimension's extent.
    Unwhole {
        dimension: Dimension,
        extent: usize,
        tile: usize,
    },
}

impl StoragePartitioning {
    /// This partitioning's data, as its queries read it.
    pub(crate) fn as_stated(&self) -> StatedStoragePartitioning<'_> {
        StatedStoragePartitioning {
            tiles: &self.tiles,
            order: &self.order,
            rest_counts: &self.rest_counts,
            stagger: self.stagger,
            unnested: self.unnested,
        }
    }
}

/// A storage partitioning's tiles, rest order, rest counts, stagger and unnested dimension as
/// data: the queries a [`StoragePartitioning`] answers.
#[derive(Clone, Copy, Debug)]
pub struct StatedStoragePartitioning<'a> {
    /// Stated tiles, finest first: an Arrival Usage, and a Membership Usage for a dimension's tiles.
    pub tiles: &'a [(Dimension, usize)],
    /// The rest of each dimension, finest first: an Arrival Usage, searched for a dimension.
    pub order: &'a [Dimension],
    /// The count of each piece of `order` read off a buffer: a Position Usage.
    pub rest_counts: &'a [Option<usize>],
    /// The stagger and the dimension whose pieces it pads, where one is named.
    pub stagger: Option<(Stagger, Option<Dimension>)>,
    pub unnested: Option<Dimension>,
}

impl<'a> StatedStoragePartitioning<'a> {
    /// As [`StoragePartitioning::labels`](crate::StoragePartitioning::labels).
    pub fn labels(&self, dimensions: &[Dimension]) -> Vec<Dimension> {
        names_of_pieces(StatedStoragePartitioning::level_major(
            dimensions,
            &self.fragments(dimensions),
        ))
    }

    /// As [`StoragePartitioning::physical`](crate::StoragePartitioning::physical).
    pub fn physical(&self, extents: &[(Dimension, usize)]) -> Result<Geometry, Decline> {
        let dimensions: SmallVec<[Dimension; MAX_RANK]> =
            extents.iter().map(|&(dimension, _)| dimension).collect();
        let named =
            |dimension: &Dimension| self.order.iter().filter(|&a| a == dimension).count() == 1;
        if self.order.len() != dimensions.len() || !dimensions.iter().all(named) {
            return Err(Decline::StorageOrderUnmatched {
                order: self.order.to_vec(),
                dimensions: dimensions.to_vec(),
            });
        }
        let pieces = self.pieces(extents, &[]).map_err(|misfit| match misfit {
            TileMisfit::Unwhole {
                dimension,
                extent,
                tile,
            } => Decline::StoredTileUnwhole {
                dimension,
                extent,
                tile,
            },
            _ => unreachable!("only the rest of a dimension is computed against its extent"),
        })?;
        let tiling = Tiling::new(&self.fragments(&dimensions))
            .map_err(Decline::StoragePiecesUnrecordable)?;
        // A piece of one steps nowhere, so the stagger pads the coarsest piece that steps: of the
        // rest of the dimension it is laid along where it names one, a stated tile never.
        let along = self.stagger.and_then(|(_, along)| along);
        let padded = |piece: &Piece| {
            piece.count > 1 && along.is_none_or(|along| piece.dimension == along && !piece.stated)
        };
        let staggered = self
            .stagger
            .map(|(stagger, _)| stagger)
            .zip(pieces.iter().rposition(padded));
        let strides: PieceList<usize> = pieces
            .iter()
            .enumerate()
            .scan(1, |run, (p, piece)| {
                let stride = match staggered {
                    Some((stagger, at)) if at == p => stagger.pitch(*run),
                    _ => *run,
                };
                *run = stride * piece.count;
                Some(stride)
            })
            .collect();
        // `labels` names a dimension's pieces coarsest first; `pieces` lists them finest first.
        let mut taken: PieceList<bool> = SmallVec::from_elem(false, pieces.len());
        let axes: PieceList<(usize, usize)> = self
            .labels(&dimensions)
            .iter()
            .map(|&dimension| {
                let p = (0..pieces.len())
                    .rev()
                    .find(|&p| !taken[p] && pieces[p].dimension == dimension)
                    .expect("a dimension should have as many pieces as it has axes");
                taken[p] = true;
                (pieces[p].count, strides[p])
            })
            .collect();
        Ok(Geometry::new(&axes).with_tiling(tiling))
    }

    /// The axes of a buffer storing `dimensions` as `fragments` pieces each, level-major, each the
    /// dimension it is a piece of and how many of that dimension's pieces are coarser: `[k, n]`
    /// stored `[k/32, n/32, 32, 32]` is `[(K, 0), (N, 0), (K, 1), (N, 1)]`.
    pub fn level_major(dimensions: &[Dimension], fragments: &[usize]) -> Vec<(Dimension, usize)> {
        assert_eq!(
            dimensions.len(),
            fragments.len(),
            "StatedStoragePartitioning::level_major: {} dimensions but {} piece counts",
            dimensions.len(),
            fragments.len()
        );
        let depth = fragments.iter().copied().max().unwrap_or(0);
        (0..depth)
            .flat_map(|level| {
                dimensions
                    .iter()
                    .zip(fragments)
                    .filter(move |&(_, &pieces)| level < pieces)
                    .map(move |(&dimension, _)| (dimension, level))
            })
            .collect()
    }

    /// Whether `tile`, finest first, is held by this partitioning over a tensor of `extents`.
    /// For a partitioning read from a buffer, supply that buffer's logical extents.
    /// Stated tiles are taken whole; the rest of a dimension may be divided.
    /// Reaching a zero count while consuming the tile returns [`TileMisfit::Unwhole`].
    pub fn holds(
        &self,
        tile: &[(Dimension, usize)],
        extents: &[(Dimension, usize)],
    ) -> Result<(), TileMisfit> {
        let mut pieces = self.pieces(extents, self.rest_counts)?;
        pieces.reverse();
        for &(dimension, count) in tile {
            if count == 0 {
                return Err(TileMisfit::Unwhole {
                    dimension,
                    extent: Space::new(extents).along(dimension),
                    tile: count,
                });
            }
            pieces = self.take_tile(pieces, dimension, count)?;
        }
        Ok(())
    }

    /// The tiles, finest first, a window can be addressed inside with one stride per dimension, its
    /// pieces back to back. A buffer read back from a staggered one can hold a tile across a pad:
    /// the bound geometry's [`dense_run`](crate::layout::storage::geometry::Axes::dense_run) says
    /// how far a run really goes.
    pub fn contiguous_tiles(
        &self,
        extents: &[(Dimension, usize)],
    ) -> PieceList<SmallVec<[(Dimension, usize); MAX_RANK]>> {
        let Ok(pieces) = self.pieces(extents, self.rest_counts) else {
            return PieceList::new();
        };
        let mut tiles = PieceList::new();
        let mut tile: SmallVec<[(Dimension, usize); MAX_RANK]> = SmallVec::new();
        for piece in pieces.into_iter().filter(|piece| piece.count > 1) {
            let continues = tile
                .last()
                .is_some_and(|&(dimension, _)| dimension == piece.dimension);
            match tile
                .iter_mut()
                .find(|(dimension, _)| *dimension == piece.dimension)
            {
                // A dimension met again after another one sat between: no longer one run per
                // dimension.
                Some(_) if !continues => break,
                Some((_, extent)) => *extent *= piece.count,
                None => tile.push((piece.dimension, piece.count)),
            }
            tiles.push(tile.clone());
        }
        tiles
    }

    /// `pieces`, finest last, with `count` values along `dimension` taken off them, the piece that
    /// finishes the run divided where the rest of a dimension may be.
    pub fn take_tile(
        &self,
        mut pieces: PieceList<Piece>,
        dimension: Dimension,
        count: usize,
    ) -> Result<PieceList<Piece>, TileMisfit> {
        let mut run = 1;
        while run < count {
            let piece = pieces.pop().ok_or(
                self.unnested
                    .map_or(TileMisfit::RunsOut { wanted: dimension }, |dimension| {
                        TileMisfit::Unnested { dimension }
                    }),
            )?;
            (pieces, run) =
                StatedStoragePartitioning::run_past(pieces, piece, dimension, count, run)?;
        }
        Ok(pieces)
    }

    /// The run of `count` values along `dimension` once `piece` is taken past the `run` already
    /// taken, the piece's remainder put back on `pieces` where it is divided; with `pieces`.
    pub fn run_past(
        mut pieces: PieceList<Piece>,
        mut piece: Piece,
        dimension: Dimension,
        count: usize,
        run: usize,
    ) -> Result<(PieceList<Piece>, usize), TileMisfit> {
        if piece.count == 1 {
            return Ok((pieces, run));
        }
        if piece.dimension != dimension {
            return Err(TileMisfit::Interleaved {
                wanted: dimension,
                found: piece.dimension,
            });
        }
        let missing = count / run;
        if missing.is_multiple_of(piece.count) {
            return Ok((pieces, run * piece.count));
        }
        if piece.stated || !piece.count.is_multiple_of(missing) {
            return Err(TileMisfit::Overshoots {
                dimension,
                wanted: count,
                piece: piece.count,
            });
        }
        piece.count /= missing;
        pieces.push(piece);
        Ok((pieces, count))
    }

    /// How many buffer axes each of `dimensions` is stored as: one per stated tile along it, and
    /// one for the rest of it.
    pub fn fragments(&self, dimensions: &[Dimension]) -> SmallVec<[usize; MAX_RANK]> {
        dimensions
            .iter()
            .map(|&dimension| 1 + self.tiles.iter().filter(|&&(a, _)| a == dimension).count())
            .collect()
    }

    /// The stated tiles and then each rest, finest first. A rest with an observed count uses
    /// its source axis's extent. The requested logical extent sizes every other rest.
    pub fn pieces(
        &self,
        extents: &[(Dimension, usize)],
        observed_counts: &[Option<usize>],
    ) -> Result<PieceList<Piece>, TileMisfit> {
        let mut pieces: PieceList<Piece> = self
            .tiles
            .iter()
            .map(|&(dimension, count)| Piece {
                dimension,
                count,
                stated: true,
            })
            .collect();
        for (piece, &dimension) in self.order.iter().enumerate() {
            let observed = observed_counts.get(piece).copied().flatten();
            pieces.push(self.rest_piece(dimension, observed, extents)?);
        }
        Ok(pieces)
    }

    /// The rest of `dimension`: `observed` pieces where its source axis gives a count, else
    /// what its stated tiles leave of its extent in `extents`.
    pub fn rest_piece(
        &self,
        dimension: Dimension,
        observed: Option<usize>,
        extents: &[(Dimension, usize)],
    ) -> Result<Piece, TileMisfit> {
        match observed {
            Some(count) => Ok(Piece {
                dimension,
                count,
                stated: false,
            }),
            None => self.stated_rest_piece(dimension, extents),
        }
    }

    /// [`rest_piece`](StatedStoragePartitioning::rest_piece) of a dimension whose source axis gives no count.
    pub fn stated_rest_piece(
        &self,
        dimension: Dimension,
        extents: &[(Dimension, usize)],
    ) -> Result<Piece, TileMisfit> {
        let extent = Space::new(extents).along(dimension);
        let tile: usize = self
            .tiles
            .iter()
            .filter(|&&(a, _)| a == dimension)
            .map(|&(_, count)| count)
            .product();
        if !extent.is_multiple_of(tile) {
            return Err(TileMisfit::Unwhole {
                dimension,
                extent,
                tile,
            });
        }
        Ok(Piece {
            dimension,
            count: extent / tile,
            stated: false,
        })
    }
}

impl Display for TileMisfit {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Interleaved { wanted, found } => write!(
                f,
                "a piece along {found:?} sits inside the one wanted along {wanted:?}"
            ),
            Self::Overshoots {
                dimension,
                wanted,
                piece,
            } => write!(
                f,
                "a piece of {piece} along {dimension:?} reaches past the {wanted} wanted, and is not \
                 the rest of the dimension, which it would divide"
            ),
            Self::RunsOut { wanted } => {
                write!(f, "nothing is left along {wanted:?} for the piece wanted")
            }
            Self::Unnested { dimension } => write!(
                f,
                "a finer piece of {dimension:?} lies coarser than the next one of it, so no tile \
                 holds them"
            ),
            Self::Unwhole {
                dimension,
                extent,
                tile,
            } => write!(
                f,
                "dimension {dimension:?} runs {extent}, which is not a whole number of {tile}-wide tiles"
            ),
        }
    }
}

/// One piece of a partitioning over a tensor: `count` of the piece below it along `dimension`.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub dimension: Dimension,
    pub count: usize,
    /// Whether the count was stated, so a reader must take the piece whole.
    pub stated: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    /// A buffer reads back as the statement it was written from, whatever order its tiling lists.
    #[test]
    fn a_written_buffer_reads_back_as_its_statement() {
        let statements = [
            StorageLevels::new(&[(N, 32), (K, 16)]).grid(&[N, K]),
            StorageLevels::new(&[(N, 16), (K, 32)]).grid(&[K, N]),
            StorageLevels::new(&[(N, 4), (N, 8)])
                .tile(&[(K, 2), (K, 16)])
                .grid(&[K, N]),
            StorageLevels::new(&[(N, 4)])
                .tile(&[(N, 1), (K, 2)])
                .grid(&[N, K]),
        ];
        for storage in statements {
            let geometry = storage.physical(&[(K, 64), (N, 64)]).unwrap();
            let read =
                StoragePartitioning::new(geometry.as_stated(), &geometry.labels(&[K, N]).unwrap())
                    .unwrap();
            assert_eq!(read, storage);
        }
    }

    /// A staggered statement differs from its dense one, pads only its coarsest piece's stride,
    /// and reads back as its tiles and order.
    #[test]
    fn a_staggered_buffer_pads_its_coarsest_stride_alone() {
        let dense = StorageLevels::new(&[(K, 16)])
            .tile(&[(N, 16)])
            .grid(&[K, N]);
        let stagger = Stagger::new(1024, 4).expect("a 4-bit value should divide a transaction");
        let staggered = dense.clone().staggered(stagger, None);
        // The two lay the buffer down differently, so a derivation keyed on one never serves the
        // other.
        assert_ne!(staggered, dense);
        let extents = [(K, 4096), (N, 64)];
        let dense_geometry = dense.physical(&extents).unwrap();
        let geometry = staggered.physical(&extents).unwrap();
        let mut by_stride: Vec<(usize, usize)> = dense_geometry
            .as_stated()
            .axes()
            .zip(geometry.as_stated().axes())
            .map(|(d, s)| (d.1, s.1))
            .collect();
        by_stride.sort();
        let (coarsest, finer) = by_stride.split_last().unwrap();
        assert!(finer.iter().all(|&(dense, staggered)| dense == staggered));
        assert_eq!(coarsest.1, stagger.pitch(coarsest.0));
        assert!(coarsest.1 > coarsest.0);
        let read =
            StoragePartitioning::new(geometry.as_stated(), &geometry.labels(&[K, N]).unwrap())
                .unwrap();
        assert_eq!(read, dense);
    }

    /// A rest of one steps nowhere, so the stagger pads the coarsest piece that does: one strip of
    /// tiles along N leaves its tiles down K staggered.
    #[test]
    fn a_stagger_skips_a_coarsest_piece_of_one() {
        let one_strip = StorageLevels::new(&[(K, 16)])
            .tile(&[(N, 32)])
            .grid(&[K, N])
            .staggered(
                Stagger::new(1024, 4).expect("a 4-bit value should divide a transaction"),
                None,
            );
        // Each K tile is 512 values, two transactions: three hold it.
        let geometry = one_strip.physical(&[(K, 4096), (N, 32)]).unwrap();
        let k_rest = geometry
            .as_stated()
            .axes()
            .find(|&(extent, _)| extent == 256)
            .expect("4096 / 16 should tile down K");
        assert_eq!(k_rest.1, 3 * 256);
    }

    /// A stagger laid along a finer piece of the grid pads that piece, and the coarser one steps
    /// by whole padded pieces: strips of `[k, 2, n]`, a pair of them along N, each strip a pitch
    /// from the last, as one dimension's strips would lie.
    #[test]
    fn a_stagger_along_a_dimension_pads_its_piece() {
        const S: Dimension = Dimension(7);
        let stagger = Stagger::new(1024, 4).expect("a 4-bit value should divide a transaction");
        let pairs = StorageLevels::new(&[(K, 16)])
            .tile(&[(N, 32)])
            .grid(&[K, S, N])
            .staggered(stagger, Some(S));
        // Each strip is 4096 values down K by 32 along N, 512 transactions: 513 hold it.
        let geometry = pairs.physical(&[(K, 4096), (S, 2), (N, 96)]).unwrap();
        let labels = geometry.labels(&[K, S, N]).unwrap();
        let stride = |dimension: Dimension, extent: usize| {
            geometry
                .as_stated()
                .axes()
                .zip(&labels)
                .find(|&((size, _), &label)| label == dimension && size == extent)
                .map(|((_, stride), _)| stride)
                .expect("the grid should hold the piece")
        };
        let strip = stagger.pitch(4096 * 32);
        assert_eq!(stride(S, 2), strip);
        assert_eq!(stride(N, 3), 2 * strip);
    }

    /// A stagger laid along a dimension pads a piece of its rest, never a tile stated of it: a
    /// pair stated as a tile, whose rest is a single piece, lies as it would unstaggered.
    #[test]
    fn a_stagger_along_a_dimension_leaves_its_stated_tiles_whole() {
        const S: Dimension = Dimension(7);
        let stagger = Stagger::new(1024, 4).expect("a 4-bit value should divide a transaction");
        let dense = StorageLevels::new(&[(K, 16)])
            .tile(&[(S, 2)])
            .grid(&[K, S, N]);
        let extents = [(K, 4096), (S, 2), (N, 96)];
        let staggered = dense.clone().staggered(stagger, Some(S)).physical(&extents);
        assert_eq!(staggered, dense.physical(&extents));
    }

    /// An untiled buffer states no tiles: its order is its axes by stride.
    #[test]
    fn an_untiled_buffer_is_its_order_alone() {
        let rows = Geometry::new(&[(64, 4096), (4096, 1)]);
        let read = StoragePartitioning::new(rows.as_stated(), &[K, N]).unwrap();
        assert!(read.tiles().is_empty());
        assert_eq!(read.order(), &[N, K]);

        let transposed = Geometry::new(&[(64, 1), (4096, 64)]);
        let read = StoragePartitioning::new(transposed.as_stated(), &[K, N]).unwrap();
        assert_eq!(read.order(), &[K, N]);

        let broadcast = Geometry::new(&[(3, 0), (1, 5), (4096, 1)]);
        let read = StoragePartitioning::new(broadcast.as_stated(), &[M, K, N]).unwrap();
        assert_eq!(read.order(), &[N]);
    }

    fn folded_broadcast() -> StoragePartitioning {
        let source = Geometry::new(&[(3, 0), (2, 1)]);
        StoragePartitioning::new(source.as_stated(), &[K, K]).unwrap()
    }

    #[test]
    fn a_folded_broadcast_holds_only_the_addressing_piece() {
        let storage = folded_broadcast();
        let extents = [(K, 6)];
        assert_eq!(storage.as_stated().holds(&[(K, 2)], &extents), Ok(()));
        assert_eq!(
            storage.as_stated().holds(&[(K, 6)], &extents),
            Err(TileMisfit::RunsOut { wanted: K })
        );
    }

    #[test]
    fn a_folded_broadcast_materializes_the_requested_extent() {
        assert_eq!(
            folded_broadcast().physical(&[(K, 6)]).unwrap(),
            Geometry::row_major(&[6])
        );
    }

    /// `[m, k]` stored `[m/16, k/16, m%8, k/2%4, k/8%2, m/8%2, k%2]`, as a tensor core takes a tile
    /// of sixteen by sixteen.
    fn tensor_core() -> Geometry {
        Geometry::row_major(&[3, 5, 8, 4, 2, 2, 2]).with_tiling(
            Tiling::from_physical_dims(&[&[0, 5, 2][..], &[1, 4, 3, 6]])
                .expect("each axis should be one piece"),
        )
    }

    /// `m`'s coarser piece lies inside its finest, so the tiles stop at `k`'s finest.
    #[test]
    fn a_tensor_core_layout_is_tiles_as_far_as_its_pieces_nest() {
        let geometry = tensor_core();
        let labels = geometry.labels(&[M, K]).unwrap();
        let read = StoragePartitioning::new(geometry.as_stated(), &labels).unwrap();
        assert_eq!(read.tiles(), &[(K, 2)]);
        assert!(read.order().is_empty());
    }

    #[test]
    fn no_tile_holds_pieces_that_do_not_nest() {
        let geometry = tensor_core();
        let labels = geometry.labels(&[M, K]).unwrap();
        let read = StoragePartitioning::new(geometry.as_stated(), &labels).unwrap();
        assert_eq!(
            read.as_stated()
                .holds(&[(K, 2), (M, 2)], &geometry.as_stated().extents(&labels)),
            Err(TileMisfit::Unnested { dimension: M })
        );
    }

    #[test]
    fn a_stored_read_and_its_whole_tile_are_both_held() {
        let with_read = StorageLevels::new(&[(N, 4)])
            .tile(&[(N, 8), (K, 32)])
            .grid(&[N, K]);
        let extents = [(K, 64), (N, 64)];
        assert_eq!(with_read.as_stated().holds(&[(N, 4)], &extents), Ok(()));
        assert_eq!(
            with_read.as_stated().holds(&[(N, 32), (K, 32)], &extents),
            Ok(())
        );
    }

    #[test]
    fn a_stated_tile_is_never_split() {
        let extents = [(K, 64), (N, 64)];
        let tiles = StorageLevels::new(&[(N, 32), (K, 32)]).grid(&[N, K]);
        assert_eq!(
            tiles.as_stated().holds(&[(N, 4)], &extents),
            Err(TileMisfit::Overshoots {
                dimension: N,
                wanted: 4,
                piece: 32
            })
        );
        let column_first = StorageLevels::new(&[(K, 32), (N, 32)]).grid(&[N, K]);
        assert_eq!(
            column_first
                .as_stated()
                .holds(&[(N, 32), (K, 32)], &extents),
            Err(TileMisfit::Interleaved {
                wanted: N,
                found: K
            })
        );
    }

    #[test]
    fn a_read_cuts_itself_out_of_the_rest_of_a_dimension() {
        let rows = StorageLevels::new(&[]).grid(&[N, K]);
        let extents = [(K, 64), (N, 4096)];
        assert_eq!(rows.as_stated().holds(&[(N, 8)], &extents), Ok(()));
        assert!(rows.as_stated().holds(&[(N, 3)], &extents).is_err());
        assert_eq!(
            rows.as_stated().holds(&[(N, 8), (K, 0)], &extents),
            Err(TileMisfit::Unwhole {
                dimension: K,
                extent: 64,
                tile: 0,
            })
        );
    }

    /// NVFP4: a word of eight along `K` and a two-by-two-word read are whole stated tiles.
    #[test]
    fn a_word_and_a_two_dimensional_read_are_whole_tiles() {
        let values = StorageLevels::new(&[(K, 8)])
            .tile(&[(K, 2), (N, 2)])
            .tile(&[(K, 8), (N, 8)])
            .grid(&[K, N]);
        let extents = [(K, 256), (N, 64)];
        assert_eq!(values.as_stated().holds(&[(K, 8)], &extents), Ok(()));
        assert_eq!(
            values.as_stated().holds(&[(K, 16), (N, 2)], &extents),
            Ok(())
        );
        assert!(values.as_stated().holds(&[(K, 32)], &extents).is_err());
    }

    #[test]
    fn a_k_first_grid_moves_the_strides_not_the_axes() {
        let storage = StorageLevels::new(&[(N, 16), (K, 32)]).grid(&[K, N]);
        let geometry = storage.physical(&[(K, 128), (N, 64)]).unwrap();
        // [k/32, n/16, 32, 16]: a tile is 512 values, the next along K 512 on, along N 4 tiles on.
        assert_eq!(
            geometry,
            Geometry::new(&[(4, 512), (4, 2048), (32, 16), (16, 1)])
                .with_tiling(cubecl::zspace::Tiling::new(&[2, 2]).unwrap())
        );
    }

    #[test]
    fn a_statement_that_does_not_fit_the_tensor_is_refused_when_written() {
        let eight_rows = StorageLevels::new(&[(K, 8)]).grid(&[K, N]);
        assert_eq!(
            eight_rows.physical(&[(K, 12), (N, 4)]),
            Err(Decline::StoredTileUnwhole {
                dimension: K,
                extent: 12,
                tile: 8
            })
        );
        let one_dimension = StorageLevels::new(&[(K, 4)]).grid(&[K]);
        assert!(matches!(
            one_dimension.physical(&[(K, 12), (N, 4)]),
            Err(Decline::StorageOrderUnmatched { .. })
        ));
    }

    /// A tile's piece of one is kept as an axis of the buffer, and a reader is held the same either
    /// way.
    #[test]
    fn a_piece_of_one_is_an_axis_kept_as_stated() {
        let with_one = StorageLevels::new(&[(N, 4)])
            .tile(&[(N, 1), (K, 2)])
            .grid(&[N, K]);
        let without = StorageLevels::new(&[(N, 4), (K, 2)]).grid(&[N, K]);
        assert_ne!(with_one, without);
        assert_eq!(with_one.labels(&[K, N]), vec![K, N, K, N, N]);
        assert_eq!(without.labels(&[K, N]), vec![K, N, K, N]);
        let (read, extents) = ([(N, 4), (K, 2)], [(K, 8), (N, 8)]);
        assert_eq!(with_one.as_stated().holds(&read, &extents), Ok(()));
        assert_eq!(without.as_stated().holds(&read, &extents), Ok(()));
    }

    /// The level-major order a stated buffer lists its axes in: every dimension's coarsest piece in the
    /// tensor's order, then the next of every dimension still split, so an untiled dimension drops
    /// out after the first level and a deeper dimension appears alone at the finest.
    #[test]
    fn labels_name_the_axes_level_major_coarsest_first() {
        let untiled = StorageLevels::new(&[]).grid(&[N, K]);
        assert_eq!(untiled.labels(&[K, N]), vec![K, N]);
        let one_level = StorageLevels::new(&[(N, 32), (K, 32)]).grid(&[N, K]);
        assert_eq!(one_level.labels(&[K, N]), vec![K, N, K, N]);
        let deeper_n = StorageLevels::new(&[(N, 4), (N, 8), (K, 32)]).grid(&[N, K]);
        assert_eq!(deeper_n.labels(&[K, N]), vec![K, N, K, N, N]);
        // A batch dimension ahead of the tiled block is its own single axis.
        let batched = StorageLevels::new(&[(N, 32), (K, 32)]).grid(&[N, K, M]);
        assert_eq!(batched.labels(&[M, K, N]), vec![M, K, N, K, N]);
    }

    /// The windows `storage` addresses with one stride per dimension over `extents`, as lists.
    fn windows(
        storage: &StoragePartitioning,
        extents: &[(Dimension, usize)],
    ) -> Vec<Vec<(Dimension, usize)>> {
        storage
            .as_stated()
            .contiguous_tiles(extents)
            .iter()
            .map(|tile| tile.to_vec())
            .collect()
    }

    #[test]
    fn a_window_is_one_run_inside_the_tiles_whose_dimensions_do_not_interleave() {
        let with_read = StorageLevels::new(&[(N, 4)])
            .tile(&[(N, 8), (K, 32)])
            .grid(&[N, K]);
        assert_eq!(
            windows(&with_read, &[(K, 64), (N, 64)]),
            vec![vec![(N, 4)], vec![(N, 32)], vec![(N, 32), (K, 32)]]
        );

        let down_k = StorageLevels::new(&[(N, 16), (K, 32)]).grid(&[K, N]);
        assert_eq!(
            windows(&down_k, &[(K, 128), (N, 64)]),
            vec![
                vec![(N, 16)],
                vec![(N, 16), (K, 32)],
                vec![(N, 16), (K, 128)]
            ]
        );

        let interleaved = StorageLevels::new(&[(N, 16), (K, 2)])
            .tile(&[(N, 2), (K, 16)])
            .grid(&[N, K]);
        assert_eq!(
            windows(&interleaved, &[(K, 64), (N, 64)]),
            vec![vec![(N, 16)], vec![(N, 16), (K, 2)]]
        );
    }
}
