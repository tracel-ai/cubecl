//! The comptime half of an operand.

use cubecl::zspace::SmallVec;

use crate::{
    Boundary, BoundaryPolicy, Decline, Dimension, Field, Packing, Paging, Projection, Space,
    Storage,
};
use crate::{Delivery, Issuer};

/// The comptime half of an operand: how its dimensions address its buffer, how its edges read,
/// how its values sit in words, how its buffer is stored and who moves it into a stage.
///
/// # Guarantees
///
/// A spec its builders return is [`servable`](Self::servable), and it is checked exactly where
/// one of its boundary modes is.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct TileSpec {
    /// How this operand's dimensions address its buffer's physical ones.
    projection: Projection,
    /// Out-of-bounds handling per coordinate dimension; `None` or an empty list is unchecked.
    boundaries: SmallVec<[Option<Boundary>; Space::MAX_RANK]>,
    /// The launch's units per cube, `0` when unknown.
    units: usize,
    /// How this operand's values sit in its binding.
    packing: Packing,
    /// What this operand's storage tiles are to the windows it is read through.
    storage: Storage,
    /// How the buffer is stored: its stated storage tiles, finest first, as its
    /// [`StoragePartitioning`](crate::StoragePartitioning) reads back. Empty for a plain buffer.
    /// What a load of it covers is the kernel's to pick
    /// ([`VectorTile::new`](crate::VectorTile::new)).
    stored_tiles: Vec<(Dimension, usize)>,
    /// Who moves this operand into a stage ([`delivery`](Self::delivery)).
    delivery: Delivery,
    /// The dimensions a page table resolves where the buffer is a pool of pages read as sequences
    /// ([`TileTensorLaunch::indexed`](crate::TileTensorLaunch::indexed)); `None` for a buffer read
    /// where it lies.
    paging: Option<Paging>,
}

impl TileSpec {
    /// An operand's spec from its mapping, unchecked, plain, untiled, cube size unknown.
    pub fn new(projection: Projection) -> Self {
        TileSpec {
            projection,
            boundaries: SmallVec::new(),
            units: 0,
            packing: Packing::Plain,
            storage: Storage::Strided,
            stored_tiles: Vec::new(),
            delivery: Delivery::SyncPerUnit,
            paging: None,
        }
    }

    /// [`new`](Self::new) over the [`direct`](Projection::direct) mapping.
    pub fn direct(dimensions: &[Dimension]) -> Self {
        Self::new(Projection::direct(dimensions))
    }

    /// The dimensions this operand spans, in its logical order.
    pub fn dimensions(&self) -> &[Dimension] {
        self.projection.dimensions()
    }

    /// This spec with one boundary mode per coordinate dimension.
    ///
    /// # Panics
    ///
    /// Where `boundaries` holds a count other than the operand's coordinate rank, or where the
    /// spec cannot serve them, as [`servable`](Self::servable) says.
    pub fn boundaries(self, boundaries: &[Option<Boundary>]) -> Self {
        self.with_modes(boundaries).checked("TileSpec::boundaries")
    }

    /// This spec checked as `policy` says.
    ///
    /// # Panics
    ///
    /// As [`boundaries`](Self::boundaries).
    pub fn boundary(self, policy: BoundaryPolicy) -> Self {
        let coord_rank = self.projection.coordinate_rank();
        match policy {
            BoundaryPolicy::Unchecked => self.boundaries(&vec![None; coord_rank]),
            // A spec has no launch to say which dimensions some extent could overhang: every one.
            BoundaryPolicy::Every(boundary)
            | BoundaryPolicy::AnyExtent(boundary)
            | BoundaryPolicy::Overhanging(boundary) => {
                self.boundaries(&vec![Some(boundary); coord_rank])
            }
        }
    }

    /// This spec with its binding holding `u32` words of `field`-wide values.
    ///
    /// # Panics
    ///
    /// Where the spec cannot serve packed values, as [`servable`](Self::servable) says.
    pub fn packed(mut self, field: impl Into<Field>) -> Self {
        self.packing = Packing::Packed {
            field: field.into(),
        };
        self.checked("TileSpec::packed")
    }

    /// This spec with its binding holding `u32` words of `field`-wide values, each word read
    /// whole: block scales as a block-scaled instruction takes them.
    ///
    /// # Panics
    ///
    /// As [`packed`](Self::packed).
    pub fn words(mut self, field: impl Into<Field>) -> Self {
        self.packing = Packing::Words {
            field: field.into(),
        };
        self.checked("TileSpec::words")
    }

    /// This spec with its stages moved by `delivery`: each unit its own lines, landed when the fill
    /// returns or after it. The kernel does not change; the fill does.
    ///
    /// # Panics
    ///
    /// Where the spec cannot be moved by `delivery`, as [`servable`](Self::servable) says:
    /// [`Tma`](Delivery::Tma) above all, which moves a tensor map rather than a tensor.
    pub fn delivery(mut self, delivery: Delivery) -> Self {
        self.delivery = delivery;
        self.checked("TileSpec::delivery")
    }

    /// This spec over a buffer stored as `tiles`, finest first, as its
    /// [`StoragePartitioning`](crate::StoragePartitioning) reads back.
    pub fn stored(mut self, tiles: &[(Dimension, usize)]) -> Self {
        self.stored_tiles = tiles.to_vec();
        self
    }

    /// This spec for a launch of `count` units per cube.
    pub fn cube_units(mut self, count: usize) -> Self {
        self.units = count;
        self
    }

    /// Whether this operand has bounds checking enabled.
    pub fn is_checked(&self) -> bool {
        self.boundaries.iter().any(Option::is_some)
    }

    /// How this operand's dimensions address its buffer's physical ones.
    pub fn projection(&self) -> &Projection {
        &self.projection
    }

    /// Out-of-bounds handling per coordinate dimension; empty where the operand is unchecked.
    pub fn boundary_modes(&self) -> &[Option<Boundary>] {
        &self.boundaries
    }

    /// What this operand's storage tiles are to the windows it is read through.
    pub fn storage(&self) -> Storage {
        self.storage
    }

    /// The buffer's stated storage tiles, finest first, as its
    /// [`StoragePartitioning`](crate::StoragePartitioning) reads back; empty for a plain buffer.
    /// What a load of it covers is the kernel's to pick
    /// ([`VectorTile::new`](crate::VectorTile::new)).
    pub fn stored_tiles(&self) -> &[(Dimension, usize)] {
        &self.stored_tiles
    }

    /// Who moves this operand into a stage.
    pub fn delivered_by(&self) -> Delivery {
        self.delivery
    }

    /// The dimensions a page table resolves where the buffer is a pool of pages read as sequences
    /// ([`TileTensorLaunch::indexed`](crate::TileTensorLaunch::indexed)); `None` for a buffer read
    /// where it lies.
    pub fn paging(&self) -> Option<&Paging> {
        self.paging.as_ref()
    }

    /// Whether a launch can serve this spec: its edges read by its delivery, its packing and its
    /// storage tiles.
    ///
    /// # Errors
    ///
    /// [`Decline::IdentityEdgePastDelivery`] where its delivery fills an identity edge with zero,
    /// [`Decline::IdentityEdgeOfPackedValues`] where packed values read an identity edge,
    /// [`Decline::CheckedInsideStorageTile`] where a checked operand is read inside its storage
    /// tile, and [`Decline::TensorMovedAsTensorMap`] where its delivery moves a tensor map.
    pub fn servable(&self) -> Result<(), Decline> {
        for &boundary in self.boundaries.iter().flatten() {
            self.delivery.reads_edge(boundary)?;
        }
        if !matches!(self.packing, Packing::Plain)
            && Boundary::edge_identity(&self.boundaries).is_some()
        {
            return Err(Decline::IdentityEdgeOfPackedValues);
        }
        // A checked operand masks every window from the root down, and inside its storage tile a
        // window is read as one unmasked run, so such a launch cannot expand.
        if let Storage::Tiled(Some(level)) = self.storage
            && !self.boundaries.is_empty()
        {
            return Err(Decline::CheckedInsideStorageTile { level });
        }
        match self.delivery.issuer() {
            Issuer::Unit => Ok(()),
            Issuer::Cube => Err(Decline::TensorMovedAsTensorMap(self.delivery)),
        }
    }
}

impl TileSpec {
    /// The spec a launch derives for an operand, its servability unchecked.
    pub(crate) fn derived(
        projection: Projection,
        boundaries: SmallVec<[Option<Boundary>; Space::MAX_RANK]>,
        units: usize,
        packing: Packing,
        storage: Storage,
        stored_tiles: Vec<(Dimension, usize)>,
        delivery: Delivery,
    ) -> Self {
        TileSpec {
            projection,
            boundaries,
            units,
            packing,
            storage,
            stored_tiles,
            delivery,
            paging: None,
        }
    }

    /// How this operand's values sit in its binding.
    pub(crate) fn packing(&self) -> Packing {
        self.packing
    }

    /// The launch's units per cube, `0` when unknown.
    pub(crate) fn units(&self) -> usize {
        self.units
    }

    pub(crate) fn packing_mut(&mut self) -> &mut Packing {
        &mut self.packing
    }

    pub(crate) fn boundary_modes_mut(
        &mut self,
    ) -> &mut SmallVec<[Option<Boundary>; Space::MAX_RANK]> {
        &mut self.boundaries
    }

    pub(crate) fn paging_mut(&mut self) -> &mut Option<Paging> {
        &mut self.paging
    }

    #[cfg(test)]
    pub(crate) fn stored_tiles_mut(&mut self) -> &mut Vec<(Dimension, usize)> {
        &mut self.stored_tiles
    }

    /// This spec with one boundary mode per coordinate dimension, its servability unchecked.
    pub(crate) fn with_modes(mut self, boundaries: &[Option<Boundary>]) -> Self {
        let coord_rank = self.projection.coordinate_rank();
        assert!(
            boundaries.len() == coord_rank,
            "TileSpec::boundaries: {} modes stated but the operand has {coord_rank} coordinate \
             dimensions",
            boundaries.len()
        );
        self.boundaries = match boundaries.iter().any(Option::is_some) {
            true => SmallVec::from_slice(boundaries),
            false => SmallVec::new(),
        };
        self
    }

    /// This spec, where a launch can serve it.
    fn checked(self, site: &str) -> Self {
        if let Err(why) = self.servable() {
            panic!("{site}: {why}");
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Monoid;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    const MAX_EDGE: [Option<Boundary>; 2] = [None, Some(Boundary::Identity(Monoid::Max))];

    /// An engine that moves memory to memory fills past the edge with zero, never a max's
    /// identity.
    #[test]
    fn an_identity_edge_moved_memory_to_memory_is_not_servable() {
        let spec = TileSpec::direct(&[M, K])
            .delivery(Delivery::AsyncPerUnit)
            .with_modes(&MAX_EDGE);
        assert_eq!(
            spec.servable(),
            Err(Decline::IdentityEdgePastDelivery(Delivery::AsyncPerUnit))
        );
    }

    /// A packed word is not one value, so no value's identity fills it.
    #[test]
    fn an_identity_edge_of_packed_values_is_not_servable() {
        let spec = TileSpec::direct(&[M, K])
            .packed(Field::Index { bits: 4 })
            .with_modes(&MAX_EDGE);
        assert_eq!(spec.servable(), Err(Decline::IdentityEdgeOfPackedValues));
    }

    /// The builders refuse what a launch could not serve, whatever order they are called in.
    #[test]
    #[should_panic(expected = "TileSpec::boundaries")]
    fn the_builders_refuse_an_unservable_spec() {
        let _ = TileSpec::direct(&[M, K])
            .delivery(Delivery::AsyncPerUnit)
            .boundaries(&MAX_EDGE);
    }

    /// A tensor map's delivery moves no tensor.
    #[test]
    #[should_panic(expected = "TileSpec::delivery")]
    fn a_tensor_spec_is_not_moved_as_a_tensor_map() {
        let _ = TileSpec::direct(&[M, K]).delivery(Delivery::Tma);
    }

    /// The edges that are servable are kept, and an all-unchecked statement stores none.
    #[test]
    fn servable_edges_are_kept() {
        let spec = TileSpec::direct(&[M, K]).boundaries(&MAX_EDGE);
        assert_eq!(spec.boundary_modes(), &MAX_EDGE);
        let unchecked = TileSpec::direct(&[M, K]).boundaries(&[None, None]);
        assert!(unchecked.boundary_modes().is_empty());
    }
}
