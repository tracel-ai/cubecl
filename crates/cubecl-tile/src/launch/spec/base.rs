//! The comptime half of an operand.

use crate::MAX_RANK;
use cubecl::zspace::SmallVec;

use crate::{
    Boundary, BoundaryPolicy, Decline, Dimension, Field, Packing, Paging, Projection, Storage,
};
use crate::{Delivery, Issuer, Monoid};

/// The comptime half of an operand: how its dimensions address its buffer, how its edges read,
/// how its values sit in words, how its buffer is stored and who moves it into a stage.
///
/// # Assumptions
///
/// Every builder assumes the spec it returns is one a launch can serve: every edge it checks
/// reads through its delivery, its masked edges read one value, packed values read no monoid's
/// identity past their edge, and its delivery moves a tensor's lines, not a tensor map's box.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct TileSpec {
    /// How this operand's dimensions address its buffer's physical ones.
    projection: Projection,
    /// Out-of-bounds handling per coordinate dimension; `None` or an empty list is unchecked.
    boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
    /// The launch's units per cube, `0` when unknown.
    units: usize,
    /// How this operand's values sit in its binding.
    packing: Packing,
    /// What this operand's storage tiles are to the windows it is read through.
    storage: Storage,
    /// How the buffer is stored: its stated storage tiles, finest first, as its
    /// [`StoragePartitioning`](crate::StoragePartitioning) reads back. Empty for a plain buffer.
    /// What a load of it covers is the kernel's to pick
    /// ([`VectorTile::new`](crate::VectorTile::new)). Read in order from the finest tile, and
    /// stated whole.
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
    /// # Assumptions
    ///
    /// `boundaries` holds one mode per coordinate dimension of the operand.
    ///
    /// # Panics
    ///
    /// Where `boundaries` holds another count, its delivery fills an identity edge with zero, its
    /// masked edges read different values, or its values are packed and an edge reads an
    /// identity.
    pub fn boundaries(self, boundaries: &[Option<Boundary>]) -> Self {
        self.with_modes(boundaries).checked("TileSpec::boundaries")
    }

    /// This spec checked as `policy` says; a spec has no launch to say which dimensions some
    /// extent could overhang, so every policy but `Unchecked` checks every one.
    ///
    /// # Panics
    ///
    /// Where `policy` checks an identity edge its delivery fills with zero, or its values are
    /// packed and `policy` checks an identity edge.
    pub fn boundary(self, policy: BoundaryPolicy) -> Self {
        let modes = policy_modes(&self, policy);
        self.boundaries(&modes)
    }

    /// This spec with its binding holding `u32` words of `field`-wide values.
    ///
    /// # Panics
    ///
    /// Where an edge of the spec reads a monoid's identity.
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
    /// Where an edge of the spec reads a monoid's identity.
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
    /// For [`Tma`](Delivery::Tma), which moves a tensor map rather than a tensor, or a delivery
    /// that fills an identity edge of the spec with zero.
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

    /// This spec with its windows reading its storage tiles as `storage` says, rather than as a
    /// launch derives it from the binding.
    pub fn with_storage(mut self, storage: Storage) -> Self {
        self.storage = storage;
        self
    }

    /// This spec for a launch of `count` units per cube.
    pub fn cube_units(mut self, count: usize) -> Self {
        self.units = count;
        self
    }

    /// Whether any of this operand's edges is checked.
    pub fn is_checked(&self) -> bool {
        self.boundaries.iter().any(Option::is_some)
    }

    /// How this operand's dimensions address its buffer's physical ones.
    pub fn projection(&self) -> &Projection {
        &self.projection
    }

    /// What this operand's storage tiles are to the windows it is read through.
    pub fn storage(&self) -> Storage {
        self.storage
    }
}

impl TileSpec {
    /// Out-of-bounds handling per coordinate dimension; empty where the operand is unchecked.
    pub(crate) fn boundary_modes(&self) -> &[Option<Boundary>] {
        &self.boundaries
    }

    /// The buffer's stated storage tiles, finest first; empty for a plain buffer.
    pub(crate) fn stored_tiles(&self) -> &[(Dimension, usize)] {
        &self.stored_tiles
    }

    /// Who moves this operand into a stage.
    pub(crate) fn delivered_by(&self) -> Delivery {
        self.delivery
    }

    /// The dimensions a page table resolves where the buffer is a pool of pages.
    pub(crate) fn paging(&self) -> Option<&Paging> {
        self.paging.as_ref()
    }

    /// Whether a launch can serve this spec: its edges read by its delivery, its packing and its
    /// storage tiles.
    ///
    /// # Errors
    ///
    /// [`Decline::IdentityEdgePastDelivery`] where its delivery fills an identity edge with zero,
    /// [`Decline::IdentityEdgeOfPackedValues`] where packed values read an identity edge,
    /// [`Decline::MixedEdgeFills`] where its masking modes are of two different monoids,
    /// [`Decline::CheckedInsideStorageTile`] where a checked operand is read inside its storage
    /// tile, and [`Decline::TensorMovedAsTensorMap`] where its delivery moves a tensor map.
    pub(crate) fn servable(&self) -> Result<(), Decline> {
        servability(self)
    }

    /// The spec a launch derives for an operand, its servability unchecked.
    pub(crate) fn derived(
        projection: Projection,
        boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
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

    pub(crate) fn boundary_modes_mut(&mut self) -> &mut SmallVec<[Option<Boundary>; MAX_RANK]> {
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
        self.boundaries = if boundaries.iter().any(Option::is_some) {
            SmallVec::from_slice(boundaries)
        } else {
            SmallVec::new()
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

/// The modes `policy` gives every coordinate dimension of `spec`.
fn policy_modes(spec: &TileSpec, policy: BoundaryPolicy) -> Vec<Option<Boundary>> {
    let mode = match policy {
        BoundaryPolicy::Unchecked => None,
        BoundaryPolicy::Every(boundary)
        | BoundaryPolicy::AnyExtent(boundary)
        | BoundaryPolicy::Overhanging(boundary) => Some(boundary),
    };
    vec![mode; spec.projection.coordinate_rank()]
}

/// [`TileSpec::servable`].
fn servability(spec: &TileSpec) -> Result<(), Decline> {
    for &boundary in spec.boundaries.iter().flatten() {
        spec.delivery.reads_edge(boundary)?;
    }
    if !matches!(spec.packing, Packing::Plain)
        && Boundary::edge_identity(&spec.boundaries).is_some()
    {
        return Err(Decline::IdentityEdgeOfPackedValues);
    }
    // A masked read fills every position past an edge with one value: zero is the sum's identity.
    let mut fills = spec
        .boundaries
        .iter()
        .flatten()
        .filter_map(|boundary| match boundary {
            Boundary::Zero => Some(Monoid::Sum),
            Boundary::Identity(monoid) => Some(*monoid),
            Boundary::Clamp => None,
        });
    if let Some(first) = fills.next()
        && fills.any(|other| other != first)
    {
        return Err(Decline::MixedEdgeFills);
    }
    // A checked operand masks every window from the root down, and inside its storage tile a
    // window is read as one unmasked run, so such a launch cannot expand.
    if let Storage::Tiled(Some(level)) = spec.storage
        && !spec.boundaries.is_empty()
    {
        return Err(Decline::CheckedInsideStorageTile { level });
    }
    match spec.delivery.issuer() {
        Issuer::Unit => Ok(()),
        Issuer::Cube => Err(Decline::TensorMovedAsTensorMap(spec.delivery)),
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

    /// The list is shaped over coordinate dimensions, and the builder is where a hand-built spec
    /// learns that, rather than the kernel as it expands.
    #[test]
    #[should_panic(expected = "2 coordinate dimensions")]
    fn boundaries_name_every_coordinate_dimension() {
        let _ = TileSpec::direct(&[M, K]).boundaries(&[None]);
    }

    /// A tensor map's delivery moves no tensor.
    #[test]
    #[should_panic(expected = "TileSpec::delivery")]
    fn a_tensor_spec_is_not_moved_as_a_tensor_map() {
        let _ = TileSpec::direct(&[M, K]).delivery(Delivery::Tma);
    }

    /// A masked read fills every position past an edge with one value, so two masking modes that
    /// fill differently are refused.
    #[test]
    fn masked_edges_reading_different_values_are_not_servable() {
        let mixed = TileSpec::direct(&[M, K]).with_modes(&[Some(Boundary::Zero), MAX_EDGE[1]]);
        assert_eq!(mixed.servable(), Err(Decline::MixedEdgeFills));
    }

    /// A clamp fills nothing, so it sits beside any mask.
    #[test]
    fn a_clamp_beside_a_mask_is_servable() {
        let clamped = TileSpec::direct(&[M, K]).with_modes(&[Some(Boundary::Clamp), MAX_EDGE[1]]);
        assert_eq!(clamped.servable(), Ok(()));
    }

    /// Zero is the sum's identity, so the two fill alike.
    #[test]
    fn zero_beside_the_sums_identity_is_servable() {
        let sum = Some(Boundary::Identity(Monoid::Sum));
        let spec = TileSpec::direct(&[M, K]).with_modes(&[Some(Boundary::Zero), sum]);
        assert_eq!(spec.servable(), Ok(()));
    }

    /// A checked operand read inside its storage tile cannot be masked window by window.
    #[test]
    fn a_checked_operand_inside_its_storage_tile_is_not_servable() {
        let mut spec = TileSpec::direct(&[M, K]).with_modes(&MAX_EDGE);
        spec.storage = Storage::Tiled(Some(1));
        assert_eq!(
            spec.servable(),
            Err(Decline::CheckedInsideStorageTile { level: 1 })
        );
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
