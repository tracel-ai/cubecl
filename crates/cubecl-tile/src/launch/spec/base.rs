//! The comptime half of an operand.

use crate::MAX_RANK;
use cubecl::zspace::SmallVec;

use super::edges::Edges;
use crate::{
    Boundary, BoundaryPolicy, Decline, DecodeInstructions, Dimension, Field, Packing, Paging,
    Projection, Storage,
};

/// The comptime half of an operand: how its dimensions address its buffer, how its edges read,
/// how its values sit in words and how its buffer is stored. Which engine moves it into a stage is
/// the Lowering's to choose ([`CopyEngine::for_move`](crate::launch::CopyEngine::for_move)).
///
/// # Assumptions
///
/// Every builder assumes the spec it returns is one a launch can serve: its masked edges read one
/// value, and packed values read no monoid's identity past their edge.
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
    /// The instructions of the device the operand is read on, which decide how its codes decode
    /// ([`DecodeInstructions`]); every code decoded from its bits until a launch binds it.
    instructions: DecodeInstructions,
    /// What this operand's storage tiles are to the windows it is read through.
    storage: Storage,
    /// How the buffer is stored: its stated storage tiles, finest first, as its
    /// [`StoragePartitioning`](crate::StoragePartitioning) reads back. Empty for a plain buffer.
    /// What a load of it covers is the kernel's to pick
    /// ([`VectorTile::new`](crate::VectorTile::new)). Read in order from the finest tile, and
    /// stated whole.
    stored_tiles: Vec<(Dimension, usize)>,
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
            instructions: DecodeInstructions::default(),
            storage: Storage::Strided,
            stored_tiles: Vec::new(),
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
    /// Where `boundaries` holds another count, its masked edges read different values, or its
    /// values are packed and an edge reads an identity.
    pub fn boundaries(self, boundaries: &[Option<Boundary>]) -> Self {
        self.with_modes(boundaries).checked("TileSpec::boundaries")
    }

    /// This spec checked as `policy` says; a spec has no launch to say which dimensions some
    /// extent could overhang, so every policy but `Unchecked` checks every one.
    ///
    /// # Panics
    ///
    /// Where its values are packed and `policy` checks an identity edge.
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

    /// The dimensions a page table resolves where the buffer is a pool of pages.
    pub(crate) fn paging(&self) -> Option<&Paging> {
        self.paging.as_ref()
    }

    /// Whether a launch can serve this spec: its edges, read through its packing and its storage
    /// tiles.
    ///
    /// # Errors
    ///
    /// [`Decline::IdentityEdgeOfPackedValues`] where packed values read an identity edge,
    /// [`Decline::MixedEdgeFills`] where its masking modes are of two different monoids, and
    /// [`Decline::CheckedInsideStorageTile`] where a checked operand is read inside its storage
    /// tile.
    pub(crate) fn servable(&self) -> Result<(), Decline> {
        self.edges().servability()
    }

    /// The facts that decide how a launch reads this spec's edges.
    pub(crate) fn edges(&self) -> Edges<'_> {
        Edges {
            modes: &self.boundaries,
            packing: self.packing,
            storage: self.storage,
        }
    }

    /// The spec a launch derives for an operand, its servability unchecked.
    pub(crate) fn derived(
        projection: Projection,
        boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
        units: usize,
        packing: Packing,
        storage: Storage,
        stored_tiles: Vec<(Dimension, usize)>,
    ) -> Self {
        TileSpec {
            projection,
            boundaries,
            units,
            packing,
            instructions: DecodeInstructions::default(),
            storage,
            stored_tiles,
            paging: None,
        }
    }

    /// How this operand's values sit in its binding.
    pub(crate) fn packing(&self) -> Packing {
        self.packing
    }

    /// The instructions of the device this operand is read on.
    pub(crate) fn decode_instructions(&self) -> DecodeInstructions {
        self.instructions
    }

    /// This spec read on a device of `instructions`.
    pub(crate) fn read_with(mut self, instructions: DecodeInstructions) -> Self {
        self.instructions = instructions;
        self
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Monoid;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    const MAX_EDGE: [Option<Boundary>; 2] = [None, Some(Boundary::Identity(Monoid::Max))];

    /// The list is shaped over coordinate dimensions, and the builder is where a hand-built spec
    /// learns that, rather than the kernel as it expands.
    #[test]
    #[should_panic(expected = "2 coordinate dimensions")]
    fn boundaries_name_every_coordinate_dimension() {
        let _ = TileSpec::direct(&[M, K]).boundaries(&[None]);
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
