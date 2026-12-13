//! Bounds an operand's placed index or run hands to [`Region::walk_within`](crate::Region::walk_within).

use cubecl::prelude::*;

use super::base::{Space, SpaceExpand};
use super::dimension::Dimension;
use super::region::RegionExpand;
use super::walk::base::{Walk, WalkExpand};

/// A value whose placed run or index entry can bound a walk below a
/// [`Region`](crate::Region) ([`Region::walk_within`](crate::Region::walk_within)).
///
/// # Assumptions
///
/// - `Self::ExpandType` implements [`WalkBoundedExpand`] consistently with the value's runtime
///   bounds.
///
/// # Guarantees
///
/// - Values implementing this trait can be passed to [`Region::walk_within`](crate::Region::walk_within).
pub trait WalkBounded: CubeType<ExpandType: WalkBoundedExpand> {}

/// Expansion-time bounds of a [`WalkBounded`] value, read by
/// [`Region::walk_within`](crate::Region::walk_within).
///
/// # Assumptions
///
/// - Whenever [`run_dimension`](Self::run_dimension) returns `Some(dimension)`,
///   [`runtime_extent`](Self::runtime_extent) returns a valid runtime extent along `dimension`
///   for the current region.
///
/// # Guarantees
///
/// - [`run_dimension`](Self::run_dimension) and [`entry_in_range`](Self::entry_in_range) mutate
///   neither `self` nor any compilation state.
/// - [`runtime_extent`](Self::runtime_extent) emits only the IR needed to read the bound along
///   `dimension`.
pub trait WalkBoundedExpand {
    /// The dimension along which this value places a run, if any.
    fn run_dimension(&self) -> Option<Dimension>;

    /// The runtime extent of this value along `dimension`.
    fn runtime_extent(&self, scope: &Scope, dimension: Dimension) -> NativeExpand<usize>;

    /// Whether the placed index entry names a valid coordinate or non-empty run, if an entry has
    /// been read.
    fn entry_in_range(&self) -> Option<NativeExpand<bool>>;
}

/// Expands [`Region::walk_within`](super::Region::walk_within) over `bounds`.
pub(crate) fn walk_within_bounds<B: WalkBoundedExpand>(
    this: &RegionExpand,
    scope: &Scope,
    bounds: &B,
) -> WalkExpand {
    let child = this.__expand_child_method(scope);
    let box_space = SpaceExpand::comptime(&child);
    let run = bounds
        .run_dimension()
        .filter(|&dimension| box_space.contains(dimension) && box_space.is_dynamic(dimension));
    let sized = match run {
        Some(dimension) => with_extent::expand(
            scope,
            &child,
            box_space.position(dimension),
            bounds.runtime_extent(scope, dimension),
        ),
        None => child,
    };
    let level = this.path().next();
    let mut walk = Walk::__expand_of(scope, &sized, level.clone(), this.clone());
    *walk.run_mut() = run
        .filter(|&dimension| level.dimensions().eq([dimension]) && !level.is_reversed(dimension));
    // A walk stepping the run itself is as long as the run, empty for an empty one.
    match (bounds.entry_in_range(), walk.run()) {
        (Some(in_range), None) => over_what_is_held::expand(scope, walk, in_range),
        _ => walk,
    }
}

/// `walk`, a fresh one, over all its regions, or none where the tile walked holds nothing.
#[cube]
fn over_what_is_held(walk: Walk, in_range: bool) -> Walk {
    let steps = select(in_range, walk.total(), 0usize);
    walk.range(0usize, steps)
}

/// `space` with the runtime size of its dynamic dimension at `p` set to `extent`.
#[cube]
fn with_extent(space: &Space, #[comptime] p: usize, extent: usize) -> Space {
    let mut sizes = Sequence::<usize>::new();
    #[unroll]
    for i in 0..comptime!(space.rank()) {
        if i == p {
            sizes.push(extent);
        } else {
            sizes.push(space.runtime_extent_at(i));
        }
    }
    Space::with_sizes(&comptime!(space.clone()), sizes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::extent::Extent;
    use crate::space::partition::base::Partitioning;
    use crate::space::partition::levels::Levels;
    use crate::space::region::Region;
    use crate::test_scope::test_scope;
    use cubecl::ir::{ElemType, ExpandValue, UIntKind};

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    struct StubBounds {
        run: Option<Dimension>,
        extent: Option<NativeExpand<usize>>,
        in_range: Option<NativeExpand<bool>>,
    }

    impl WalkBoundedExpand for StubBounds {
        fn run_dimension(&self) -> Option<Dimension> {
            self.run
        }

        fn runtime_extent(&self, _scope: &Scope, _dimension: Dimension) -> NativeExpand<usize> {
            self.extent
                .expect("test stub should hold an extent when run_dimension is Some")
        }

        fn entry_in_range(&self) -> Option<NativeExpand<bool>> {
            self.in_range
        }
    }

    fn dynamic_k_root(scope: &Scope) -> RegionExpand {
        let space = Space::from_extents(&[(M, Extent::Static(16)), (K, Extent::Dynamic)]);
        let levels = Levels::leaf(&[(M, 16), (K, 8)]).walk_every(&[K]).build();
        let partitioning = Partitioning::new(space, levels);
        let mut sizes = Sequence::<usize>::__expand_new(scope);
        sizes.__expand_push_method(
            scope,
            ExpandValue::constant(16u64.into(), ElemType::UInt(UIntKind::U64)).into(),
        );
        sizes.__expand_push_method(
            scope,
            ExpandValue::constant(32u64.into(), ElemType::UInt(UIntKind::U64)).into(),
        );
        let space_expand = Space::__expand_with_sizes(scope, &partitioning.space().clone(), sizes);
        Region::__expand_rooted(scope, &space_expand, partitioning.levels().to_vec(), 0)
    }

    #[test]
    fn walk_within_bounds_leaves_unbounded_walk_untagged() {
        let scope = test_scope();
        let region = dynamic_k_root(&scope);
        let unbounded = StubBounds {
            run: None,
            extent: None,
            in_range: None,
        };
        let walk = walk_within_bounds(&region, &scope, &unbounded);
        assert_eq!(walk.run(), None);
    }

    #[test]
    fn walk_within_bounds_tags_walk_along_dynamic_run_dimension() {
        let scope = test_scope();
        let region = dynamic_k_root(&scope);
        let run_extent = ExpandValue::constant(24u64.into(), ElemType::UInt(UIntKind::U64)).into();
        let bounded_run = StubBounds {
            run: Some(K),
            extent: Some(run_extent),
            in_range: None,
        };
        let walk = walk_within_bounds(&region, &scope, &bounded_run);
        assert_eq!(walk.run(), Some(K));
    }

    #[test]
    fn walk_within_bounds_guards_non_run_walk_by_entry_in_range() {
        let scope = test_scope();
        let region = dynamic_k_root(&scope);
        let in_range = ExpandValue::constant(0u64.into(), ElemType::Bool).into();
        let guarded = StubBounds {
            run: None,
            extent: None,
            in_range: Some(in_range),
        };
        let walk = walk_within_bounds(&region, &scope, &guarded);
        assert_eq!(walk.run(), None);
    }
}
