//! The planes below one region, each once ([`Planes`]).

use cubecl::{prelude::*, unexpanded};

use super::region::each_below;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::coverage::Coverage;
use crate::{Region, RegionExpand};

/// The planes below one region, each once ([`Region::planes`]).
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Planes {
    #[allow(dead_code)] // Read at expansion, through `PlanesExpand`.
    region: Region,
}

#[cube]
impl Planes {
    /// The planes below `region`.
    pub(crate) fn new(region: &Region) -> Planes {
        Planes {
            region: region.clone(),
        }
    }
}

/// Host-side stand-in for `for plane in cube.planes()`; never runs.
impl IntoIterator for Planes {
    type Item = Region;
    type IntoIter = std::vec::IntoIter<Region>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

/// A walk's first step per walk level, then a loop over the plane level.
impl Iterable for PlanesExpand {
    type Item = RegionExpand;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        self.expand_with_likely_uniform(scope, false, body)
    }

    fn expand_with_likely_uniform(
        self,
        scope: &Scope,
        likely_uniform: bool,
        body: &mut dyn FnMut(&Scope, RegionExpand),
    ) {
        each_plane(self.region, scope, body, false, likely_uniform);
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        each_plane(self.region, scope, body, true, false);
    }
}

/// `body` over the planes below `region`. A plane's place is the same at every step of a walk, so
/// each walk between is read at its first step.
fn each_plane(
    region: RegionExpand,
    scope: &Scope,
    body: &mut dyn FnMut(&Scope, RegionExpand),
    unroll: bool,
    likely_uniform: bool,
) {
    match region.path().next().coverage() {
        Coverage::Distribute(ComputeScope::Plane) => {
            each_below(region, scope, body, unroll, likely_uniform)
        }
        Coverage::Walk => each_plane(
            first_below(region, scope),
            scope,
            body,
            unroll,
            likely_uniform,
        ),
        Coverage::Distribute(other) => panic!(
            "Region::planes: a level dealt to each {other:?} lies below this region before any \
             plane level, so this region has no planes of its own"
        ),
    }
}

/// The first region of the level below `region`.
fn first_below(region: RegionExpand, scope: &Scope) -> RegionExpand {
    region
        .__expand_walk_method(scope)
        .__expand_region_method(scope, 0usize.into_expand(scope))
}
