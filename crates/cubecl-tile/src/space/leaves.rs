//! The regions at a partitioning's innermost level below one region ([`Leaves`]).

use cubecl::{prelude::*, unexpanded};

use super::region::each_below;
use crate::{Region, RegionExpand};

/// The regions at a partitioning's innermost level below one region ([`Region::leaves`]).
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Leaves {
    #[allow(dead_code)] // Read at expansion, through `LeavesExpand`.
    region: Region,
}

#[cube]
impl Leaves {
    /// The leaves below `region`.
    pub(crate) fn new(region: &Region) -> Leaves {
        Leaves {
            region: region.clone(),
        }
    }
}

/// Host-side stand-in for `for unit in plane.leaves()`; never runs.
impl IntoIterator for Leaves {
    type Item = Region;
    type IntoIter = std::vec::IntoIter<Region>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

/// One loop per level between the region and the partitioning's innermost level.
impl Iterable for LeavesExpand {
    type Item = RegionExpand;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        self.expand_with_no_speculate(scope, false, body)
    }

    fn expand_with_no_speculate(
        self,
        scope: &Scope,
        no_speculate: bool,
        body: &mut dyn FnMut(&Scope, RegionExpand),
    ) {
        each_leaf(self.region, scope, body, false, no_speculate);
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        each_leaf(self.region, scope, body, true, false);
    }
}

/// `body` over every region at the bottom of `region`'s partitioning below it.
fn each_leaf(
    region: RegionExpand,
    scope: &Scope,
    body: &mut dyn FnMut(&Scope, RegionExpand),
    unroll: bool,
    no_speculate: bool,
) {
    if region.path().at_bottom() {
        body(scope, region)
    } else {
        each_leaf_below(region, scope, body, unroll, no_speculate)
    }
}

/// `body` over every region at the bottom of the partitioning below each region of the level
/// below `region`.
fn each_leaf_below(
    region: RegionExpand,
    scope: &Scope,
    body: &mut dyn FnMut(&Scope, RegionExpand),
    unroll: bool,
    no_speculate: bool,
) {
    let mut below =
        |scope: &Scope, child: RegionExpand| each_leaf(child, scope, body, unroll, no_speculate);
    each_below(region, scope, &mut below, unroll, no_speculate)
}
