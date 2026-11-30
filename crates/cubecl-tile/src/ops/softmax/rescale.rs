//! What everything summed against a softmax's earlier blocks is multiplied by: the [`Rescale`].

use cubecl::prelude::*;

use crate::*;

/// What everything summed against a softmax's earlier blocks is multiplied by once a block is taken
/// in ([`OnlineSoftmax::step`]), each slice by its own factor ([`DimensionSlices::rescale`]).
#[derive(CubeType)]
pub struct Rescale<E: Float> {
    factors: Array<E>,
    /// Whether any slice's factor is not 1.
    moved: bool,
    /// Whether `moved` is worth a branch: the softmax rescales only past a headroom.
    #[cube(comptime)]
    lazy: bool,
}

#[cube]
impl<E: Float> Rescale<E> {
    /// The rescale of a block whose slices are multiplied by `factors`, any of them not 1 where
    /// `moved`, `lazy` where the softmax rescales only past a headroom.
    pub(crate) fn new(factors: Array<E>, moved: bool, #[comptime] lazy: bool) -> Rescale<E> {
        Rescale::<E> {
            factors,
            moved,
            lazy,
        }
    }

    pub(crate) fn factors(&self) -> &Array<E> {
        &self.factors
    }

    pub(crate) fn moved(&self) -> bool {
        self.moved
    }

    pub(crate) fn lazy(&self) -> comptime_type!(bool) {
        comptime!(self.lazy)
    }
}

impl<E: Float> RescaleExpand<E> {
    pub(crate) fn lazy(&self) -> bool {
        self.lazy
    }
}
