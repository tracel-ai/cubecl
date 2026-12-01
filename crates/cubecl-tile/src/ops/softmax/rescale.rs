//! What everything summed against a softmax's earlier blocks is multiplied by: the [`Rescale`].

use cubecl::prelude::*;

/// What everything summed against a softmax's earlier blocks is multiplied by once a block is taken
/// in ([`OnlineSoftmax::step`](crate::ops::softmax::OnlineSoftmax::step)), each slice by its own
/// factor ([`DimensionSlices::rescale`](crate::DimensionSlices::rescale)).
#[derive(CubeType)]
pub struct Rescale<E: Float> {
    /// The factor each slice is multiplied by, read by the slice's index.
    pub factors: Array<E>,
    /// Whether any slice's factor is not 1.
    pub moved: bool,
    /// Whether `moved` is worth a branch: the softmax rescales only past a headroom.
    #[cube(comptime)]
    pub lazy: bool,
}
