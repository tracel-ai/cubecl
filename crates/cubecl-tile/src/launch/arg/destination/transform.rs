//! Device-side tile transform composed ahead of a [`Destination`](super::Destination):
//! [`TileTransform`].

use cubecl::prelude::*;

use crate::space::partition::base::Partitioning;
use crate::space::region::Region;
use crate::tile::base::Tile;

/// A family of device-side tile transforms applied to each finished output tile before a
/// downstream [`TileTransform`] or [`Destination`](super::Destination) consumes it.
///
/// # Assumptions
///
/// - [`serve`](Self::serve) is called once per kernel launch under the routine's `partitioning`.
/// - [`apply`](Self::apply) is called under the same `partitioning` whose [`Unbound`](crate::launch::Unbound)
///   built its argument, with `at` inside the routine's output space.
///
/// # Guarantees
///
/// - [`apply`](Self::apply) transforms `sum` into a [`Tile`] over the same [`Region`] and element
///   contract expected by the next stage without issuing barriers outside the owner's scope.
#[cube]
pub trait TileTransform: Send + Sync + 'static {
    /// Launch argument carrying the transform's runtime operands and comptime configuration.
    type Arg<E: Numeric>: LaunchArg + CubeType;
    /// Served device state built once per launch by [`serve`](Self::serve).
    type Served<E: Numeric>: CubeType<ExpandType: Clone> + Clone;

    /// Build the transform's device state once under `partitioning` for vector width `V`.
    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> Self::Served<E>;

    /// Transform the finished tile `sum` at region `at`.
    fn apply<E: Numeric>(served: &mut Self::Served<E>, at: &Region, sum: &Tile) -> Tile;
}
