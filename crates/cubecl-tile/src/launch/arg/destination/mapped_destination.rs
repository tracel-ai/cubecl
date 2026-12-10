//! Composes a [`TileTransform`](super::TileTransform) ahead of any
//! [`Destination`](super::Destination): [`MappedDestination`].

use core::marker::PhantomData;

use cubecl::prelude::*;

use crate::launch::arg::destination::base::Destination;
use crate::launch::arg::destination::launch::DestinationLaunch;
use crate::launch::arg::destination::mapped_served::MappedServedDestination;
use crate::launch::arg::destination::transform::TileTransform;
use crate::launch::arg::destination::transform_launch::TileTransformLaunch;
use crate::space::partition::base::Partitioning;

/// A [`Destination`] that applies [`TileTransform`] `T` to every finished output tile before
/// forwarding it to inner [`Destination`] `D`.
///
/// # Assumptions
///
/// - The driving routine upholds the lifecycle assumptions of [`Destination`],
///   [`ServedDestination`](super::ServedDestination), and
///   [`OpenedDestination`](super::OpenedDestination).
/// - `T` and `D` share the same [`Partitioning`] and `T`'s output element contract matches `D`.
///
/// # Guarantees
///
/// - Every tile consumed passes through `T::apply` before `D::Opened::consume`, with zero
///   intermediate global-memory stores.
/// - `open`, `close`, and `finish` forward verbatim to `D` in uniform order.
pub struct MappedDestination<T, D> {
    _parts: PhantomData<(T, D)>,
}

#[cube]
impl<T: TileTransform, D: Destination> Destination for MappedDestination<T, D> {
    type Arg<E: Numeric> = (T::Arg<E>, D::Arg<E>);
    type Served<E: Numeric> = MappedServedDestination<T, D::Served<E>, E>;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> Self::Served<E> {
        let transform = T::serve::<E, V>(&mut arg.0, partitioning);
        let inner = D::serve::<E, V>(&mut arg.1, partitioning);
        MappedServedDestination::new(transform, inner)
    }
}

impl<T: TileTransformLaunch, D: DestinationLaunch> DestinationLaunch for MappedDestination<T, D> {
    type Operand = (T::Operand, D::Operand);

    fn arg<E: Numeric>(
        (transform, inner): Self::Operand,
    ) -> <Self::Arg<E> as LaunchArg>::RuntimeArg {
        (T::arg::<E>(transform), D::arg::<E>(inner))
    }
}
