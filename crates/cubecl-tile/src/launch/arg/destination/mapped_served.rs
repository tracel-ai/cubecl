//! Served state of a [`MappedDestination`](super::MappedDestination): [`MappedServedDestination`].

use core::marker::PhantomData;

use cubecl::prelude::*;

use crate::launch::arg::destination::mapped_opened::MappedOpenedDestination;
use crate::launch::arg::destination::transform::TileTransform;
use crate::space::region::Region;
use crate::tile::base::Tile;
use crate::tile::destination::{ServedDestination, ServedDestinationExpand};

/// Served destination carrying a served [`TileTransform`] ahead of an inner [`ServedDestination`].
#[derive(CubeType)]
pub struct MappedServedDestination<T: TileTransform, S: ServedDestination, E: Numeric> {
    pub(super) transform: T::Served<E>,
    pub(super) inner: S,
    #[cube(comptime)]
    pub(super) _marker: PhantomData<(T, E)>,
}

#[cube]
impl<T: TileTransform, S: ServedDestination, E: Numeric> MappedServedDestination<T, S, E> {
    pub(super) fn new(transform: T::Served<E>, inner: S) -> Self {
        MappedServedDestination::<T, S, E> {
            transform,
            inner,
            _marker: comptime!(PhantomData),
        }
    }
}

#[cube]
impl<T: TileTransform, S: ServedDestination, E: Numeric> ServedDestination
    for MappedServedDestination<T, S, E>
{
    type Opened = MappedOpenedDestination<T, S::Opened, E>;

    fn tile(&self) -> Tile {
        self.inner.tile()
    }

    fn open(&self, owner: &Region, sum: &Tile) -> Self::Opened {
        let inner = self.inner.open(owner, sum);
        MappedOpenedDestination::new(self.transform.clone(), inner)
    }

    fn writes_directly(&self) -> comptime_type!(bool) {
        comptime!(false)
    }

    fn finish(&self) {
        self.inner.finish();
    }
}
