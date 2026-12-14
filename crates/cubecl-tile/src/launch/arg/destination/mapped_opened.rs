//! Opened state of a [`MappedDestination`](super::MappedDestination): [`MappedOpenedDestination`].

use core::marker::PhantomData;

use cubecl::prelude::*;

use crate::launch::arg::destination::transform::TileTransform;
use crate::space::region::Region;
use crate::tile::base::Tile;
use crate::tile::destination::{OpenedDestination, OpenedDestinationExpand};

/// Opened destination carrying a served [`TileTransform`] ahead of an inner [`OpenedDestination`].
#[derive(CubeType)]
pub struct MappedOpenedDestination<T: TileTransform, O: OpenedDestination, E: Numeric> {
    pub(super) transform: T::Served<E>,
    pub(super) inner: O,
    #[cube(comptime)]
    pub(super) _marker: PhantomData<(T, E)>,
}

#[cube]
impl<T: TileTransform, O: OpenedDestination, E: Numeric> MappedOpenedDestination<T, O, E> {
    pub(super) fn new(transform: T::Served<E>, inner: O) -> Self {
        MappedOpenedDestination::<T, O, E> {
            transform,
            inner,
            _marker: comptime!(PhantomData),
        }
    }
}

#[cube]
impl<T: TileTransform, O: OpenedDestination, E: Numeric> OpenedDestination
    for MappedOpenedDestination<T, O, E>
{
    fn consume(&mut self, at: &Region, sum: &Tile) {
        let transformed = T::apply::<E>(&mut self.transform, at, sum);
        self.inner.consume(at, &transformed);
    }

    fn close(&mut self) {
        self.inner.close();
    }
}
