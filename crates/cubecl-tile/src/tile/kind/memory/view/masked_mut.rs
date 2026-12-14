use cubecl::prelude::*;
use cubecl_std::tensor::{ViewMut, layout::Coordinates};

use super::masked::far_corner;

/// The mutable twin of [`Masked`](crate::kind::Masked).
#[derive(CubeType)]
pub struct MaskedMut<'a, T: CubePrimitive, C: Coordinates + 'a> {
    view: ViewMut<'a, T, C>,
    #[cube(comptime)]
    check: bool,
}

#[cube]
impl<'a, T: CubePrimitive, C: Coordinates + 'a> MaskedMut<'a, T, C> {
    pub fn new(view: ViewMut<'a, T, C>, #[comptime] check: bool) -> Self {
        MaskedMut::<'a, T, C> { view, check }
    }

    pub fn read(&self, pos: C) -> T {
        if comptime!(self.check) {
            self.view.read_checked(pos)
        } else {
            self.view.read_unchecked(pos)
        }
    }

    pub fn write(&mut self, pos: C, value: T) {
        if comptime!(self.check) {
            self.view.write_checked(pos, value);
        } else {
            self.view.write(pos, value);
        }
    }

    /// Whether a write at `pos` lands; always `true` where writes are unchecked.
    pub fn is_in_bounds(&self, pos: C) -> bool {
        if comptime!(self.check) {
            self.view.is_in_bounds(pos)
        } else {
            true.runtime()
        }
    }

    pub fn shape(&self) -> C {
        self.view.shape()
    }
}

#[cube]
impl<'a, T: CubePrimitive, C: Coordinates + 'a> MaskedMut<'a, T, C> {
    /// Mutable counterpart to [`Masked::block_in_bounds`](crate::Masked::block_in_bounds).
    pub(crate) fn block_in_bounds(&self, pos: C, extent: C) -> bool {
        if comptime!(self.check) {
            self.view.is_in_bounds(far_corner::<C>(pos, extent))
        } else {
            true.runtime()
        }
    }
}

#[cube]
impl<'a, T: CubePrimitive, C: Coordinates + 'a> MaskedMut<'a, T, C> {
    pub(crate) fn check(&self) -> comptime_type!(bool) {
        comptime!(self.check)
    }
}

impl<'a, T: CubePrimitive, C: Coordinates + 'a> MaskedMutExpand<'a, T, C> {
    pub(crate) fn check(&self) -> bool {
        self.check
    }
}
