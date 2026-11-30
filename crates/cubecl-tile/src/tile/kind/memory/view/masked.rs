use cubecl::prelude::*;
use cubecl_std::tensor::{View, ViewMut, layout::Coordinates};

/// A [`View`] plus a comptime `check` flag: reads past the overhang return its fill, zero unless
/// one is given ([`Boundary::Identity`](crate::Boundary::Identity)), writes skip.
#[derive(CubeType)]
pub struct Masked<'a, T: CubePrimitive, C: Coordinates + 'a> {
    view: View<'a, T, C>,
    #[cube(comptime)]
    check: bool,
    fill: ComptimeOption<T>,
}

#[cube]
impl<'a, T: CubePrimitive, C: Coordinates + 'a> Masked<'a, T, C> {
    pub fn new(view: View<'a, T, C>, #[comptime] check: bool) -> Self {
        Masked::<'a, T, C> {
            view,
            check,
            fill: ComptimeOption::new_None(),
        }
    }

    /// [`new`](Self::new), reads past the overhang returning `fill` instead of zero.
    pub fn filled(view: View<'a, T, C>, #[comptime] check: bool, fill: T) -> Self {
        Masked::<'a, T, C> {
            view,
            check,
            fill: ComptimeOption::new_Some(fill),
        }
    }

    pub fn read(&self, pos: C) -> T {
        if comptime!(self.check) {
            self.read_masked(pos)
        } else {
            // `check == false`: the launch proved this access in-bounds.
            self.view.read_unchecked(pos)
        }
    }

    /// The value at `pos`, untested: the reader proved it in bounds, so reading past them is out
    /// of bounds, not masked.
    pub fn read_unchecked(&self, pos: C) -> T {
        self.view.read_unchecked(pos)
    }

    /// Whether `pos` lands on real data; always `true` when `check` is `false`.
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
impl<'a, T: CubePrimitive, C: Coordinates + 'a> Masked<'a, T, C> {
    /// The value at `pos`, or past the overhang the fill: the one given, or zero.
    fn read_masked(&self, pos: C) -> T {
        if comptime!(self.fill.is_some()) {
            self.view.read_masked(pos, self.fill.unwrap())
        } else {
            self.view.read_checked(pos)
        }
    }

    /// Whether the launch proved every access in bounds, so a read tests nothing and an address is
    /// the value's.
    pub(crate) fn reads_unmasked(&self) -> comptime_type!(bool) {
        comptime!(!self.check)
    }

    /// Whether the non-empty box at `pos` with `extent` is wholly in bounds.
    pub(crate) fn block_in_bounds(&self, pos: C, extent: C) -> bool {
        if comptime!(self.check) {
            self.view.is_in_bounds(far_corner::<C>(pos, extent))
        } else {
            true.runtime()
        }
    }
}

#[cube]
impl<'a, T: CubePrimitive, C: Coordinates + 'static> Masked<'a, T, C> {
    /// The buffer the stage's arrangement places at `pos`, spanning `size`: the address `ldmatrix`
    /// reads. Panics where the view masks.
    pub(crate) fn line_slice(&self, pos: C, size: C) -> &[T] {
        comptime!(assert!(
            !self.check,
            "Masked::line_slice: an address reads past the overhang a masked read would zero; \
             serve the operand from a stage whose accesses the launch proved in bounds"
        ));
        self.view
            .clone()
            .slice_unchecked(pos, size)
            .as_linear_slice()
    }

    /// The one item at `pos` as a run of the buffer, what an async copy reads by address: empty
    /// where the view masks and `pos` falls past the bound, so the copy reads nothing and the
    /// engine zero-fills the item a masked read would have zeroed.
    pub(crate) fn item_run(&self, pos: C) -> &[T] {
        let one = C::from_int(pos.clone(), 1i64);
        let run = self
            .view
            .clone()
            .slice_unchecked(pos.clone(), one)
            .as_linear_slice();
        if comptime!(self.check) {
            &run[0..select(self.view.is_in_bounds(pos), 1usize, 0usize)]
        } else {
            run
        }
    }
}

#[cube]
impl<'a, T: CubePrimitive, C: Coordinates + 'a> Masked<'a, T, C> {
    pub(crate) fn check(&self) -> comptime_type!(bool) {
        comptime!(self.check)
    }
}

impl<'a, T: CubePrimitive, C: Coordinates + 'a> MaskedExpand<'a, T, C> {
    pub(crate) fn check(&self) -> bool {
        self.check
    }
}

/// The mutable twin of [`Masked`].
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

    pub fn shape(&self) -> C {
        self.view.shape()
    }
}

#[cube]
impl<'a, T: CubePrimitive, C: Coordinates + 'a> MaskedMut<'a, T, C> {
    /// Mutable counterpart to [`Masked::block_in_bounds`].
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

/// The last position of the non-empty box at `pos` with `extent`.
#[cube]
fn far_corner<C: Coordinates>(pos: C, extent: C) -> C {
    let one = C::from_int(pos.clone(), 1i64);
    C::sub(C::add(pos, extent), one)
}
