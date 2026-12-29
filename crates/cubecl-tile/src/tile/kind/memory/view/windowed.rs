//! A buffer read and written through its [`Window`], the one layer that checks bounds.

use cubecl::prelude::barrier::Barrier;
use cubecl::prelude::*;
use cubecl_std::tensor::{
    View, ViewExpand, ViewMut, ViewMutExpand, ViewOperations, ViewOperationsExpand,
    ViewOperationsMut, ViewOperationsMutExpand,
    layout::{CoordsDyn, Layout, LayoutExpand},
};

use super::super::Window;

/// A buffer addressed through `window`, which alone checks bounds.
///
/// A checked read compares every dimension against the buffer once ([`Window::holds`]), reads the
/// buffer unchecked at the position clamped onto its edge, and zeroes what lies past it. Every
/// dimension, not only those the window names a boundary on: a window opened at a box larger than
/// its buffer leaves it along a dimension that names none. Read as a window layered over the
/// buffer, each layer below would check again, the buffer's every axis and its length, and select
/// the value once per layer. A read past the edge that must not reach the buffer at all is
/// [`PastEdge::Skip`].
#[derive(CubeType, Clone)]
pub struct WindowedView<'a, T: CubePrimitive> {
    buffer: View<'a, T, CoordsDyn>,
    window: Window,
    #[cube(comptime)]
    past_edge: PastEdge,
}

/// What a checked read past the window's edge does with the buffer behind it, whose value it drops.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PastEdge {
    /// Reads the cell the position clamps onto: a load, which nothing sees.
    Clamp,
    /// Reads nothing: a read runs a caller's code, which may write as it produces its value, and
    /// would write the cell the position clamps onto a second time.
    Skip,
}

/// The mutable twin of [`WindowedView`]: a checked write lands only inside the window's bounds.
#[derive(CubeType, Clone)]
pub struct WindowedViewMut<'a, T: CubePrimitive> {
    buffer: ViewMut<'a, T, CoordsDyn>,
    window: Window,
}

#[cube]
impl<'a, T: CubePrimitive> WindowedView<'a, T> {
    pub fn new(
        buffer: View<'a, T, CoordsDyn>,
        window: Window,
        #[comptime] past_edge: PastEdge,
    ) -> Self {
        WindowedView::<'a, T> {
            buffer,
            window,
            past_edge,
        }
    }

    /// This view as a plain [`View`].
    pub fn view(self) -> View<'a, T, CoordsDyn> {
        intrinsic!(|scope| ViewExpand::new(scope, self))
    }
}

#[cube]
impl<'a, T: CubePrimitive> WindowedView<'a, T> {
    /// What a checked read past the window's edge does: as the view was opened.
    fn past_edge(&self) -> comptime_type!(PastEdge) {
        comptime!(self.past_edge)
    }
}

#[cube]
impl<'a, T: CubePrimitive> WindowedViewMut<'a, T> {
    pub fn new(buffer: ViewMut<'a, T, CoordsDyn>, window: Window) -> Self {
        WindowedViewMut::<'a, T> { buffer, window }
    }

    /// This view as a plain [`ViewMut`].
    pub fn view_mut(self) -> ViewMut<'a, T, CoordsDyn> {
        intrinsic!(|scope| ViewMutExpand::new(scope, self))
    }
}

#[cube]
impl<'a, T: CubePrimitive> WindowedViewMut<'a, T> {
    /// What a checked read past the window's edge does: a written buffer is always safe to load
    /// at the clamped cell.
    fn past_edge(&self) -> comptime_type!(PastEdge) {
        comptime!(PastEdge::Clamp)
    }
}

/// The position `pos` of `window` lands on in its buffer, and the position a checked read
/// addresses instead: clamped onto the edge on every dimension, so it never leaves the buffer,
/// whatever the read then keeps.
#[cube]
fn addressed(window: &Window, pos: CoordsDyn) -> (CoordsDyn, bool) {
    let in_bounds = window.is_in_bounds(pos.clone());
    let clamped = window.clone().edge_clamped();
    (clamped.to_source_pos(pos), in_bounds)
}

/// A checked read of `buffer` through `window` at `pos`, `mask_value` past the window's edge,
/// reaching the buffer there as `past_edge` says.
#[cube]
fn read_through_edge<T: CubePrimitive, V: ViewOperations<T, CoordsDyn>>(
    buffer: &V,
    window: &Window,
    pos: CoordsDyn,
    mask_value: T,
    #[comptime] past_edge: PastEdge,
) -> T {
    let (pos, in_bounds) = addressed(window, pos);
    match past_edge {
        PastEdge::Clamp => select(in_bounds, buffer.read_unchecked(pos), mask_value),
        PastEdge::Skip => read_inside::<T, V>(buffer, pos, in_bounds, mask_value),
    }
}

/// `buffer` at `pos` where `in_bounds`, read only there, and `mask_value` elsewhere.
#[cube]
fn read_inside<T: CubePrimitive, V: ViewOperations<T, CoordsDyn>>(
    buffer: &V,
    pos: CoordsDyn,
    in_bounds: bool,
    mask_value: T,
) -> T {
    if in_bounds {
        buffer.read_unchecked(pos)
    } else {
        mask_value
    }
}

macro_rules! windowed_reads {
    ($ty: ident, $expand: ident, $buffer: ident) => {
        #[cube]
        impl<'a, T: CubePrimitive> ViewOperations<T, CoordsDyn> for $ty<'a, T> {
            fn read(&self, pos: CoordsDyn) -> T {
                self.buffer.read(self.window.to_source_pos(pos))
            }

            fn read_checked(&self, pos: CoordsDyn) -> T {
                self.read_masked(pos, T::cast_from(0))
            }

            fn read_masked(&self, pos: CoordsDyn, mask_value: T) -> T {
                read_through_edge::<T, $buffer<'a, T, CoordsDyn>>(
                    &self.buffer,
                    &self.window,
                    pos,
                    mask_value,
                    self.past_edge(),
                )
            }

            fn read_unchecked(&self, pos: CoordsDyn) -> T {
                self.buffer.read_unchecked(self.window.to_source_pos(pos))
            }

            fn as_linear_slice(&self, pos: CoordsDyn, end: CoordsDyn) -> &[T] {
                let pos = self.window.to_source_pos(pos);
                let end = self.window.to_source_pos(end);
                intrinsic!(|scope| {
                    ViewOperationsExpand::<T, CoordsDyn>::__expand_as_linear_slice_method(
                        &self.buffer,
                        scope,
                        pos,
                        end,
                    )
                })
            }

            fn tensor_map_load(&self, barrier: &Barrier, shared_memory: &mut [T], pos: CoordsDyn) {
                self.buffer
                    .tensor_map_load(barrier, shared_memory, self.window.to_source_pos(pos))
            }

            fn shape(&self) -> CoordsDyn {
                self.window.shape()
            }

            fn is_in_bounds(&self, pos: CoordsDyn) -> bool {
                self.window.is_in_bounds(pos)
            }
        }

        impl<'a, T: CubePrimitive> VectorizedExpand for $expand<'a, T> {
            fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
                self.buffer.__expand_vector_size_method(scope)
            }
        }
    };
}

windowed_reads!(WindowedView, WindowedViewExpand, View);
windowed_reads!(WindowedViewMut, WindowedViewMutExpand, ViewMut);

impl<'a, T: CubePrimitive> Vectorized for WindowedView<'a, T> {}
impl<'a, T: CubePrimitive> Vectorized for WindowedViewMut<'a, T> {}

#[cube]
impl<'a, T: CubePrimitive> ViewOperationsMut<T, CoordsDyn> for WindowedViewMut<'a, T> {
    fn write(&self, pos: CoordsDyn, value: T) {
        self.buffer.write(self.window.to_source_pos(pos), value);
    }

    fn write_checked(&self, pos: CoordsDyn, value: T) {
        let in_bounds = self.window.is_in_bounds(pos.clone());
        let pos = self.window.to_source_pos(pos);
        if in_bounds {
            self.buffer.write(pos, value);
        }
    }

    fn as_linear_slice_mut(&self, pos: CoordsDyn, end: CoordsDyn) -> &mut [T] {
        let pos = self.window.to_source_pos(pos);
        let end = self.window.to_source_pos(end);
        intrinsic!(|scope| {
            ViewOperationsMutExpand::<T, CoordsDyn>::__expand_as_linear_slice_mut_method(
                &self.buffer,
                scope,
                pos,
                end,
            )
        })
    }

    fn tensor_map_store(&self, shared_memory: &[T], pos: CoordsDyn) -> Pending<()> {
        self.buffer
            .tensor_map_store(shared_memory, self.window.to_source_pos(pos))
    }
}
