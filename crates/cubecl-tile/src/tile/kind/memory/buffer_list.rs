//! Several buffers of one geometry bound as one write-only operand: each stored line goes to the
//! buffer its coordinates name ([`TileSpec::across_buffers`]).

use cubecl::frontend::branch::switch_expand;
use cubecl::ir::VectorSize;
use cubecl::prelude::*;
use cubecl_std::tensor::layout::{Coords1d, CoordsDyn, Layout, LayoutExpand};
use cubecl_std::tensor::{
    ViewMut, ViewOperations, ViewOperationsExpand, ViewOperationsMut, ViewOperationsMutExpand,
};

use crate::*;

/// What a [`BufferList`] is addressed by: the buffer, the line in it, then the addend's line added
/// to it, zero where the list adds nothing.
type BufferCoords = (u32, Coords1d, Coords1d);

/// How many lines of the dimension that names its buffer ([`TileSpec::across_buffers`]) each buffer
/// of a list holds: along the innermost dimension a line holds the values the buffers were pushed
/// with, along any other it holds one, so no line lies in two buffers.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct LinesPerBuffer {
    pub count: u32,
}

#[cube]
impl LinesPerBuffer {
    /// `count` lines.
    ///
    /// # Assumptions
    ///
    /// `count` is not zero.
    pub fn of_count(count: u32) -> LinesPerBuffer {
        LinesPerBuffer { count }
    }
}

/// The buffers an operand lies across, for
/// [`GlobalOperand::buffer_list`](crate::kind::GlobalOperand::buffer_list).
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct BufferList {
    /// A Position Usage, by the buffer a coordinate names.
    buffers: Sequence<Raw<Slice>>,
    lines_per_buffer: LinesPerBuffer,
    addend: ComptimeOption<Addend>,
}

/// What a list adds to each cell stored into it ([`BufferList::adding`]).
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
struct Addend {
    values: Raw<Slice>,
    /// The values one step along each axis moves, as [`RuntimeGeometry`] counts them.
    strides: Coords<u32>,
}

#[cube]
impl BufferList {
    /// No buffer yet.
    pub fn new(lines_per_buffer: LinesPerBuffer) -> BufferList {
        BufferList {
            buffers: Sequence::<Raw<Slice>>::new(),
            lines_per_buffer,
            addend: ComptimeOption::new_None(),
        }
    }

    /// This list, storing each cell plus `addend`'s cell at its coordinates, added in the output's
    /// element: a sum held in a wider one is cast first.
    ///
    /// # Assumptions
    ///
    /// - The list adds nothing yet.
    /// - `addend` holds the output's element in lines of the buffers' width `W`, and shares no
    ///   memory with them.
    /// - `geometry` has the output's axes, one cell per cell of the output. The innermost steps by
    ///   one cell, every other by a multiple of `W`, so a stored line is one line of `addend`.
    ///
    /// # Guarantees
    ///
    /// Under a checked spec ([`TileSpec::boundary`]), a cell past the output's edge reads nothing of
    /// `addend`.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where the list already adds. Where it is served, where `addend` has
    /// another line width or another count of axes than the buffers.
    pub fn adding<T: Numeric, W: Size>(
        self,
        addend: &[Vector<T, W>],
        geometry: RuntimeGeometry,
    ) -> BufferList {
        comptime!(assert!(
            self.addend.is_none(),
            "BufferList::adding: the list already adds a tensor"
        ));
        let addend = Addend {
            values: Raw::<Slice>::of::<T>(unsafe {
                addend.downcast_unchecked::<T>().as_boxed_unchecked()
            }),
            strides: geometry.strides().clone(),
        };
        BufferList {
            buffers: self.buffers,
            lines_per_buffer: self.lines_per_buffer,
            addend: ComptimeOption::new_Some(addend),
        }
    }

    /// `buffer`, bound as lines of `W` values, as the list's next buffer.
    pub fn push<T: Numeric, W: Size>(&mut self, buffer: &mut [Vector<T, W>]) {
        self.buffers.push(Raw::<Slice>::of::<T>(unsafe {
            buffer.downcast_mut_unchecked::<T>().as_boxed_unchecked()
        }));
    }
}

#[cube]
impl BufferList {
    /// The values a line of the buffers holds, as they are bound.
    ///
    /// # Assumptions
    ///
    /// The list holds a buffer, and its buffers are bound at one line width.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where an Assumption is broken.
    pub(crate) fn width(&self) -> comptime_type!(usize) {
        intrinsic!(|scope| {
            let mut widths = self
                .buffers
                .iter_cloned()
                .map(|buffer| buffer.__expand_line_width_method(scope));
            let width = widths
                .next()
                .expect("BufferList: a list should hold a buffer before it is bound");
            assert!(
                widths.all(|other| other == width),
                "BufferList: its buffers should be bound at one line width"
            );
            width
        })
    }

    /// The list as a write-only view over `layout`'s coordinates, `W` values a line.
    pub(crate) fn view_mut<T: Numeric, W: Size>(
        &mut self,
        layout: BufferLayout,
    ) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
        let lines_per_buffer = self.lines_per_buffer.clone();
        let addend = self.addend_layout::<W>(&layout);
        let layout = BufferListLayout {
            layout,
            lines_per_buffer,
            addend,
        };
        ViewMut::new::<&mut BufferList, BufferCoords>(self, layout)
    }

    /// Check that the addend lies over `axes` axes in lines of `width` values.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where it does not.
    pub(crate) fn assert_addend_lies_over(
        &self,
        #[comptime] axes: usize,
        #[comptime] width: usize,
    ) {
        #[comptime]
        match &self.addend {
            ComptimeOption::Some(addend) => addend.assert_lies_over(axes, width),
            ComptimeOption::None => {}
        }
    }

    /// Where the addend keeps each of the `W`-wide lines `layout` lays out.
    fn addend_layout<W: Size>(&self, layout: &BufferLayout) -> ComptimeOption<BufferLayout> {
        #[comptime]
        match &self.addend {
            ComptimeOption::Some(addend) => {
                ComptimeOption::new_Some(addend.layout_of_lines::<W>(layout))
            }
            ComptimeOption::None => ComptimeOption::new_None(),
        }
    }
}

#[cube]
impl Addend {
    /// As [`BufferList::assert_addend_lies_over`].
    fn assert_lies_over(&self, #[comptime] axes: usize, #[comptime] width: usize) {
        let own_axes = self.strides.len();
        let own_width = self.values.line_width();
        comptime!(assert!(
            own_axes == axes && own_width == width,
            "BufferList::adding: an addend of {own_axes} axes in lines of {own_width} values under \
             buffers of {axes} axes in lines of {width}"
        ));
    }

    /// `layout`, of lines of `W` cells, over this addend's strides.
    fn layout_of_lines<W: Size>(&self, layout: &BufferLayout) -> BufferLayout {
        let width = W::value();
        let innermost = comptime!(layout.projection.physical_rank() - 1);
        let mut strides = Coords::<u32>::new();
        #[unroll]
        for axis in 0..innermost {
            let values = self.strides.at(axis);
            strides.push(values.divided_by(comptime!(width as u32).runtime()));
        }
        strides.push(1u32);
        BufferLayout {
            physical_shape: layout.physical_shape.clone(),
            physical_strides: strides,
            projection: comptime!(layout.projection.clone()),
            rows: comptime!(layout.rows),
            order: comptime!(layout.order),
            paging: ComptimeOption::new_None(),
        }
    }

    /// Line `index`, `W` values wide.
    fn line<T: Numeric, W: Size>(&self, index: usize) -> Vector<T, W> {
        let values = self.values.at::<T>();
        values.as_vectorized().with_vector_size::<W>()[index]
    }
}

/// `line` plus line `index` of what `list` adds.
#[cube]
fn plus_addend<T: Numeric, W: Size>(
    list: &BufferList,
    line: Vector<T, W>,
    index: usize,
) -> Vector<T, W> {
    #[comptime]
    match &list.addend {
        ComptimeOption::Some(addend) => line + addend.line::<T, W>(index),
        ComptimeOption::None => line,
    }
}

/// Line `index` of `buffer` replaced by `value`.
#[cube]
fn store_line<E: Numeric, W: Size>(buffer: &mut Box<[E]>, index: usize, value: Vector<E, W>) {
    let lines = buffer.as_vectorized_mut().with_vector_size_mut::<W>();
    lines[index] = value;
}

/// A [`BufferLayout`] that also names the buffer a coordinate lies in and what is added there. Its
/// `lines_per_buffer` is the list's, copied as the view is made because the view borrows the list
/// for writing.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
struct BufferListLayout {
    layout: BufferLayout,
    lines_per_buffer: LinesPerBuffer,
    addend: ComptimeOption<BufferLayout>,
}

#[cube]
impl BufferListLayout {
    /// The addend's line at `pos`.
    fn addend_line(&self, pos: &CoordsDyn) -> usize {
        #[comptime]
        match &self.addend {
            ComptimeOption::Some(layout) => layout.to_source_pos(pos.clone()),
            ComptimeOption::None => 0usize,
        }
    }
}

#[cube]
impl Layout for BufferListLayout {
    type Coordinates = CoordsDyn;
    type SourceCoordinates = BufferCoords;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        let buffer = self.layout.buffer_of(&pos, self.lines_per_buffer.count);
        let addend_line = self.addend_line(&pos);
        (buffer, self.layout.to_source_pos(pos), addend_line)
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        let in_bounds = self.layout.is_in_bounds(pos.clone());
        (self.to_source_pos(pos), in_bounds)
    }

    fn shape(&self) -> Self::Coordinates {
        self.layout.shape()
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        self.layout.is_in_bounds(pos)
    }
}

/// Line `index` of the buffer that `buffer` names at run time replaced by `value`; a `buffer` past
/// the list stores nothing.
fn store_switched<T: Numeric, W: Size>(
    scope: &Scope,
    buffers: &mut [RawExpand<Slice>],
    buffer: NativeExpand<u32>,
    index: <Coords1d as CubeType>::ExpandType,
    value: <Vector<T, W> as CubeType>::ExpandType,
) {
    let mut switch = switch_expand(scope, buffer, |_| {});
    for (at, list) in buffers.iter_mut().enumerate() {
        switch = switch.case(scope, at as u32, |scope| {
            store_line::expand::<T, W>(scope, list.__expand_at_mut_method::<T>(scope), index, value)
        });
    }
    switch.finish(scope);
}

impl Vectorized for BufferList {}
impl VectorizedExpand for BufferListExpand {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        unreachable!("BufferList: write-only, the line width is the one a store names")
    }
}

impl<T: Numeric, W: Size> ViewOperations<Vector<T, W>, BufferCoords> for BufferList {}
impl<T: Numeric, W: Size> ViewOperationsExpand<Vector<T, W>, BufferCoords> for BufferListExpand {
    fn __expand_read_method(
        &self,
        _scope: &Scope,
        _pos: <BufferCoords as CubeType>::ExpandType,
    ) -> <Vector<T, W> as CubeType>::ExpandType {
        unreachable!("BufferList: write-only, so it is never read")
    }

    fn __expand_read_checked_method(
        &self,
        _scope: &Scope,
        _pos: <BufferCoords as CubeType>::ExpandType,
    ) -> <Vector<T, W> as CubeType>::ExpandType {
        unreachable!("BufferList: write-only, so it is never read")
    }

    fn __expand_read_masked_method(
        &self,
        _scope: &Scope,
        _pos: <BufferCoords as CubeType>::ExpandType,
        _mask_value: <Vector<T, W> as CubeType>::ExpandType,
    ) -> <Vector<T, W> as CubeType>::ExpandType {
        unreachable!("BufferList: write-only, so it is never read")
    }

    fn __expand_read_unchecked_method(
        &self,
        _scope: &Scope,
        _pos: <BufferCoords as CubeType>::ExpandType,
    ) -> <Vector<T, W> as CubeType>::ExpandType {
        unreachable!("BufferList: write-only, so it is never read")
    }

    fn __expand_as_linear_slice_method(
        &self,
        _scope: &Scope,
        _pos: <BufferCoords as CubeType>::ExpandType,
        _end: <BufferCoords as CubeType>::ExpandType,
    ) -> &SliceExpand<Vector<T, W>> {
        unreachable!("BufferList: write-only, so it is never read")
    }

    fn __expand_shape_method(&self, _scope: &Scope) -> <BufferCoords as CubeType>::ExpandType {
        unreachable!("BufferList: write-only, so it is never read")
    }

    fn __expand_is_in_bounds_method(
        &self,
        _scope: &Scope,
        _pos: <BufferCoords as CubeType>::ExpandType,
    ) -> NativeExpand<bool> {
        unreachable!("BufferList: write-only, so it is never read")
    }

    fn __expand_tensor_map_load_method(
        &self,
        _scope: &Scope,
        _barrier: &NativeExpand<cubecl::prelude::barrier::Barrier>,
        _shared_memory: &mut SliceExpand<Vector<T, W>>,
        _pos: <BufferCoords as CubeType>::ExpandType,
    ) {
        unreachable!("BufferList: write-only, and no tensor map")
    }
}

impl<T: Numeric, W: Size> ViewOperationsMut<Vector<T, W>, BufferCoords> for BufferList {}
impl<T: Numeric, W: Size> ViewOperationsMutExpand<Vector<T, W>, BufferCoords> for BufferListExpand {
    fn __expand_write_method(
        &self,
        scope: &Scope,
        pos: <BufferCoords as CubeType>::ExpandType,
        value: <Vector<T, W> as CubeType>::ExpandType,
    ) {
        let (buffer, index, addend_line) = pos;
        let value = plus_addend::expand::<T, W>(scope, self, value, addend_line);
        let mut buffers: Vec<RawExpand<Slice>> = self.buffers.iter_cloned().collect();
        store_switched::<T, W>(scope, &mut buffers, buffer, index, value)
    }

    fn __expand_write_checked_method(
        &self,
        scope: &Scope,
        pos: <BufferCoords as CubeType>::ExpandType,
        value: <Vector<T, W> as CubeType>::ExpandType,
    ) {
        // The layout's checked position and the switch default do the masking.
        self.__expand_write_method(scope, pos, value);
    }

    fn __expand_as_linear_slice_mut_method(
        &self,
        _scope: &Scope,
        _pos: <BufferCoords as CubeType>::ExpandType,
        _end: <BufferCoords as CubeType>::ExpandType,
    ) -> &mut SliceExpand<Vector<T, W>> {
        unreachable!("BufferList: write-only, stored line by line")
    }

    fn __expand_tensor_map_store_method(
        &self,
        _scope: &Scope,
        _shared_memory: &SliceExpand<Vector<T, W>>,
        _pos: <BufferCoords as CubeType>::ExpandType,
    ) -> PendingExpand<()> {
        unreachable!("BufferList: write-only, and no tensor map")
    }
}

#[cfg(test)]
mod tests {
    use cubecl::prelude::Const;

    use super::*;
    use crate::kind::GlobalOperand;
    use crate::test_scope::test_scope;

    const ROW: Dimension = Dimension(0);
    const COL: Dimension = Dimension(1);
    const ROWS: usize = 2;
    const COLS: usize = 8;

    fn plain() -> TileSpec {
        TileSpec::direct(&[ROW, COL])
    }

    #[cube]
    fn geometry() -> RuntimeGeometry {
        let mut geometry = RuntimeGeometry::new();
        geometry.push(ROWS as u32, COLS as u32);
        geometry.push(COLS as u32, 1u32);
        geometry
    }

    #[cube]
    fn push_shared<E: Numeric, W: Size>(list: &mut BufferList) {
        let mut smem = Shared::<[Vector<E, W>]>::new_slice(comptime!(ROWS * COLS));
        list.push::<E, W>(smem.inner_mut());
    }

    #[cube]
    fn list_tile<E: Numeric>(list: BufferList, #[comptime] spec: TileSpec) -> Tile {
        let space = comptime!(Space::new(&[(ROW, ROWS), (COL, COLS)]));
        GlobalOperand::buffer_list::<E>(list, geometry(), space, spec)
            .tile::<E>(comptime!(Vec::new()))
    }

    /// A list of one buffer of scalars that adds a tensor in lines of `W` values, over `axes` axes.
    #[cube]
    fn list_that_adds<E: Numeric, W: Size>(#[comptime] axes: usize) -> BufferList {
        let mut list = BufferList::new(LinesPerBuffer::of_count(CUBE_DIM_X));
        push_shared::<E, Const<1>>(&mut list);
        let addend = Shared::<[Vector<E, W>]>::new_slice(comptime!(ROWS * COLS));
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for _axis in 0..axes {
            geometry.push(COLS as u32, 1u32);
        }
        list.adding::<E, W>(addend.inner_ref(), geometry)
    }

    #[cube]
    fn adding_tile<E: Numeric, W: Size>(#[comptime] axes: usize) -> Tile {
        let list = list_that_adds::<E, W>(axes);
        list_tile::<E>(list, comptime!(plain().across_buffers(COL)))
    }

    #[cube]
    fn adding_twice<E: Numeric>() -> BufferList {
        let addend = Shared::<[Vector<E, Const<1>>]>::new_slice(comptime!(ROWS * COLS));
        list_that_adds::<E, Const<1>>(2usize).adding::<E, Const<1>>(addend.inner_ref(), geometry())
    }

    #[test]
    fn a_list_that_adds_is_served() {
        adding_tile::expand::<f32, Const<1>>(&test_scope(), 2);
    }

    #[test]
    #[should_panic(expected = "already adds a tensor")]
    fn a_list_that_adds_twice_is_refused() {
        adding_twice::expand::<f32>(&test_scope());
    }

    #[test]
    #[should_panic(expected = "an addend of 2 axes in lines of 4 values")]
    fn an_addend_at_another_width_is_refused() {
        adding_tile::expand::<f32, Const<4>>(&test_scope(), 2);
    }

    #[test]
    #[should_panic(expected = "an addend of 3 axes in lines of 1 values")]
    fn an_addend_over_other_axes_is_refused() {
        adding_tile::expand::<f32, Const<1>>(&test_scope(), 3);
    }

    /// Two buffers of lines of `W` and `V` values.
    #[cube]
    fn two_buffers<E: Numeric, W: Size, V: Size>(#[comptime] spec: TileSpec) -> Tile {
        let mut list = BufferList::new(LinesPerBuffer::of_count(CUBE_DIM_X));
        push_shared::<E, W>(&mut list);
        push_shared::<E, V>(&mut list);
        list_tile::<E>(list, spec)
    }

    #[cube]
    fn no_buffer<E: Numeric>(#[comptime] spec: TileSpec) -> Tile {
        list_tile::<E>(BufferList::new(LinesPerBuffer::of_count(CUBE_DIM_X)), spec)
    }

    #[cube]
    fn one_buffer<E: Numeric>(#[comptime] spec: TileSpec) -> Tile {
        let mut smem = Shared::<[E]>::new_slice(comptime!(ROWS * COLS));
        let space = comptime!(Space::new(&[(ROW, ROWS), (COL, COLS)]));
        GlobalOperand::over_buffer::<E>(smem.inner_mut(), geometry(), space, spec)
            .tile::<E>(comptime!(Vec::new()))
    }

    #[test]
    fn a_list_serves_a_spec_across_buffers() {
        two_buffers::expand::<f32, Const<4>, Const<4>>(&test_scope(), plain().across_buffers(COL));
    }

    #[test]
    #[should_panic(expected = "served by GlobalOperand::buffer_list")]
    fn a_list_under_a_spec_of_one_buffer_is_refused() {
        two_buffers::expand::<f32, Const<1>, Const<1>>(&test_scope(), plain());
    }

    #[test]
    #[should_panic(expected = "served by GlobalOperand::buffer_list")]
    fn one_buffer_under_a_spec_across_buffers_is_refused() {
        one_buffer::expand::<f32>(&test_scope(), plain().across_buffers(COL));
    }

    #[test]
    #[should_panic(expected = "bound at one line width")]
    fn buffers_of_two_widths_are_refused() {
        two_buffers::expand::<f32, Const<4>, Const<2>>(&test_scope(), plain().across_buffers(COL));
    }

    #[test]
    #[should_panic(expected = "should hold a buffer")]
    fn an_empty_list_is_refused() {
        no_buffer::expand::<f32>(&test_scope(), plain().across_buffers(COL));
    }

    #[test]
    #[should_panic(expected = "may not state storage tiles")]
    fn a_list_under_stored_tiles_is_refused() {
        let spec = plain().across_buffers(COL).stored(&[(COL, 4)]);
        two_buffers::expand::<f32, Const<1>, Const<1>>(&test_scope(), spec);
    }

    #[test]
    #[should_panic(expected = "may not state storage tiles")]
    fn a_list_under_a_tiled_projection_is_refused() {
        let tiled = Projection::tiled(&[ROW, COL], &[(ROW, 0), (COL, 0), (ROW, 1)]);
        let spec = TileSpec::new(tiled).across_buffers(COL);
        two_buffers::expand::<f32, Const<1>, Const<1>>(&test_scope(), spec);
    }

    #[test]
    #[should_panic(expected = "may not state a packing")]
    fn a_packed_list_is_refused() {
        let spec = plain().across_buffers(COL).packed(Field::Index { bits: 2 });
        two_buffers::expand::<f32, Const<1>, Const<1>>(&test_scope(), spec);
    }
}
