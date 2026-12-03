//! The tensor-core encoding of a plane tile ([`CmmaData`]) and its fragment↔memory transports.

use cubecl::{
    cmma::{self, Matrix, MatrixIdent, MatrixLayout, MmaDefinition},
    ir::{ElemType, FloatKind, FragmentPositions, Scope},
    prelude::*,
    unexpanded,
};

use super::mma::widths::NA;
use crate::ops::matmul::leaf::cmma as cmma_leaf;
use crate::ops::matmul::leaf::laid_fragment_read;
use crate::*;

/// A tensor-core fragment plus the comptime config its load/store paths dispatch on.
/// `Clone` duplicates the handle, not the fragment.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct CmmaData {
    /// The fragment, kept at [`Held`] and named at the element it holds where it is used.
    fragment: Matrix<Held>,
    #[cube(comptime)]
    ident: MatrixIdent,
    #[cube(comptime)]
    layout: MatrixLayout,
    /// The whole MMA tile's `(m, n)`, whatever the role.
    #[cube(comptime)]
    shape: (usize, usize),
    /// This plane's one-tile window of shared memory the fragment bounces through, at the
    /// fragment's element.
    scratch: ComptimeOption<Raw<SharedSlice>>,
}

#[cube]
impl CmmaData {
    /// Allocate an uninitialized fragment. `shape` is the whole MMA tile's, whatever the role.
    pub fn alloc<T: Numeric>(
        #[comptime] ident: MatrixIdent,
        #[comptime] shape: MmaShape,
        #[comptime] layout: MatrixLayout,
    ) -> CmmaData {
        let MmaShape { m, n, k } = shape;
        let matrix = unsafe { Matrix::<T>::uninitialized(ident, m, n, k, layout) };
        CmmaData {
            fragment: unsafe { matrix.downcast_unchecked::<Held>() },
            ident,
            layout,
            shape: comptime!((m, n)),
            scratch: ComptimeOption::new_None(),
        }
    }

    /// A fragment holding `fragment`, a loaded `ident` matrix of the whole MMA tile's `shape`
    /// opened at `layout`.
    pub fn holding<T: Numeric>(
        fragment: Matrix<T>,
        #[comptime] ident: MatrixIdent,
        #[comptime] layout: MatrixLayout,
        #[comptime] shape: (usize, usize),
    ) -> CmmaData {
        CmmaData {
            fragment: unsafe { fragment.downcast_unchecked::<Held>() },
            ident,
            layout,
            shape,
            scratch: ComptimeOption::new_None(),
        }
    }

    /// This fragment carrying `scratch`, one tile of shared memory for its plane.
    pub fn with_scratch<T: Numeric>(self, scratch: Shared<[T]>) -> CmmaData {
        CmmaData {
            fragment: self.fragment,
            ident: comptime!(self.ident),
            layout: comptime!(self.layout),
            shape: comptime!(self.shape),
            scratch: ComptimeOption::new_Some(Raw::<SharedSlice>::of::<T>(scratch)),
        }
    }

    /// The fragment, named at its element `E`.
    pub fn fragment<E: Numeric>(&self) -> Matrix<E> {
        self.fragment.downcast::<E>()
    }

    /// The layout the fragment was opened with.
    pub fn layout(&self) -> comptime_type!(MatrixLayout) {
        comptime!(self.layout)
    }

    /// The whole MMA tile's `(m, n)`, whatever the role.
    pub fn shape(&self) -> comptime_type!((usize, usize)) {
        comptime!(self.shape)
    }

    /// Tensor-core contraction `self += lhs · rhs`, each factor times its scales.
    pub fn mma<A: Numeric, EL: Numeric, ER: Numeric>(
        &self,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] out: &Space,
    ) {
        cmma_leaf::mma::<A, EL, ER>(self, lhs, rhs, out)
    }

    /// Zero the fragment.
    pub fn zero<T: Numeric>(&mut self) {
        cmma::fill(&mut self.fragment.downcast::<T>(), T::from_int(0));
    }

    /// Fill this fragment from `mem`'s window over `space`, stepping rows by the physical row
    /// stride: along `row` in the layout it was opened with where the window lies in its Space's
    /// order, and as its stage lays it where the stage lies along a run of the contraction
    /// ([`laid_fragment_read`]), whatever layout the fragment was opened with.
    pub fn load_window<T: Numeric>(
        &mut self,
        mem: &Memory,
        #[comptime] space: &Space,
        #[comptime] row: usize,
    ) {
        let element = mem.stage_element();
        comptime!(assert!(
            element.holds_values(),
            "CmmaData::load_window: a cmma fragment loads at one element type, so it cannot \
             unpack a packed source as it reads; contract it, which lands it, or decode it into a \
             stage (`stage.dequantize_from(&w.mul(&scales))`)"
        ));
        let laid = comptime!(laid_fragment_read(self.ident, space, mem.layout().order));
        let row = comptime!(laid.map_or(row, |(_, row)| row));
        let stride = mem.row_stride_at(row);
        match comptime!((self.ident, laid)) {
            (MatrixIdent::Accumulator, _) => cmma::load_with_layout(
                &mut self.fragment.downcast::<T>(),
                mem.window_slice::<T>(),
                stride,
                comptime!(self.layout),
            ),
            (_, Some((layout, _))) => cmma::load_with_layout(
                &mut self.fragment.downcast::<T>(),
                mem.window_slice::<T>(),
                stride,
                layout,
            ),
            (_, None) => cmma::load(
                &mut self.fragment.downcast::<T>(),
                mem.window_slice::<T>(),
                stride,
            ),
        }
    }

    /// Drain this fragment into `mem`'s *window* (origin offset, physical row stride).
    pub fn store_window<T: Numeric>(&self, mem: &mut Memory, #[comptime] row: usize) {
        let stride = mem.row_stride_at(row);
        cmma::store(
            mem.window_slice_mut::<T>(),
            &self.fragment.downcast::<T>(),
            stride,
            comptime!(self.layout),
        )
    }

    /// This fragment, whose first cell lies at `origin` of the sum's window, with each cell under
    /// its `scales`, bounced through the fragment's slot of the plane's scratch as
    /// [`mul_along`](Self::mul_along) bounces it: a fragment whose positions the target hides is
    /// not read cell by cell ([`scale_cmma`] picks).
    pub fn scale<T: Numeric>(&self, scales: &mut CellScales, #[comptime] origin: (usize, usize)) {
        self.bounced::<T>(|| self.scale_spilled::<T>(scales, origin));
    }

    /// [`scale`](Self::scale) in the registers this fragment's units hold its cells in
    /// ([`Matrix::to_registers`]), written back where they were read
    /// ([`Matrix::load_registers`]): no scratch and no barrier.
    ///
    /// # Assumptions
    ///
    /// - The target states its fragments' element positions
    ///   ([`FragmentPositions::AsElementPositions`]).
    ///
    /// # Guarantees
    ///
    /// - The same cells under the same scales as the bounced scale.
    pub fn scale_in_registers<T: Numeric>(
        &self,
        scales: &mut CellScales,
        #[comptime] origin: (usize, usize),
    ) {
        scale_held_cells::<T>(self, scales, origin);
    }

    /// `self[i, :] *= factors[first + i]` for every slice `i` along the fragment's columns,
    /// bounced through its slot of the plane's scratch: spilled, scaled by the plane's units in
    /// turns, and reloaded, each step met on `sync_plane`. The slot is the plane's own, so no
    /// other plane waits; every unit of the plane calls it.
    pub fn mul_along<T: Numeric>(&self, factors: &Array<T>, #[comptime] first: usize) {
        self.bounced::<T>(|| self.mul_spilled(factors, first));
    }

    /// `slot[i, :] *= factors[first + i]` over this fragment's spilled cells, the plane's units
    /// taking them in turns. The caller owns the barriers.
    pub fn mul_spilled<T: Numeric>(&self, factors: &Array<T>, #[comptime] first: usize) {
        let mut scratch = self.scratch_slot::<T>();
        let (m, n) = self.shape;
        let (start, stride) = plane_turns();
        for cell in range_stepped(start, m * n, stride) {
            scratch[cell] *= factors[first + cell / n];
        }
    }

    /// Load this fragment back from its slot of the plane's scratch. The caller owns the barriers.
    pub fn reload_from_scratch<T: Numeric>(&self) {
        let scratch = self.scratch_slot::<T>();
        let mut fragment = self.clone();
        fragment.load_scratch(&scratch);
    }

    /// Store this fragment into its slot of the plane's scratch. The caller owns the barriers.
    pub fn spill_to_scratch<T: Numeric>(&self) {
        self.store_scratch(&self.scratch_slot::<T>());
    }

    /// Write this fragment's spilled cells into `mem` through the store's own write
    /// ([`cell_sink`]), the plane's units taking its lines in turns ([`plane_turns`]).
    ///
    /// # Panics
    ///
    /// - Where the store's lines do not divide the fragment's columns.
    pub fn add_from_scratch<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        let scratch = self.scratch_slot::<T>();
        let (m, n) = comptime!(self.shape);
        let width = comptime!(mem.store().vector_size());
        comptime!(assert!(
            n.is_multiple_of(width),
            "CmmaData::add_from_scratch: the store's lines ({width}) should divide the \
             fragment's columns ({n})"
        ));
        let size!(W) = width;
        let lines_per_row = n / width;
        let lines = m * lines_per_row;
        let mut sink = cell_sink::<Out, W>(mem, space);
        let (first, stride) = plane_turns();
        for line in range_stepped(first, lines, stride) {
            let mut value = Vector::<Out, W>::empty();
            #[unroll]
            for e in 0..width {
                value.insert(e, Out::cast_from(scratch[line * width + e]));
            }
            let at = scratch_line(line, lines_per_row);
            sink.write((at.row, at.in_row), value);
        }
    }

    /// How this fragment's units write its cells out of their registers into a destination bound
    /// `width` values a line ([`store_cells`](Self::store_cells)): `None` where the target hides
    /// which unit holds which cell, or where its units, alone or regrouped, hold no line that wide
    /// along the destination's rows ([`CellLines::of`]).
    pub fn cell_lines_of_width<T: Numeric>(
        &self,
        #[comptime] width: usize,
    ) -> comptime_type!(Option<CellLines>) {
        let target = comptime::target_properties().comptime();
        let (m, n) = comptime!(self.shape);
        // The depth names no cell of an accumulator.
        let def = MmaDefinition::<T, T, T>::new(m, n, m);
        let elems = def.elems_per_lane(MatrixIdent::Accumulator);
        let positions = def.element_positions(MatrixIdent::Accumulator);
        let layout = comptime!(self.layout);
        let lanes = comptime!(target.mma.const_plane_lane_count as usize);
        let stated =
            comptime!(target.mma.fragment_positions == FragmentPositions::AsElementPositions);
        comptime!(
            positions
                .filter(|_| stated)
                .and_then(|positions| CellLines::of(&positions, lanes, elems, layout, width))
        )
    }

    /// Write this fragment's cells into `mem` out of the registers its units hold them in
    /// ([`Matrix::to_registers`]), a line of the store at a time, cast to the store's element
    /// ([`store_cells`](crate::store_cells)): a fragment whose positions the target states drains
    /// so where its store intrinsic cannot, with no scratch.
    ///
    /// # Assumptions
    ///
    /// - Its units write lines of the store's width ([`cell_lines_of_width`](Self::cell_lines_of_width)).
    pub fn store_cells<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        let (m, n) = comptime!(self.shape);
        // The depth names no cell of an accumulator.
        let def = MmaDefinition::<T, T, T>::new(m, n, m);
        register_acc_size::<T>(&def);
        let registers = self.fragment.downcast::<T>().to_registers::<NA>();
        store_cells::<T, Out, T, T, T>(mem, &registers, &def, comptime!(self.layout), space);
    }

    /// Drain this fragment through its slot of the plane's scratch. The slot is the plane's own,
    /// so the plane alone meets around it, as [`scale`](Self::scale) does; ordering `mem` against
    /// other planes is its caller's, as for every other drain.
    pub fn bounce_cast_window<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        sync_plane();
        self.spill_to_scratch::<T>();
        sync_plane();
        self.add_from_scratch::<T, Out>(mem, space);
        sync_plane();
    }

    /// Drain this fragment into `mem`'s window, casting `T` down to the sink's element type.
    pub fn store_cast_window<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] row: usize,
    ) {
        let stride = mem.row_stride_at(row);
        let casted: Matrix<Out> = cmma::cast(&self.fragment.downcast::<T>());
        cmma::store(
            mem.window_slice_mut::<Out>(),
            &casted,
            stride,
            comptime!(self.layout),
        )
    }

    /// Drain this fragment into `mem`, whose window lies over `space`, the way
    /// [`FragmentDrain::of`] picks for the destination.
    pub fn drain_window<T: Numeric>(&self, mem: &mut Memory, #[comptime] space: &Space) {
        let addressed = mem.store().addressed();
        let lines = self.cell_lines_of_width::<T>(comptime!(mem.store().vector_size()));
        let from_registers = comptime!(lines.is_some());
        match comptime!(FragmentDrain::of(
            &mem.access(),
            addressed,
            true,
            from_registers
        )) {
            FragmentDrain::Intrinsic => {
                self.store_window::<T>(mem, comptime!(MatrixDimensions::edges(space).row_split))
            }
            FragmentDrain::Cells => self.store_cells::<T, T>(mem, space),
            FragmentDrain::Bounce => self.bounce_cast_window::<T, T>(mem, space),
        }
    }

    /// [`drain_window`](Self::drain_window), each cell cast to `Out`: in place where the device
    /// holds the cast fragment ([`casts_in_place`]).
    pub fn drain_cast_window<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        let addressed = mem.store().addressed();
        let (m, n) = comptime!(self.shape);
        let in_place = casts_in_place::<T, Out>(m, n);
        let lines = self.cell_lines_of_width::<T>(comptime!(mem.store().vector_size()));
        let from_registers = comptime!(lines.is_some());
        match comptime!(FragmentDrain::of(
            &mem.access(),
            addressed,
            in_place,
            from_registers
        )) {
            FragmentDrain::Intrinsic => self.store_cast_window::<T, Out>(
                mem,
                comptime!(MatrixDimensions::edges(space).row_split),
            ),
            FragmentDrain::Cells => self.store_cells::<T, Out>(mem, space),
            FragmentDrain::Bounce => self.bounce_cast_window::<T, Out>(mem, space),
        }
    }
}

#[cube]
impl CmmaData {
    /// Store this tile row-major into `scratch`, one tile's cells from its start.
    fn store_scratch<T: Numeric>(&self, scratch: &Shared<[T]>) {
        let n = comptime!(self.shape.1 as u32);
        let mut window = scratch.clone();
        cmma::store(
            &mut window,
            &self.fragment.downcast::<T>(),
            n,
            MatrixLayout::RowMajor,
        )
    }

    /// Load this tile back from `scratch`.
    fn load_scratch<T: Numeric>(&mut self, scratch: &Shared<[T]>) {
        let n = comptime!(self.shape.1 as u32);
        cmma::load_with_layout(
            &mut self.fragment.downcast::<T>(),
            scratch,
            n,
            MatrixLayout::RowMajor,
        )
    }

    /// Each of this fragment's spilled cells under its `scales`, the fragment's first cell at
    /// `origin` of the sum's window, the plane's units taking them in turns. The caller owns the
    /// barriers.
    fn scale_spilled<T: Numeric>(
        &self,
        scales: &mut CellScales,
        #[comptime] origin: (usize, usize),
    ) {
        let mut scratch = self.scratch_slot::<T>();
        let (m, n) = self.shape;
        let (first, stride) = plane_turns();
        for nth in range_stepped(first, m * n, stride) {
            let mut cells = Sequence::<HeldCell>::new();
            cells.push(HeldCell {
                row: (nth / n) as u32 + comptime!(origin.0 as u32),
                col: (nth % n) as u32 + comptime!(origin.1 as u32),
                first_unit: comptime!(None),
            });
            let cell = Vector::<T, Const<1>>::cast_from(scratch[nth]);
            scratch[nth] = scales.applied::<T, Const<1>>(cell, &cells).extract(0usize);
        }
    }

    /// This fragment's slot of the plane's scratch, or the reason there is none.
    fn scratch_slot<T: Numeric>(&self) -> Shared<[T]> {
        #[comptime]
        match &self.scratch {
            ComptimeOption::Some(scratch) => scratch.at::<T>().clone(),
            ComptimeOption::None => panic!(
                "CmmaData: a fragment bounces through a scratch, to scale its slices, to reach a \
                 store that sums, or a window the problem's edge cuts short; open the \
                 accumulator with `with_scratch`"
            ),
        }
    }
}

impl CmmaData {
    /// Runs `work` on this fragment's cells spilled into its slot of the plane's scratch, then
    /// reloads it, each step met on `sync_plane`: the slot is the plane's own, so no other plane
    /// waits, and every unit of the plane calls it.
    // `T` is read by the expansion, which spills and reloads the fragment at it.
    #[allow(clippy::extra_unused_type_parameters)]
    fn bounced<T: Numeric>(&self, _work: impl FnOnce()) {
        unexpanded!()
    }
}

impl CmmaDataExpand {
    /// The layout the fragment was opened with, readable as the kernel expands.
    pub fn layout(&self) -> MatrixLayout {
        self.layout
    }

    /// The whole MMA tile's `(m, n)`, readable as the kernel expands.
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }
}

impl CmmaDataExpand {
    fn __expand_bounced_method<T: Numeric>(&self, scope: &Scope, work: impl FnOnce(&Scope)) {
        self.__expand_spill_to_scratch_method::<T>(scope);
        sync_plane::expand(scope);
        work(scope);
        sync_plane::expand(scope);
        self.__expand_reload_from_scratch_method::<T>(scope);
        sync_plane::expand(scope);
    }
}

/// Whether a fragment of `T` cast to `Out` is a fragment the device holds at `(m, n)`: the same
/// element, or one an accumulator is offered in at that shape. `wmma` offers none in `bf16`, so a
/// fragment cast there is a kernel that fails to compile, and a `bf16` sink takes the cells through
/// the scratch instead, each cast on its write. A device whose properties are not known at
/// expansion is taken at its word.
// `T` and `Out` are read by the expansion, which is where a type has its element.
#[allow(clippy::extra_unused_type_parameters)]
#[cube]
pub fn casts_in_place<T: Numeric, Out: Numeric>(
    #[comptime] m: usize,
    #[comptime] n: usize,
) -> comptime_type!(bool) {
    intrinsic!(|scope| {
        let (from, to) = (T::elem_type(scope), Out::elem_type(scope));
        from == to
            || scope
                .state()
                .device_properties
                .as_ref()
                .is_none_or(|properties| {
                    cmma_cast_layout_is_compatible(&properties.identity.fingerprint, from, to)
                        && properties.features.matmul.cmma.iter().any(|offered| {
                            offered.cd_type == to
                                && offered.m as usize == m
                                && offered.n as usize == n
                        })
                })
    })
}

/// Volta uses different register layouts for f32 and f16 accumulator fragments, so cross-type
/// casts must bounce through shared memory.
fn cmma_cast_layout_is_compatible(fingerprint: &str, from: ElemType, to: ElemType) -> bool {
    let f32 = ElemType::Float(FloatKind::F32);
    let f16 = ElemType::Float(FloatKind::F16);
    !(fingerprint == "ptx_sm70" && ((from == f32 && to == f16) || (from == f16 && to == f32)))
}

/// Where one line of a fragment's spilled cells lies in the fragment.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchLine {
    /// The fragment's row that holds the line.
    pub row: u32,
    /// Which line of that row it is.
    pub in_row: u32,
}

/// Where line `line` of a fragment's spilled cells lies, `lines_per_row` lines a row.
#[cube(harness)]
fn scratch_line(line: usize, #[comptime] lines_per_row: usize) -> ScratchLine {
    ScratchLine {
        row: (line / lines_per_row) as u32,
        in_row: (line % lines_per_row) as u32,
    }
}

#[cfg(test)]
mod scratch_line_tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// The first line of a row starts it.
    #[test]
    fn a_rows_first_line_starts_it() {
        let at = scratch_line::harness::<TestRuntime>(8, 4);
        assert_eq!(at, ScratchLine { row: 2, in_row: 0 });
    }

    /// The last line of a row ends it, one before the next row's first.
    #[test]
    fn a_rows_last_line_ends_it() {
        let at = scratch_line::harness::<TestRuntime>(7, 4);
        assert_eq!(at, ScratchLine { row: 1, in_row: 3 });
    }

    /// Rows of one line each are the lines themselves.
    #[test]
    fn rows_of_one_line_are_the_lines() {
        let at = scratch_line::harness::<TestRuntime>(5, 1);
        assert_eq!(at, ScratchLine { row: 5, in_row: 0 });
    }
}

#[cfg(test)]
mod accumulator_cast_layout_tests {
    use super::*;

    #[test]
    fn volta_bounces_f32_f16_accumulator_casts() {
        let (f32, f16) = (
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::F16),
        );
        assert!(!cmma_cast_layout_is_compatible("ptx_sm70", f32, f16));
        assert!(!cmma_cast_layout_is_compatible("ptx_sm70", f16, f32));
    }

    #[test]
    fn later_architectures_keep_the_in_place_cast_path() {
        let (f32, f16) = (
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::F16),
        );
        assert!(cmma_cast_layout_is_compatible("ptx_sm75", f32, f16));
        assert!(cmma_cast_layout_is_compatible("ptx_sm80", f32, f16));
    }

    #[test]
    fn same_type_cast_does_not_depend_on_architecture() {
        let f16 = ElemType::Float(FloatKind::F16);
        assert!(cmma_cast_layout_is_compatible("ptx_sm70", f16, f16));
    }
}

/// How a cmma fragment reaches its destination.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FragmentDrain {
    /// The fragment's store intrinsic: a replacing destination, window wholly inside it.
    Intrinsic,
    /// Out of its units' registers, a line of the destination at a time, where the target states
    /// which unit holds which cell: a destination the intrinsic cannot store to.
    Cells,
    /// Through the plane's scratch: a destination that adds, or a window cut short by the edge.
    Bounce,
}

impl FragmentDrain {
    /// How a fragment drains into a destination written as `access` says, `addressed` when its
    /// values sit at an address the intrinsic can store to, `in_place` when the fragment cast to
    /// the destination's element is one the device holds ([`casts_in_place`]), and
    /// `from_registers` when its units write lines of the destination's width out of their
    /// registers ([`CmmaData::cell_lines_of_width`]).
    pub const fn of(
        access: &Access,
        addressed: bool,
        in_place: bool,
        from_registers: bool,
    ) -> Self {
        if matches!(access.write, Write::Replace)
            && matches!(access.overhang, Overhang::Never | Overhang::Fits)
            && addressed
            && in_place
        {
            FragmentDrain::Intrinsic
        } else {
            Self::past_intrinsic_from_registers(from_registers)
        }
    }
}

impl FragmentDrain {
    /// How a fragment the intrinsic cannot store drains: out of its registers `from_registers`,
    /// else through a bounce.
    const fn past_intrinsic_from_registers(from_registers: bool) -> Self {
        if from_registers {
            FragmentDrain::Cells
        } else {
            FragmentDrain::Bounce
        }
    }
}

#[cfg(test)]
mod fragment_drain_tests {
    use super::*;

    fn access(write: Write, overhang: Overhang) -> Access {
        Access {
            whole: false,
            overhang,
            write,
            copy: Level::copied_by_cube(0),
            storage: WindowStorage::Stored(Storage::Strided),
            delivery: Delivery::SyncPerUnit,
        }
    }

    #[test]
    fn a_replacing_window_inside_its_buffer_stores_through_the_intrinsic() {
        for overhang in [Overhang::Never, Overhang::Fits] {
            let drain = FragmentDrain::of(&access(Write::Replace, overhang), true, true, false);
            assert_eq!(drain, FragmentDrain::Intrinsic);
        }
    }

    #[test]
    fn an_overhanging_window_bounces() {
        let masked =
            FragmentDrain::of(&access(Write::Replace, Overhang::Masked), true, true, false);
        assert_eq!(masked, FragmentDrain::Bounce);
    }

    #[test]
    fn a_summing_window_bounces() {
        for overhang in [Overhang::Never, Overhang::Fits, Overhang::Masked] {
            for write in [Write::Accumulate, Write::Exclusive(Schedule::Sequential)] {
                assert_eq!(
                    FragmentDrain::of(&access(write, overhang), true, true, false),
                    FragmentDrain::Bounce,
                    "{write:?} {overhang:?}"
                );
            }
        }
    }

    /// A fragment cast to an element the device holds no fragment of cannot be stored whole, so
    /// even a replacing window wholly inside its buffer bounces, its cells cast on their write.
    #[test]
    fn a_fragment_with_no_cast_in_place_bounces() {
        for overhang in [Overhang::Never, Overhang::Fits] {
            let drain = FragmentDrain::of(&access(Write::Replace, overhang), true, false, false);
            assert_eq!(drain, FragmentDrain::Bounce);
        }
    }

    /// A write call has no address for the intrinsic to store to, so even a replacing window
    /// wholly inside it bounces.
    #[test]
    fn a_window_with_no_address_bounces() {
        for overhang in [Overhang::Never, Overhang::Fits] {
            let drain = FragmentDrain::of(&access(Write::Replace, overhang), false, true, false);
            assert_eq!(drain, FragmentDrain::Bounce);
        }
    }

    /// Where its units write lines of the destination out of their registers, every destination
    /// that would bounce takes them instead: one that sums, overhangs, has no address, or casts
    /// out of place.
    #[test]
    fn a_fragment_drains_from_registers_where_it_would_bounce() {
        let summing = (Write::Accumulate, Overhang::Never);
        let masked = (Write::Replace, Overhang::Masked);
        let inside = (Write::Replace, Overhang::Never);
        for ((write, overhang), addressed, in_place) in [
            (summing, true, true),
            (masked, true, true),
            (inside, false, true),
            (inside, true, false),
        ] {
            let drain = FragmentDrain::of(&access(write, overhang), addressed, in_place, true);
            assert_eq!(
                drain,
                FragmentDrain::Cells,
                "{write:?} {overhang:?} {addressed} {in_place}"
            );
        }
    }

    /// A replacing window inside its buffer keeps the store intrinsic even where the units could
    /// write its cells themselves.
    #[test]
    fn the_intrinsic_is_kept_where_it_stores() {
        let drain = FragmentDrain::of(&access(Write::Replace, Overhang::Fits), true, true, true);
        assert_eq!(drain, FragmentDrain::Intrinsic);
    }
}

#[cfg(test)]
mod held_fragment_tests {
    use half::f16;

    use super::*;

    use crate::test_scope::test_scope;

    /// A `16 × 16` accumulator fragment allocated at `H`, kept at [`Held`], and stored into a
    /// scratch of `N`.
    #[cube]
    fn fragment_stored_at<H: Numeric, N: Numeric>() {
        let data = CmmaData::alloc::<H>(
            MatrixIdent::Accumulator,
            comptime!(MmaShape::new(16, 16, 16)),
            MatrixLayout::Undefined,
        );
        let scratch = Shared::<[N]>::new_slice(256usize);
        data.store_scratch::<N>(&scratch);
    }

    /// A fragment kept at [`Held`] is named again at the element it was allocated at.
    #[test]
    fn a_held_fragment_is_named_at_its_element() {
        fragment_stored_at::expand::<f16, f16>(&test_scope());
    }

    /// A fragment kept at [`Held`] and named at an element it does not hold is refused at
    /// expansion.
    ///
    /// The tile keeps every fragment at one dummy type, so nothing in Rust ties a fragment to the
    /// element it was allocated at: only this check stops an `f16` fragment being stored as an
    /// `f32` one.
    #[test]
    #[should_panic(expected = "Matrix::downcast: the fragment holds")]
    fn a_held_fragment_refuses_another_element() {
        fragment_stored_at::expand::<f16, f32>(&test_scope());
    }
}

/// `fragment`, whose first cell lies at `origin` of the sum's window, with each cell under its
/// `scales`: in its units' registers where the target states which unit holds which cell
/// ([`CmmaData::scale_in_registers`]), bounced through scratch where it hides them
/// ([`CmmaData::scale`]).
#[cube]
pub fn scale_cmma<T: Numeric>(
    fragment: &CmmaData,
    scales: &mut CellScales,
    #[comptime] origin: (usize, usize),
) {
    let target = comptime::target_properties().comptime();
    if comptime!(target.mma.fragment_positions == FragmentPositions::AsElementPositions) {
        fragment.scale_in_registers::<T>(scales, origin);
    } else {
        fragment.scale::<T>(scales, origin);
    }
}

/// Each cell `fragment`'s unit holds, the fragment's first cell at `origin` of the sum's window,
/// under its `scales`, multiplied in the unit's registers at the row and column the target's
/// element positions give it, and written back into the fragment.
///
/// # Assumptions
///
/// - The target states its fragments' element positions, as [`Matrix::to_registers`] and
///   [`Matrix::load_registers`] do.
#[cube]
fn scale_held_cells<T: Numeric>(
    fragment: &CmmaData,
    scales: &mut CellScales,
    #[comptime] origin: (usize, usize),
) {
    let (m, n) = comptime!(fragment.shape);
    // The depth names no cell of an accumulator.
    let def = MmaDefinition::<T, T, T>::new(m, n, m);
    register_acc_size::<T>(&def);
    let layout = comptime!(fragment.layout);
    let vector_size = def.vector_size(MatrixIdent::Accumulator);
    let positions = def.element_positions(MatrixIdent::Accumulator);
    let positions = comptime!(positions.expect(
        "CmmaData::scale_in_registers: a target stating its fragments' positions should state \
         its lanes' positions"
    ));
    let mut matrix = fragment.fragment.downcast::<T>();
    let mut registers = matrix.to_registers::<NA>();
    #[unroll]
    for i in 0..registers.len() {
        let mut cells = Sequence::<HeldCell>::new();
        #[unroll]
        for e in 0..vector_size {
            let nth = comptime!(i * vector_size + e);
            let (row, col) =
                def.position_of_nth(UNIT_POS_PLANE, nth as u32, MatrixIdent::Accumulator);
            let (row, col) = laid_out(row, col, layout);
            cells.push(HeldCell {
                row: row + comptime!(origin.0 as u32),
                col: col + comptime!(origin.1 as u32),
                first_unit: comptime!({
                    let (row, col) = match (positions.of_nth(0, nth), layout) {
                        ((row, col), MatrixLayout::RowMajor) => (row, col),
                        ((row, col), _) => (col, row),
                    };
                    Some((row + origin.0, col + origin.1))
                }),
            });
        }
        registers[i] = scales.applied::<T, NA>(registers[i], &cells);
    }
    matrix.load_registers::<NA>(&registers);
}
