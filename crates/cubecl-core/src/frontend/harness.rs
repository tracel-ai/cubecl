//! The values a cube function's `harness` and `table` cross between the host and the device, see
//! `cubecl-macros/src/generate/harness.rs`.

use alloc::{boxed::Box, vec, vec::Vec};
use cubecl_common::bytes::Bytes;
use cubecl_ir::ContextExt;
use cubecl_runtime::{kernel::KernelDefinition, server::Handle};
use variadics_please::all_tuples;

use crate::prelude::*;
use crate::{self as cubecl};

/// A value a harness kernel returns to the host, or a table kernel once per row, row `i` being
/// the value for input `i`.
///
/// Implemented for every scalar, for arrays and vectors of them, for `bool` and vectors of it,
/// for `usize`, for tuples of them, and for structs with `#[derive(CubeHarness)]`. A truth comes
/// back as a `u32`, an address as two `u32` words, low first, the high one zero on a device with
/// a 32-bit address width.
///
/// An array's length and a vector's width are comptime, so they're only known once the kernel is
/// expanded. A harness returning one expands its kernel once before allocating, and
/// [`__expand_store`](Self::__expand_store) records each length on the way, which
/// [`alloc`](Self::alloc) and [`read`](Self::read) take back in the same order. Values without an
/// array or a vector ignore them.
///
/// # Assumptions
///
/// [`alloc`](Self::alloc) and [`read`](Self::read) are handed the lengths
/// [`__expand_store`](Self::__expand_store) recorded, in store order, and `read` the bytes of the
/// buffers `alloc` pushed, in that order. A value holding an array or a vector has one row.
///
/// # Guarantees
///
/// Row `i` that [`read`](Self::read) returns is the value
/// [`__expand_store`](Self::__expand_store) stored at row `i`.
pub trait HarnessOutput: CubeType + Sized {
    /// The buffers a kernel stores the value into.
    type Out: LaunchArg;

    /// The value the host gets back: `Self`, except for an array or a vector, which comes back as
    /// a `Vec`.
    type Host;

    /// Allocate the buffers for `rows` rows, pushing each one's handle in the order
    /// [`read`](Self::read) takes them back.
    fn alloc(
        client: &Client,
        rows: usize,
        lens: &mut impl Iterator<Item = usize>,
        handles: &mut Vec<Handle>,
    ) -> <Self::Out as LaunchArg>::RuntimeArg;

    fn __expand_store(
        scope: &Scope,
        out: &mut <Self::Out as CubeType>::ExpandType,
        row: NativeExpand<usize>,
        value: Self::ExpandType,
    );

    /// Rebuild the first `rows` rows from the bytes of their buffers.
    ///
    /// # Panics
    ///
    /// If a buffer runs out, or holds fewer than `rows` rows.
    fn read(
        bytes: &mut impl Iterator<Item = Bytes>,
        rows: usize,
        lens: &mut impl Iterator<Item = usize>,
    ) -> Vec<Self::Host>;
}

/// The lengths of the arrays a harness kernel returns, in store order, kept
/// in the kernel's context while it's expanded.
#[derive(Default)]
struct HarnessLens(Vec<usize>);

/// Store a harness kernel's return value, recording its arrays' lengths.
#[doc(hidden)]
pub fn __expand_store_output<T: HarnessOutput>(
    scope: &Scope,
    out: &mut <T::Out as CubeType>::ExpandType,
    value: T::ExpandType,
) {
    scope.ctx_mut().set_aux_ty(HarnessLens::default());
    let row = 0usize.into_expand(scope);
    T::__expand_store(scope, out, row, value);
}

/// The lengths of the arrays an expanded harness kernel returns.
#[doc(hidden)]
pub fn __output_lens(definition: &KernelDefinition) -> Vec<usize> {
    definition.body.ctx().aux_ty::<HarnessLens>().0.clone()
}

#[cube]
fn store_array<T: CubePrimitive>(out: &mut Box<[T]>, value: Array<T>) {
    for i in 0..value.len() {
        out[i] = value[i];
    }
}

/// An array comes back as a `Vec` of its length.
impl<T: CubePrimitive + CubeElement> HarnessOutput for Array<T> {
    type Out = Box<[T]>;
    type Host = Vec<T>;

    fn alloc(
        client: &Client,
        _rows: usize,
        lens: &mut impl Iterator<Item = usize>,
        handles: &mut Vec<Handle>,
    ) -> BufferArg {
        let len = lens
            .next()
            .expect("every array should have a harness length");
        // A buffer can't be empty, so an empty array still gets an element.
        alloc_column::<T>(client, len.max(1), handles)
    }

    fn __expand_store(
        scope: &Scope,
        out: &mut NativeExpand<Box<[T]>>,
        _row: NativeExpand<usize>,
        value: NativeExpand<Array<T>>,
    ) {
        let len = Array::<T>::__expand_len(scope, &value);
        scope.ctx_mut().aux_ty_mut::<HarnessLens>().0.push(len);
        store_array::expand::<T>(scope, out, value);
    }

    fn read(
        bytes: &mut impl Iterator<Item = Bytes>,
        _rows: usize,
        lens: &mut impl Iterator<Item = usize>,
    ) -> Vec<Vec<T>> {
        let len = lens
            .next()
            .expect("every array should have a harness length");
        vec![read_column(bytes, len)]
    }
}

/// A vector comes back as a `Vec` of its width, which, like an array's length, is only known once
/// the kernel is expanded. Lane `i` is stored as row `i` of its element.
impl<T: Scalar + HarnessOutput, N: Size> HarnessOutput for Vector<T, N> {
    type Out = T::Out;
    type Host = Vec<T::Host>;

    fn alloc(
        client: &Client,
        _rows: usize,
        lens: &mut impl Iterator<Item = usize>,
        handles: &mut Vec<Handle>,
    ) -> <T::Out as LaunchArg>::RuntimeArg {
        let width = lens
            .next()
            .expect("every vector should have a harness width");
        <T as HarnessOutput>::alloc(client, width, lens, handles)
    }

    fn __expand_store(
        scope: &Scope,
        out: &mut <T::Out as CubeType>::ExpandType,
        _row: NativeExpand<usize>,
        value: NativeExpand<Vector<T, N>>,
    ) {
        let width = N::__expand_value(scope);
        scope.ctx_mut().aux_ty_mut::<HarnessLens>().0.push(width);
        for lane in 0..width {
            let lane_value = value.clone().__expand_extract_method(scope, lane);
            let row = lane.into_expand(scope);
            <T as HarnessOutput>::__expand_store(scope, out, row, lane_value);
        }
    }

    fn read(
        bytes: &mut impl Iterator<Item = Bytes>,
        _rows: usize,
        lens: &mut impl Iterator<Item = usize>,
    ) -> Vec<Vec<T::Host>> {
        let width = lens
            .next()
            .expect("every vector should have a harness width");
        vec![<T as HarnessOutput>::read(bytes, width, lens)]
    }
}

/// A cube type that a harness takes as an input through a launchable carrier, for a type a
/// kernel can't launch as it is, such as one whose expand is a list of comptime length.
///
/// Every struct with `#[derive(CubeHarness)]` crosses as itself.
///
/// # Assumptions
///
/// The launch argument [`carrier_arg`](Self::carrier_arg) returns fills the kernel parameter
/// [`__expand_from_carrier`](Self::__expand_from_carrier) reads.
///
/// # Guarantees
///
/// The value [`__expand_from_carrier`](Self::__expand_from_carrier) rebuilds in the kernel is the
/// one the host passed to [`carrier_arg`](Self::carrier_arg).
pub trait HarnessInput: CubeType {
    /// The type the value is launched as.
    type Carrier: LaunchArg;

    /// The value the host passes to the harness.
    type Host;

    /// The launch argument that carries `host` into the kernel.
    fn carrier_arg(host: Self::Host) -> <Self::Carrier as LaunchArg>::RuntimeArg;

    /// Rebuild the value in the kernel from its carrier.
    fn __expand_from_carrier(
        scope: &Scope,
        carrier: <Self::Carrier as CubeType>::ExpandType,
    ) -> Self::ExpandType;
}

/// Nothing to hand back, for a function that only writes into its slices.
impl HarnessOutput for () {
    type Out = ();
    type Host = ();

    fn alloc(
        _client: &Client,
        _rows: usize,
        _lens: &mut impl Iterator<Item = usize>,
        _handles: &mut Vec<Handle>,
    ) {
    }

    fn __expand_store(_scope: &Scope, _out: &mut (), _row: NativeExpand<usize>, _value: ()) {}

    fn read(
        _bytes: &mut impl Iterator<Item = Bytes>,
        rows: usize,
        _lens: &mut impl Iterator<Item = usize>,
    ) -> Vec<()> {
        vec![(); rows]
    }
}

/// A value a table kernel takes once per row, row `i` being input `i`: a scalar, a truth, an
/// address, a struct with `#[derive(CubeHarness)]`, or a tuple of them, stored as one buffer of
/// rows per scalar, with truths and addresses encoded as [`HarnessOutput`] does.
///
/// It is not a [`HarnessInput`]: that carries one value as a launch argument, this a column of
/// rows, which a carrier of comptime length such as `Coords` cannot be.
///
/// # Assumptions
///
/// Every address taken in fits the device's address width.
///
/// # Guarantees
///
/// Row `i` that [`__expand_load_row`](Self::__expand_load_row) loads from the columns
/// [`upload`](Self::upload) made of `rows` is `rows[i]`.
pub trait TableInput: CubeType + Sized {
    /// The buffers holding every row.
    type Columns: LaunchArg;

    /// The value the host passes for one row.
    type Host: Clone;

    /// Upload `rows` as columns a kernel loads them from.
    fn upload(client: &Client, rows: &[Self::Host]) -> <Self::Columns as LaunchArg>::RuntimeArg;

    fn __expand_load_row(
        scope: &Scope,
        columns: &<Self::Columns as CubeType>::ExpandType,
        row: NativeExpand<usize>,
    ) -> Self::ExpandType;
}

fn upload_column<T: CubeElement>(client: &Client, words: &[T]) -> BufferArg {
    let handle = client.create_from_slice(T::as_bytes(words));
    // SAFETY: the buffer was created from exactly `words.len()` elements.
    unsafe { BufferArg::from_raw_parts(handle, words.len()) }
}

/// An empty column of `len` elements, its handle pushed to `handles`.
fn alloc_column<T: CubeElement>(
    client: &Client,
    len: usize,
    handles: &mut Vec<Handle>,
) -> BufferArg {
    let handle = client.empty(len * core::mem::size_of::<T>());
    handles.push(handle.clone());
    // SAFETY: the buffer holds exactly `len` elements.
    unsafe { BufferArg::from_raw_parts(handle, len) }
}

/// The first `len` elements of the next column.
fn read_column<T: CubeElement>(bytes: &mut impl Iterator<Item = Bytes>, len: usize) -> Vec<T> {
    let bytes = bytes.next().expect("every scalar should have a buffer");
    T::from_bytes(&bytes)[..len].to_vec()
}

#[cube]
fn load_row<T: CubePrimitive>(columns: &Box<[T]>, row: usize) -> T {
    columns[row]
}

#[cube]
fn store_row<T: CubePrimitive>(columns: &mut Box<[T]>, row: usize, value: T) {
    columns[row] = value;
}

impl<T: CubePrimitive + CubeElement> TableInput for T {
    type Columns = Box<[T]>;
    type Host = T;

    fn upload(client: &Client, rows: &[T]) -> BufferArg {
        upload_column(client, rows)
    }

    fn __expand_load_row(
        scope: &Scope,
        columns: &NativeExpand<Box<[T]>>,
        row: NativeExpand<usize>,
    ) -> NativeExpand<T> {
        load_row::expand::<T>(scope, columns, row)
    }
}

impl<T: CubePrimitive + CubeElement> HarnessOutput for T {
    type Out = Box<[T]>;
    type Host = T;

    fn alloc(
        client: &Client,
        rows: usize,
        _lens: &mut impl Iterator<Item = usize>,
        handles: &mut Vec<Handle>,
    ) -> BufferArg {
        alloc_column::<T>(client, rows, handles)
    }

    fn __expand_store(
        scope: &Scope,
        out: &mut NativeExpand<Box<[T]>>,
        row: NativeExpand<usize>,
        value: NativeExpand<T>,
    ) {
        store_row::expand::<T>(scope, out, row, value);
    }

    fn read(
        bytes: &mut impl Iterator<Item = Bytes>,
        rows: usize,
        _lens: &mut impl Iterator<Item = usize>,
    ) -> Vec<T> {
        read_column(bytes, rows)
    }
}

#[cube]
fn load_truth(columns: &Box<[u32]>, row: usize) -> bool {
    columns[row] != 0u32
}

#[cube]
fn store_truth(columns: &mut Box<[u32]>, row: usize, value: bool) {
    columns[row] = u32::cast_from(value);
}

impl TableInput for bool {
    type Columns = Box<[u32]>;
    type Host = bool;

    fn upload(client: &Client, rows: &[bool]) -> BufferArg {
        let words = rows
            .iter()
            .map(|&truth| u32::from(truth))
            .collect::<Vec<_>>();
        upload_column(client, &words)
    }

    fn __expand_load_row(
        scope: &Scope,
        columns: &NativeExpand<Box<[u32]>>,
        row: NativeExpand<usize>,
    ) -> NativeExpand<bool> {
        load_truth::expand(scope, columns, row)
    }
}

impl HarnessOutput for bool {
    type Out = Box<[u32]>;
    type Host = bool;

    fn alloc(
        client: &Client,
        rows: usize,
        _lens: &mut impl Iterator<Item = usize>,
        handles: &mut Vec<Handle>,
    ) -> BufferArg {
        alloc_column::<u32>(client, rows, handles)
    }

    fn __expand_store(
        scope: &Scope,
        out: &mut NativeExpand<Box<[u32]>>,
        row: NativeExpand<usize>,
        value: NativeExpand<bool>,
    ) {
        store_truth::expand(scope, out, row, value);
    }

    fn read(
        bytes: &mut impl Iterator<Item = Bytes>,
        rows: usize,
        _lens: &mut impl Iterator<Item = usize>,
    ) -> Vec<bool> {
        read_column::<u32>(bytes, rows)
            .into_iter()
            .map(|word| word != 0)
            .collect()
    }
}

#[cube]
fn load_address(columns: &Box<[u32]>, row: usize, #[comptime] wide: bool) -> usize {
    let mut address = usize::cast_from(columns[2 * row]);
    if wide {
        address += usize::cast_from(columns[2 * row + 1]) << 32;
    }
    address
}

#[cube]
fn store_address(columns: &mut Box<[u32]>, row: usize, value: usize, #[comptime] wide: bool) {
    columns[2 * row] = u32::cast_from(value);
    columns[2 * row + 1] = if wide {
        u32::cast_from(value >> 32)
    } else {
        u32::from_int(0)
    };
}

/// Whether the kernel's addresses are 64 bits wide, with a high word to read and write.
fn wide_addresses(scope: &Scope) -> bool {
    scope.ctx().address_type() == AddressType::U64
}

impl TableInput for usize {
    type Columns = Box<[u32]>;
    type Host = usize;

    fn upload(client: &Client, rows: &[usize]) -> BufferArg {
        let words = rows
            .iter()
            .flat_map(|&address| {
                let address = address as u64;
                [address as u32, (address >> 32) as u32]
            })
            .collect::<Vec<_>>();
        upload_column(client, &words)
    }

    fn __expand_load_row(
        scope: &Scope,
        columns: &NativeExpand<Box<[u32]>>,
        row: NativeExpand<usize>,
    ) -> NativeExpand<usize> {
        load_address::expand(scope, columns, row, wide_addresses(scope))
    }
}

impl HarnessOutput for usize {
    type Out = Box<[u32]>;
    type Host = usize;

    fn alloc(
        client: &Client,
        rows: usize,
        _lens: &mut impl Iterator<Item = usize>,
        handles: &mut Vec<Handle>,
    ) -> BufferArg {
        alloc_column::<u32>(client, 2 * rows, handles)
    }

    fn __expand_store(
        scope: &Scope,
        out: &mut NativeExpand<Box<[u32]>>,
        row: NativeExpand<usize>,
        value: NativeExpand<usize>,
    ) {
        store_address::expand(scope, out, row, value, wide_addresses(scope));
    }

    fn read(
        bytes: &mut impl Iterator<Item = Bytes>,
        rows: usize,
        _lens: &mut impl Iterator<Item = usize>,
    ) -> Vec<usize> {
        read_column::<u32>(bytes, 2 * rows)
            .chunks(2)
            .map(|words| {
                let address = u64::from(words[0]) | (u64::from(words[1]) << 32);
                usize::try_from(address).expect("a returned address should fit the host's `usize`")
            })
            .collect()
    }
}

macro_rules! tuple_impls {
    ($(($T:ident, $t:ident, $v:ident)),*) => {
        impl<$($T: HarnessOutput),*> HarnessOutput for ($($T,)*) {
            type Out = ($($T::Out,)*);
            type Host = ($($T::Host,)*);

            fn alloc(
                client: &Client,
                rows: usize,
                lens: &mut impl Iterator<Item = usize>,
                handles: &mut Vec<Handle>,
            ) -> <Self::Out as LaunchArg>::RuntimeArg {
                ($($T::alloc(client, rows, lens, handles),)*)
            }

            fn __expand_store(
                scope: &Scope,
                out: &mut <Self::Out as CubeType>::ExpandType,
                row: NativeExpand<usize>,
                value: Self::ExpandType,
            ) {
                let ($($t,)*) = out;
                let ($($v,)*) = value;
                $(<$T as HarnessOutput>::__expand_store(scope, $t, row.clone(), $v);)*
            }

            fn read(
                bytes: &mut impl Iterator<Item = Bytes>,
                rows: usize,
                lens: &mut impl Iterator<Item = usize>,
            ) -> Vec<Self::Host> {
                $(let mut $t = $T::read(bytes, rows, lens).into_iter();)*
                (0..rows).map(|_| ($($t.next().expect("every column should hold a value for every row"),)*)).collect()
            }
        }

        impl<$($T: TableInput),*> TableInput for ($($T,)*) {
            type Columns = ($($T::Columns,)*);
            type Host = ($($T::Host,)*);

            fn upload(
                client: &Client,
                rows: &[Self::Host],
            ) -> <Self::Columns as LaunchArg>::RuntimeArg {
                $(let mut $t = Vec::with_capacity(rows.len());)*
                for row in rows {
                    let ($($v,)*) = row.clone();
                    $($t.push($v);)*
                }
                ($($T::upload(client, &$t),)*)
            }

            fn __expand_load_row(
                scope: &Scope,
                columns: &<Self::Columns as CubeType>::ExpandType,
                row: NativeExpand<usize>,
            ) -> Self::ExpandType {
                let ($($t,)*) = columns;
                ($(<$T as TableInput>::__expand_load_row(scope, $t, row.clone()),)*)
            }
        }
    };
}

all_tuples!(tuple_impls, 1, 12, T, t, v);
