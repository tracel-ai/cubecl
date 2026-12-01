// Cube functions index their slices and swap by hand, since they can't use
// iterators or `mem::swap`.
#![allow(clippy::needless_range_loop, clippy::manual_swap)]
// This module is only compiled with `export_tests`, so its harnesses are
// ungated rather than gated to `cfg(test)`, which is false in the backends
// running them.

use alloc::vec;
use cubecl_runtime::runtime::Runtime;

use crate::{self as cubecl, prelude::*};

#[cube(harness(always), check(x in 0..1000u32, holds = |out| out % 2 == 0 && out / 2 == x))]
fn double(x: u32) -> u32 {
    x * 2
}

#[cube(harness(always))]
fn multiply_add(a: i32, b: i32, c: i32) -> i32 {
    a * b + c
}

#[cube(harness(always))]
fn offset(base: usize, delta: isize) -> i32 {
    i32::cast_from(base) + i32::cast_from(delta)
}

#[cube(harness(always))]
fn scale<F: Float>(x: F, #[comptime] factor: u32) -> F {
    x * F::cast_from(factor)
}

#[cube(harness(always))]
fn truncate_add<F: Float, I: Int>(x: F, y: I) -> I {
    I::cast_from(x) + y
}

#[cube(harness(always))]
fn truncate_sub<F, I>(x: F, y: I) -> I
where
    F: Float,
    I: Int,
{
    I::cast_from(x) - y
}

#[cube(harness(always))]
fn answer() -> u32 {
    42
}

#[cube(harness(always), check(a in 0..60u32, b in 1..9u32, oracle = (a / b, a % b)))]
fn div_rem(a: u32, b: u32) -> (u32, u32) {
    (a / b, a % b)
}

#[cube(harness(always))]
fn split<F: Float>(x: F) -> (F, i32, u32) {
    let whole = F::floor(x);
    (x - whole, i32::cast_from(whole), u32::cast_from(whole) * 2)
}

#[cube(harness(always))]
fn wrap(x: i32) -> (i32,) {
    (x + 1,)
}

#[cube(harness(always), check(by in [0u32, 3, 7], x in 0..64u32, oracle = x << by))]
fn shift(x: u32, #[comptime] by: u32) -> u32 {
    x << by
}

#[cube(harness(always), check(a in -20..20, b in -5..5, requires = b != 0, oracle = a / b))]
fn quotient(a: i32, b: i32) -> i32 {
    a / b
}

#[cube(harness(always), check(x in 3..5u32, oracle = x))]
fn successor(x: u32) -> u32 {
    x + 1
}

#[cube(harness(always), check(a in 0..4, b in [0], requires = b != 0, oracle = 0))]
fn never_divided(a: i32, b: i32) -> i32 {
    a / b
}

#[cube(harness(always))]
fn span(range: (u32, (u32, i32))) -> i32 {
    let (start, (end, shift)) = range;
    i32::cast_from(end - start) + shift
}

#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq)]
#[cube(harness(always))]
pub struct Point<F: Float> {
    x: F,
    y: F,
}

#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq)]
#[cube(harness(always))]
pub struct Segment<F: Float> {
    start: Point<F>,
    end: Point<F>,
    id: u32,
}

#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq)]
#[cube(harness(always))]
pub struct Pair {
    a: u32,
    b: i32,
}

#[cube(harness(always))]
fn swap<F: Float>(p: Point<F>) -> Point<F> {
    Point::<F> { x: p.y, y: p.x }
}

#[cube(harness(always))]
fn midpoint<F: Float>(segment: Segment<F>) -> (Point<F>, u32) {
    let x = (segment.start.x + segment.end.x) / F::new(2.0);
    let y = (segment.start.y + segment.end.y) / F::new(2.0);
    (Point::<F> { x, y }, segment.id)
}

#[cube(harness(always))]
fn translate<F: Float>(p: Point<F>, dx: F, #[comptime] times: u32) -> Point<F> {
    Point::<F> {
        x: p.x + dx * F::cast_from(times),
        y: p.y,
    }
}

#[cube(harness(always))]
fn flip(pair: Pair) -> (Pair, i32) {
    let flipped = Pair {
        a: pair.a + 1,
        b: -pair.b,
    };
    (flipped, i32::cast_from(pair.a) + pair.b)
}

#[cube(harness(always))]
fn nested(x: u32) -> (u32, (u32, i32)) {
    (x, (x + 1, -1))
}

#[cube(harness(always))]
fn sum(xs: &[u32]) -> u32 {
    let mut total = 0u32;
    for i in 0..xs.len() {
        total += xs[i];
    }
    total
}

#[cube(harness(always))]
fn pick(xs: &[u32], i: usize) -> u32 {
    xs[i]
}

#[cube(harness(always))]
fn dot<F: Float>(lhs: &[F], rhs: &[F]) -> F {
    let mut total = F::new(0.0);
    for i in 0..lhs.len() {
        total += lhs[i] * rhs[i];
    }
    total
}

#[cube(harness(always))]
fn fill(start: i32, out: &mut [i32]) {
    for i in 0..out.len() {
        out[i] = start + i32::cast_from(i);
    }
}

#[cube(harness(always))]
fn scale_into<F: Float>(xs: &[F], factor: F, out: &mut [F]) -> u32 {
    for i in 0..xs.len() {
        out[i] = xs[i] * factor;
    }
    u32::cast_from(xs.len())
}

#[cube(harness(always))]
fn mean<F: Float>(xs: Array<F>) -> F {
    let mut total = F::new(0.0);
    for i in 0..xs.len() {
        total += xs[i];
    }
    total / F::cast_from(xs.len())
}

/// Arrays of different types and lengths, around a scalar.
#[cube(harness(always))]
fn weighted_sum<F: Float>(xs: Array<F>, scale: F, weights: Array<u32>) -> F {
    let mut total = F::new(0.0);
    for i in 0..xs.len() {
        total += xs[i] * F::cast_from(weights[i]);
    }
    total * scale
}

#[cube(harness(always))]
fn doubled<F: Float>(xs: Array<F>) -> Array<F> {
    let mut out = Array::new(xs.len());
    for i in 0..xs.len() {
        out[i] = xs[i] * F::new(2.0);
    }
    out
}

/// An array whose length isn't any input's.
#[cube(harness(always))]
fn tens(#[comptime] n: usize) -> Array<u32> {
    let mut out = Array::new(n);
    for i in 0..n {
        out[i] = u32::cast_from(i) * 10;
    }
    out
}

/// Arrays of different lengths and types, around a scalar and in a nested
/// tuple. The types are 32 bits, since WGSL has no smaller integers.
#[cube(harness(always))]
fn stats(xs: Array<i32>) -> (Array<i32>, u32, (Array<u32>,)) {
    let mut prefix = Array::new(xs.len());
    let mut total = 0i32;
    for i in 0..xs.len() {
        total += xs[i];
        prefix[i] = total;
    }
    let len = xs.len();
    let mut signs = Array::new(comptime!(len + 1));
    for i in 0..xs.len() {
        signs[i] = u32::cast_from(xs[i] < 0);
    }
    signs[xs.len()] = 9u32;
    (prefix, u32::cast_from(xs.len()), (signs,))
}

#[cube(harness(always))]
fn scaled<F: Float>(p: Point<F>, xs: Array<F>, out: &mut [F]) -> Array<F> {
    let mut scaled = Array::new(xs.len());
    for i in 0..xs.len() {
        scaled[i] = xs[i] * p.x;
        out[i] = xs[i] * p.y;
    }
    scaled
}

#[cube(harness(always))]
fn swap_firsts(lhs: &mut [u32], rhs: &mut [u32]) {
    let first = lhs[0];
    lhs[0] = rhs[0];
    rhs[0] = first;
}

#[cube(harness(always))]
fn lane_offsets<N: Size>(base: u32) -> Vector<u32, N> {
    let mut offsets = Vector::<u32, N>::empty();
    #[unroll]
    for lane in 0..N::value() {
        offsets.insert(lane, base + lane as u32);
    }
    offsets
}

#[cube(harness(always))]
fn fma_lanes<F: Float, N: Size>(x: Vector<F, N>, y: Vector<F, N>, z: F) -> (Vector<F, N>, u32) {
    (fma(x, y, Vector::new(z)), N::value() as u32)
}

#[cube(harness(always))]
fn first_lane<N: Size>(x: Vector<i32, N>) -> i32 {
    x.extract(0usize)
}

/// A comptime configuration, as a kernel takes one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rounding {
    Down,
    Up,
}

#[cube(harness(always))]
fn rounded<F: Float>(x: F, #[comptime] rounding: Rounding) -> F {
    match rounding {
        Rounding::Down => F::floor(x),
        Rounding::Up => F::ceil(x),
    }
}

pub fn test_harness_comptime_enum<R: Runtime>() {
    assert_eq!(rounded::harness::<R, f32>(2.5, Rounding::Down), 2.0);
    assert_eq!(rounded::harness::<R, f32>(2.5, Rounding::Up), 3.0);
}

/// A truth, and a truth for every lane.
#[cube(harness(always))]
fn signs<N: Size>(x: Vector<f32, N>) -> (bool, Vector<bool, N>) {
    let positive = x.greater_than(&Vector::new(0.0));
    (x.extract(0usize) > 0.0, positive)
}

pub fn test_harness_bool<R: Runtime>() {
    assert_eq!(
        signs::harness::<R, Const<4>>(&[-1.0, 2.0, 0.0, 0.5]),
        (false, vec![false, true, false, true])
    );
    assert_eq!(signs::harness::<R, Const<1>>(&[3.0]), (true, vec![true]));
}

/// Two widths, defined at launch in the order the generics are declared.
#[cube(harness(always))]
fn widened<N: Size, M: Size>(x: Vector<u32, N>) -> Vector<u32, M> {
    Vector::new(x.extract(0usize) + N::value() as u32)
}

pub fn test_harness_vector<R: Runtime>() {
    assert_eq!(lane_offsets::harness::<R, Const<4>>(10), [10, 11, 12, 13]);
    assert_eq!(lane_offsets::harness::<R, Const<1>>(10), [10]);
    assert_eq!(
        fma_lanes::harness::<R, f32, Const<2>>(&[1.0, 2.0], &[3.0, 4.0], 0.5),
        (vec![3.5, 8.5], 2)
    );
    assert_eq!(
        first_lane::harness::<R, Const<8>>(&[-3, 1, 2, 3, 4, 5, 6, 7]),
        -3
    );
    assert_eq!(
        widened::harness::<R, Const<2>, Const<4>>(&[5, 0]),
        [7, 7, 7, 7]
    );
}

pub fn test_harness_scalar<R: Runtime>() {
    assert_eq!(double::harness::<R>(1), 2);
    assert_eq!(multiply_add::harness::<R>(-3, 4, 5), -7);
}

/// A `usize` or `isize` goes up at the kernel's address width, whatever the
/// host's is.
pub fn test_harness_address_scalar<R: Runtime>() {
    assert_eq!(offset::harness::<R>(3, -5), -2);
    assert_eq!(pick::harness::<R>(&[4, 5, 6], 2), 6);
}

/// A function in a block isn't reachable by path from its own module, so the
/// harness must not name it through `super`.
pub fn test_harness_block_scoped<R: Runtime>() {
    #[cube(harness(always))]
    fn negate(x: i32) -> i32 {
        -x
    }

    assert_eq!(negate::harness::<R>(3), -3);
}

/// The number of inputs and outputs don't have to match, and the outputs of a
/// tuple don't have to share a type.
pub fn test_harness_outputs<R: Runtime>() {
    assert_eq!(answer::harness::<R>(), 42);
    assert_eq!(div_rem::harness::<R>(17, 5), (3, 2));
    assert_eq!(split::harness::<R, f32>(3.25), (0.25, 3, 6));
    assert_eq!(wrap::harness::<R>(-8), (-7,));
}

/// A table runs a function once per input in one launch spanning several cubes, the inputs of
/// several parameters as a tuple and a tuple return as one.
pub fn test_table<R: Runtime>() {
    let inputs = (0..1000u32)
        .map(|a| (a, a % 7 + 1))
        .collect::<alloc::vec::Vec<_>>();
    for ((a, b), (q, r)) in div_rem::table::<R>(&inputs) {
        assert_eq!((q, r), (a / b, a % b), "div_rem({a}, {b})");
    }
}

/// Comptime arguments are the same for every input, and a generic scalar crosses as a column.
pub fn test_table_comptime_generic<R: Runtime>() {
    let rows = scale::table::<R, f32>(3, &[1.0, -2.5, 0.0]);
    assert_eq!(rows, [(1.0, 3.0), (-2.5, -7.5), (0.0, 0.0)]);
}

/// A tuple input crosses as a column per element, nested tuples included.
pub fn test_table_tuple_input<R: Runtime>() {
    let rows = span::table::<R>(&[(2, (9, -1)), (0, (4, 3))]);
    assert_eq!(rows, [((2, (9, -1)), 6), ((0, (4, 3)), 7)]);
}

/// A check holds each row to its oracle.
pub fn test_check_oracle<R: Runtime>() {
    div_rem::check::<R>();
}

/// A check holds each row to a property of its result.
pub fn test_check_holds<R: Runtime>() {
    double::check::<R>();
}

/// A check launches its table once per comptime value.
pub fn test_check_comptime_list<R: Runtime>() {
    shift::check::<R>();
}

/// A check runs only the inputs `requires` keeps.
pub fn test_check_requires<R: Runtime>() {
    quotient::check::<R>();
}

/// A failing check names the first failing row's inputs and the harness call reproducing it.
pub fn test_check_failure_reports_the_inputs<R: Runtime>() {
    successor::check::<R>();
}

/// A check whose `requires` keeps no input fails.
pub fn test_check_without_inputs_fails<R: Runtime>() {
    never_divided::check::<R>();
}

/// An empty table launches nothing.
pub fn test_table_empty<R: Runtime>() {
    assert!(double::table::<R>(&[]).is_empty());
}

/// Tuples nest, since every value is read back through `HarnessOutput`.
pub fn test_harness_nested<R: Runtime>() {
    assert_eq!(nested::harness::<R>(4), (4, (5, -1)));
}

/// Cube types cross both ways, nested in each other and in tuples.
pub fn test_harness_cube_type<R: Runtime>() {
    assert_eq!(
        swap::harness::<R, f32>(Point { x: 1.0, y: 2.0 }),
        Point { x: 2.0, y: 1.0 }
    );

    let segment = Segment {
        start: Point { x: 0.0, y: 2.0 },
        end: Point { x: 4.0, y: 6.0 },
        id: 7,
    };
    assert_eq!(
        midpoint::harness::<R, f32>(segment),
        (Point { x: 2.0, y: 4.0 }, 7)
    );

    assert_eq!(
        translate::harness::<R, f32>(Point { x: 1.0, y: 5.0 }, 0.5, 4),
        Point { x: 3.0, y: 5.0 }
    );

    assert_eq!(
        flip::harness::<R>(Pair { a: 2, b: 3 }),
        (Pair { a: 3, b: -3 }, 5)
    );
}

/// An array goes up as a host slice, and is copied into an array of its length
/// in the kernel.
pub fn test_harness_array<R: Runtime>() {
    assert_eq!(mean::harness::<R, f32>(&[1.0, 2.0, 3.0, 4.0]), 2.5);
    assert_eq!(
        weighted_sum::harness::<R, f32>(&[1.0, 2.0], 0.5, &[3, 4]),
        5.5
    );
}

/// A returned array comes back as a `Vec` of the length the kernel gave it, on
/// its own, in tuples, next to a cube type and a written back slice.
pub fn test_harness_array_return<R: Runtime>() {
    assert_eq!(
        doubled::harness::<R, f32>(&[1.0, -2.0, 3.5]),
        [2.0, -4.0, 7.0]
    );
    // No empty array, since WGSL rejects an array of length 0.
    assert_eq!(tens::harness::<R>(4), [0, 10, 20, 30]);
    assert_eq!(
        stats::harness::<R>(&[3, -1, 4]),
        (vec![3, 2, 6], 3, (vec![0, 1, 0, 9],))
    );

    let mut out = [0.0; 2];
    let p = Point { x: 2.0, y: 3.0 };
    assert_eq!(
        scaled::harness::<R, f32>(p, &[1.0, 4.0], &mut out),
        [2.0, 8.0]
    );
    assert_eq!(out, [3.0, 12.0]);
}

/// A host slice goes up as a buffer of its length, and a mutable one comes
/// back written, like the function ran on the host.
pub fn test_harness_slice<R: Runtime>() {
    assert_eq!(sum::harness::<R>(&[1, 2, 3, 4]), 10);
    assert_eq!(
        dot::harness::<R, f32>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]),
        32.0
    );

    let mut out = [0; 4];
    fill::harness::<R>(7, &mut out);
    assert_eq!(out, [7, 8, 9, 10]);

    let mut out = [0.0; 3];
    assert_eq!(
        scale_into::harness::<R, f32>(&[1.0, -2.0, 0.5], 2.0, &mut out),
        3
    );
    assert_eq!(out, [2.0, -4.0, 1.0]);

    let (mut lhs, mut rhs) = ([1, 2], [3, 4]);
    swap_firsts::harness::<R>(&mut lhs, &mut rhs);
    assert_eq!((lhs, rhs), ([3, 2], [1, 4]));

    assert_eq!(sum::harness::<R>(&[]), 0);
    fill::harness::<R>(7, &mut []);
}

pub fn test_harness_generic<R: Runtime>() {
    assert_eq!(scale::harness::<R, f32>(1.5, 4), 6.0);
    assert_eq!(truncate_add::harness::<R, f32, i32>(2.75, 3), 5);
    assert_eq!(truncate_sub::harness::<R, f32, i32>(2.75, 3), -1);
}

#[cube(harness(always))]
fn tripled(x: u32) -> usize {
    usize::cast_from(x) * 3
}

#[cube(harness(always))]
fn index_and_twice(x: u32) -> (usize, u32) {
    (usize::cast_from(x), x * 2)
}

/// A returned `usize` comes back whatever the kernel's address width.
pub fn test_harness_address_return<R: Runtime>() {
    assert_eq!(tripled::harness::<R>(14), 42);
    assert_eq!(index_and_twice::harness::<R>(5), (5, 10));
}

#[cube(harness(always))]
fn choose(flag: bool, a: u32, b: u32) -> u32 {
    if flag { a } else { b }
}

#[cube(harness(always))]
fn both(lhs: bool, rhs: bool) -> bool {
    lhs && rhs
}

/// A truth goes up as a `u32` and is one again in the kernel.
pub fn test_harness_bool_input<R: Runtime>() {
    assert_eq!(choose::harness::<R>(true, 1, 2), 1);
    assert_eq!(choose::harness::<R>(false, 1, 2), 2);
    assert!(both::harness::<R>(true, true));
    assert!(!both::harness::<R>(true, false));
}

/// A struct whose fields are an address and a truth.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq)]
#[cube(harness(always))]
pub struct Cursor {
    index: usize,
    open: bool,
}

#[cube(harness(always))]
fn advance(cursor: Cursor, step: usize) -> Cursor {
    Cursor {
        index: cursor.index + step,
        open: !cursor.open,
    }
}

/// A cube type's `usize` and `bool` fields cross both ways.
pub fn test_harness_address_and_bool_fields<R: Runtime>() {
    assert_eq!(
        advance::harness::<R>(
            Cursor {
                index: 4,
                open: true
            },
            3
        ),
        Cursor {
            index: 7,
            open: false
        }
    );
}

#[cube(harness(always))]
fn spread<F: Float>(range: (u32, u32), nested: (bool, (F, Pair))) -> (u32, F) {
    let (flag, (scale, pair)) = nested;
    let width = range.1 - range.0;
    let width = if flag { width + pair.a } else { width };
    (width, scale * F::cast_from(pair.b))
}

/// A tuple crosses element by element, nested tuples, generics and cube types included.
pub fn test_harness_tuple_input<R: Runtime>() {
    assert_eq!(
        spread::harness::<R, f32>((3, 10), (true, (0.5, Pair { a: 2, b: -4 }))),
        (9, -2.0)
    );
    assert_eq!(
        spread::harness::<R, f32>((3, 10), (false, (2.0, Pair { a: 2, b: 3 }))),
        (7, 6.0)
    );
}

/// A list of comptime length, with a hand-written expand: each entry is its own value, so the
/// type can't be launched as it is.
pub struct Extents;

pub struct ExtentsExpand {
    /// The entries, read by their comptime index.
    values: alloc::vec::Vec<NativeExpand<u32>>,
}

impl CubeType for Extents {
    type ExpandType = ExtentsExpand;
}

impl Clone for ExtentsExpand {
    fn clone(&self) -> Self {
        Self {
            values: self.values.clone(),
        }
    }
}

impl CubeDebug for ExtentsExpand {}

impl ExpandTypeClone for ExtentsExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl IntoExpand for ExtentsExpand {
    type Expand = Self;
    fn into_expand(self, _scope: &Scope) -> Self {
        self
    }
}

impl AsRefExpand for ExtentsExpand {
    fn __expand_ref_method(&self, _scope: &Scope) -> &Self {
        self
    }
}

impl AsMutExpand for ExtentsExpand {
    fn __expand_ref_mut_method(&mut self, _scope: &Scope) -> &mut Self {
        self
    }
}

impl PlaceExpand for ExtentsExpand {
    fn create_mut_place(self, _: &Scope) -> Self {
        self
    }
    fn read_place(self, _: &Scope) -> Self {
        self
    }
}

#[cube]
impl Extents {
    /// The entry at comptime `i`.
    pub fn at(&self, #[comptime] i: usize) -> u32 {
        intrinsic!(|_| self.values[i])
    }

    /// The comptime length.
    #[allow(clippy::len_without_is_empty)] // The length is known as the kernel compiles.
    pub fn len(&self) -> comptime_type!(usize) {
        intrinsic!(|_| self.values.len())
    }
}

/// The entries go up as a sequence of scalars, one per entry, and become the list again in the
/// kernel.
impl HarnessInput for Extents {
    type Carrier = Sequence<u32>;
    type Host = alloc::vec::Vec<u32>;

    fn carrier_arg(host: Self::Host) -> SequenceArg<u32> {
        host.into_iter().collect()
    }

    fn __expand_from_carrier(_scope: &Scope, carrier: SequenceExpand<u32>) -> ExtentsExpand {
        ExtentsExpand {
            values: carrier.into_iter().collect(),
        }
    }
}

#[cube(harness(always))]
fn volume(extents: Extents) -> u32 {
    let mut total = 1u32;
    #[unroll]
    for i in 0..extents.len() {
        total *= extents.at(i);
    }
    total
}

/// A cube type with a hand-written expand crosses through its `HarnessInput` carrier.
pub fn test_harness_carried_input<R: Runtime>() {
    assert_eq!(volume::harness::<R>(vec![2, 3, 4]), 24);
    assert_eq!(volume::harness::<R>(vec![5]), 5);
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_harness {
    () => {
        mod harness {
            use super::*;

            #[$crate::runtime_tests::test_log::test]
            fn harness_address_return() {
                cubecl_core::runtime_tests::harness::test_harness_address_return::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_bool_input() {
                cubecl_core::runtime_tests::harness::test_harness_bool_input::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_address_and_bool_fields() {
                cubecl_core::runtime_tests::harness::test_harness_address_and_bool_fields::<
                    TestRuntime,
                >();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_tuple_input() {
                cubecl_core::runtime_tests::harness::test_harness_tuple_input::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_carried_input() {
                cubecl_core::runtime_tests::harness::test_harness_carried_input::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_bool() {
                cubecl_core::runtime_tests::harness::test_harness_bool::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_scalar() {
                cubecl_core::runtime_tests::harness::test_harness_scalar::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_address_scalar() {
                cubecl_core::runtime_tests::harness::test_harness_address_scalar::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_block_scoped() {
                cubecl_core::runtime_tests::harness::test_harness_block_scoped::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_outputs() {
                cubecl_core::runtime_tests::harness::test_harness_outputs::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn table() {
                cubecl_core::runtime_tests::harness::test_table::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn table_comptime_generic() {
                cubecl_core::runtime_tests::harness::test_table_comptime_generic::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn table_tuple_input() {
                cubecl_core::runtime_tests::harness::test_table_tuple_input::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn check_oracle() {
                cubecl_core::runtime_tests::harness::test_check_oracle::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn check_holds() {
                cubecl_core::runtime_tests::harness::test_check_holds::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn check_comptime_list() {
                cubecl_core::runtime_tests::harness::test_check_comptime_list::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn check_requires() {
                cubecl_core::runtime_tests::harness::test_check_requires::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            #[should_panic(
                expected = "x = 3 gave 4, expected 3. Reproduce with successor::harness::<R>(3)"
            )]
            fn check_failure_reports_the_inputs() {
                cubecl_core::runtime_tests::harness::test_check_failure_reports_the_inputs::<
                    TestRuntime,
                >();
            }

            #[$crate::runtime_tests::test_log::test]
            #[should_panic(expected = "keeps no input")]
            fn check_without_inputs_fails() {
                cubecl_core::runtime_tests::harness::test_check_without_inputs_fails::<TestRuntime>(
                );
            }

            #[$crate::runtime_tests::test_log::test]
            fn table_empty() {
                cubecl_core::runtime_tests::harness::test_table_empty::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_nested() {
                cubecl_core::runtime_tests::harness::test_harness_nested::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_cube_type() {
                cubecl_core::runtime_tests::harness::test_harness_cube_type::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_slice() {
                cubecl_core::runtime_tests::harness::test_harness_slice::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_array() {
                cubecl_core::runtime_tests::harness::test_harness_array::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_array_return() {
                cubecl_core::runtime_tests::harness::test_harness_array_return::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_comptime_enum() {
                cubecl_core::runtime_tests::harness::test_harness_comptime_enum::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_vector() {
                cubecl_core::runtime_tests::harness::test_harness_vector::<TestRuntime>();
            }

            #[$crate::runtime_tests::test_log::test]
            fn harness_generic() {
                cubecl_core::runtime_tests::harness::test_harness_generic::<TestRuntime>();
            }
        }
    };
}
