//! Closure parameters of `#[cube]` functions: the caller's closure is called with the scope
//! first, passed on to another function as it is or borrowed, reached from a method, and handed
//! cube structs.

use crate::prelude::*;
use crate::{self as cubecl};
use alloc::vec::Vec;
use cubecl_runtime::runtime::Runtime;

/// `f` applied to `value` twice, the results summed.
#[cube]
fn sum_twice(value: u32, mut f: impl FnMut(u32) -> u32) -> u32 {
    f(value) + f(value)
}

/// [`sum_twice`] reached through another function that takes `f` and passes it on.
#[cube]
fn sum_twice_passed_on(value: u32, f: impl FnMut(u32) -> u32) -> u32 {
    sum_twice(value, f)
}

/// [`sum_twice`] lent `f`, then `f` applied to `value` once more, all three summed.
#[cube]
fn sum_thrice(value: u32, mut f: impl FnMut(u32) -> u32) -> u32 {
    sum_twice(value, &mut f) + f(value)
}

/// `f` called on `value` once for each of `count` steps of a runtime loop.
#[cube]
fn step_in_loop(value: &mut u32, count: u32, mut f: impl FnMut(&mut u32)) {
    for _ in 0..count {
        f(value);
    }
}

/// `f` applied to `value` once, through `Fn`.
#[cube]
fn apply(value: u32, f: impl Fn(u32) -> u32) -> u32 {
    f(value)
}

/// `f` handed `item`, a cube value of a type the caller names.
#[cube]
fn apply_to<T: CubeType>(item: &mut T, f: impl FnOnce(&mut T)) {
    f(item);
}

#[derive(CubeType)]
struct Counter {
    total: u32,
}

#[cube]
impl Counter {
    /// `f` handed this counter's total, the result kept as the new total.
    fn update(&mut self, f: impl FnOnce(u32) -> u32) {
        self.total = f(self.total);
    }
}

/// Every case at once, each into a cell of its own; `input` holds `[scale, count]`.
#[cube(launch_unchecked)]
fn kernel_closure_parameters(input: &[u32], output: &mut [u32]) {
    if UNIT_POS == 0 {
        let scale = input[0];
        output[0] = sum_twice(5u32, |x| x * scale);
        output[1] = sum_twice_passed_on(7u32, |x| x + scale);
        let mut value = 1u32;
        step_in_loop(&mut value, input[1], |v| *v += scale);
        output[2] = value;
        let mut counter = Counter { total: 10u32 };
        counter.update(|total| total * scale);
        output[3] = counter.total;
        output[4] = sum_thrice(5u32, |x| x * scale);
        output[5] = apply(6u32, |x| x + scale);
        let mut bumped = Counter { total: 2u32 };
        apply_to::<Counter>(&mut bumped, |c| c.total += scale);
        output[6] = bumped.total;
    }
}

/// The cells [`kernel_closure_parameters`] writes, with a scale of 3 and a count of 4.
fn closure_cells<R: Runtime>(client: Client) -> Vec<u32> {
    let input = client.create_from_slice(u32::as_bytes(&[3, 4]));
    let output = client.create_from_slice(u32::as_bytes(&[0; 7]));

    unsafe {
        kernel_closure_parameters::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(input, 2),
            BufferArg::from_raw_parts(output.clone(), 7),
        );
    }

    u32::from_bytes(&client.read_one(output).unwrap()).to_vec()
}

/// A closure capturing a runtime value, called twice: (5 * 3) * 2.
pub fn test_closure_captures<R: Runtime>(client: Client) {
    assert_eq!(closure_cells::<R>(client)[0], 30);
}

/// A closure passed on before it is called: (7 + 3) * 2.
pub fn test_closure_passed_on<R: Runtime>(client: Client) {
    assert_eq!(closure_cells::<R>(client)[1], 20);
}

/// A `&mut` argument written through in a runtime loop: 1 + 3 * 4.
pub fn test_closure_in_runtime_loop<R: Runtime>(client: Client) {
    assert_eq!(closure_cells::<R>(client)[2], 13);
}

/// A closure parameter of a method: 10 * 3.
pub fn test_closure_of_method<R: Runtime>(client: Client) {
    assert_eq!(closure_cells::<R>(client)[3], 30);
}

/// A closure lent before it is called again: (5 * 3) * 3.
pub fn test_closure_lent<R: Runtime>(client: Client) {
    assert_eq!(closure_cells::<R>(client)[4], 45);
}

/// An `Fn` closure: 6 + 3.
pub fn test_closure_fn<R: Runtime>(client: Client) {
    assert_eq!(closure_cells::<R>(client)[5], 9);
}

/// A closure handed a cube struct of a generic type: 2 + 3.
pub fn test_closure_takes_cube_struct<R: Runtime>(client: Client) {
    assert_eq!(closure_cells::<R>(client)[6], 5);
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_closure {
    () => {
        mod closure {
            use super::*;

            $crate::testgen_closure!(@cases
                test_closure_captures,
                test_closure_passed_on,
                test_closure_in_runtime_loop,
                test_closure_of_method,
                test_closure_lent,
                test_closure_fn,
                test_closure_takes_cube_struct
            );
        }
    };
    (@cases $($case:ident),*) => {
        $(
            #[$crate::runtime_tests::test_log::test]
            fn $case() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::closure::$case::<TestRuntime>(client);
            }
        )*
    };
}
