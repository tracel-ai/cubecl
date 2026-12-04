//! Closure parameters of `#[cube]` functions: the caller's closure is called with the scope
//! first, passed on to another function as it is or borrowed, and reached from a method.

use crate::prelude::*;
use crate::{self as cubecl};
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

#[cube(launch_unchecked)]
fn kernel_closure_parameters(input: &[u32], output: &mut [u32]) {
    if UNIT_POS == 0 {
        let scale = input[0];
        // Captures a runtime value: (5 * 3) * 2.
        output[0] = sum_twice(5u32, |x| x * scale);
        // Passed on before it is called: (7 + 3) * 2.
        output[1] = sum_twice_passed_on(7u32, |x| x + scale);
        // A `&mut` argument, written through in a runtime loop: 1 + 3 * 4.
        let mut value = 1u32;
        step_in_loop(&mut value, input[1], |v| *v += scale);
        output[2] = value;
        // Called from a method: 10 * 3.
        let mut counter = Counter { total: 10u32 };
        counter.update(|total| total * scale);
        output[3] = counter.total;
        // Lent before it is called again: (5 * 3) * 3.
        output[4] = sum_thrice(5u32, |x| x * scale);
    }
}

pub fn test_closure_parameters<R: Runtime>(client: Client) {
    let input = client.create_from_slice(u32::as_bytes(&[3, 4]));
    let output = client.create_from_slice(u32::as_bytes(&[0, 0, 0, 0, 0]));

    unsafe {
        kernel_closure_parameters::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(input, 2),
            BufferArg::from_raw_parts(output.clone(), 5),
        );
    }

    let actual = client.read_one(output).unwrap();
    assert_eq!(u32::from_bytes(&actual), [30, 20, 13, 30, 45]);
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_closure {
    () => {
        mod closure {
            use super::*;

            #[$crate::runtime_tests::test_log::test]
            fn test_closure_parameters() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::closure::test_closure_parameters::<TestRuntime>(client);
            }
        }
    };
}
