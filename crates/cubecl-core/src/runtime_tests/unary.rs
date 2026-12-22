#![allow(clippy::approx_constant)]

use alloc::vec::Vec;
use core::f64::consts::PI;
use cubecl_runtime::runtime::Runtime;

use core::fmt::Display;

use crate::{self as cubecl, as_type};

use cubecl::prelude::*;
use cubecl_runtime::server::Handle;

pub(crate) fn assert_equals_approx<F: num_traits::Float + CubeElement + Display>(
    client: &Client,
    output: Handle,
    expected: &[F],
    epsilon: F,
) {
    let actual = client.read_one_unchecked(output);
    let actual = F::from_bytes(&actual);

    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (*a - *e).abs() < epsilon
                || (a.is_nan() && e.is_nan())
                || (a.is_infinite()
                    && e.is_infinite()
                    && a.is_sign_positive() == e.is_sign_positive()),
            "Values differ more than epsilon: actual={}, expected={}, difference={}, epsilon={}
index: {}
actual: {:?}
expected: {:?}",
            a,
            e,
            (*a - *e).abs(),
            epsilon,
            i,
            actual,
            expected
        );
    }
}

fn ordered_f32_bits(value: f32) -> i32 {
    let bits = value.to_bits() as i32;
    if bits < 0 { i32::MIN - bits } else { bits }
}

fn assert_f32_ulp_le(actual: f32, expected: f32, max_ulp: u32) {
    if actual == expected {
        return;
    }

    let diff = ordered_f32_bits(actual).abs_diff(ordered_f32_bits(expected));
    assert!(
        diff <= max_ulp,
        "Values differ by more than {max_ulp} ulp: actual={actual}, expected={expected}, ulp_diff={diff}"
    );
}

macro_rules! test_unary_impl {
    (
        $test_name:ident,
        $float_type:ident,
        $unary_func:expr,
        [$({
            input_vectorization: $input_vectorization:expr,
            out_vectorization: $out_vectorization:expr,
            input: $input:expr,
            expected: $expected:expr
        }),*]) => {
        test_unary_impl!($test_name, $float_type, $unary_func, [$({
            input_vectorization: $input_vectorization,
            out_vectorization: $out_vectorization,
            input: $input,
            expected: $expected
        }),*], 0.02);
    };
    (
        $test_name:ident,
        $float_type:ident,
        $unary_func:expr,
        [$({
            input_vectorization: $input_vectorization:expr,
            out_vectorization: $out_vectorization:expr,
            input: $input:expr,
            expected: $expected:expr
        }),*],
        $epsilon:expr) => {
        pub fn $test_name<R: Runtime, $float_type: Float + num_traits::Float + CubeElement + Display>(client: Client) {
            #[cube(launch_unchecked, fast_math = FastMath::all())]
            fn test_function<$float_type: Float, In: Size, Out: Size>(
                input: &[Vector<$float_type, In>], output: &mut [Vector<$float_type, Out>]
            ) {
                if ABSOLUTE_POS < input.len() {
                    output[ABSOLUTE_POS] = Vector::cast_from($unary_func(input[ABSOLUTE_POS]));
                }
            }

            $(
            {
                let input = $input;
                let output_handle = client.empty(input.len() * core::mem::size_of::<$float_type>());
                let input_handle = client.create_from_slice($float_type::as_bytes(input));

                unsafe {
                    test_function::launch_unchecked::<$float_type>(
                        &client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d((input.len() / $input_vectorization as usize) as u32),
                        $input_vectorization,
                        $out_vectorization,
                        BufferArg::from_raw_parts(input_handle, input.len()),
                        BufferArg::from_raw_parts(output_handle.clone(), $expected.len()),
                    )
                };

                assert_equals_approx::<$float_type>(&client, output_handle, $expected, $float_type::new($epsilon));
            }
            )*
        }
    };
}

macro_rules! test_unary_impl_fixed {
    (
        $test_name:ident,
        $float_type:ident,
        $out_type:ident,
        $unary_func:expr,
        [$({
            input_vectorization: $input_vectorization:expr,
            input: $input:expr,
            expected: $expected:expr
        }),*]) => {
        pub fn $test_name<R: Runtime, $float_type: Float + num_traits::Float + CubeElement + Display>(client: Client) {
            #[cube(launch_unchecked)]
            fn test_function<$float_type: Float, N: Size>(
                input: &[Vector<$float_type, N>],
                output: &mut [Vector<$out_type, N>]
            ) {
                if ABSOLUTE_POS < input.len() {
                    output[ABSOLUTE_POS] = Vector::cast_from($unary_func(input[ABSOLUTE_POS]));
                }
            }

            $(
            {
                let input = $input;
                let output_handle = client.empty(input.len() * core::mem::size_of::<$out_type>());
                let input_handle = client.create_from_slice($float_type::as_bytes(input));

                unsafe {
                    test_function::launch_unchecked::<$float_type>(
                        &client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d((input.len() / $input_vectorization as usize) as u32),
                        $input_vectorization,
                        BufferArg::from_raw_parts(input_handle, input.len()),
                        BufferArg::from_raw_parts(output_handle.clone(), $expected.len()),
                    )
                };

                let actual = client.read_one_unchecked(output_handle);
                let actual = $out_type::from_bytes(&actual);

                assert_eq!(actual, $expected);
            }
            )*
        }
    };
}

macro_rules! test_unary_impl_int {
    (
        $test_name:ident,
        $int_type:ident,
        $unary_func:expr,
        [$({
            input_vectorization: $input_vectorization:expr,
            input: $input:expr,
            expected: $expected:expr
        }),*]) => {
        pub fn $test_name<R: Runtime, $int_type: Int + CubeElement>(client: Client) {
            #[cube(launch_unchecked)]
            fn test_function<$int_type: Int, N: Size>(
                input: &[Vector<$int_type, N>],
                output: &mut [Vector<$int_type, N>]
            ) {
                if ABSOLUTE_POS < input.len() {
                    output[ABSOLUTE_POS] = Vector::cast_from($unary_func(input[ABSOLUTE_POS]));
                }
            }

            $(
            {
                let input = $input;
                let output_handle = client.empty(input.len() * core::mem::size_of::<$int_type>());
                let input_handle = client.create_from_slice($int_type::as_bytes(input));

                unsafe {
                    test_function::launch_unchecked::<$int_type>(
                        &client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d((input.len() / $input_vectorization as usize) as u32),
                        $input_vectorization,
                        BufferArg::from_raw_parts(input_handle, input.len()),
                        BufferArg::from_raw_parts(output_handle.clone(), $expected.len()),
                    )
                };

                let actual = client.read_one_unchecked(output_handle);
                let actual = $int_type::from_bytes(&actual);

                assert_eq!(actual, $expected);
            }
            )*
        }
    };
}

macro_rules! test_unary_impl_int_fixed {
    (
        $test_name:ident,
        $int_type:ident,
        $out_type:ident,
        $unary_func:expr,
        [$({
            input_vectorization: $input_vectorization:expr,
            input: $input:expr,
            expected: $expected:expr
        }),*]) => {
        pub fn $test_name<R: Runtime, $int_type: Int + CubeElement>(client: Client) {
            #[cube(launch_unchecked)]
            fn test_function<$int_type: Int, N: Size>(
                input: &[Vector<$int_type, N>],
                output: &mut [Vector<$out_type, N>]
            ) {
                if ABSOLUTE_POS < input.len() {
                    output[ABSOLUTE_POS] = Vector::cast_from($unary_func(input[ABSOLUTE_POS]));
                }
            }

            $(
            {
                let input = $input;
                let output_handle = client.empty(input.len() * core::mem::size_of::<$out_type>());
                let input_handle = client.create_from_slice($int_type::as_bytes(input));

                unsafe {
                    test_function::launch_unchecked::<$int_type>(
                        &client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d((input.len() / $input_vectorization as usize) as u32),
                        $input_vectorization,
                        BufferArg::from_raw_parts(input_handle, input.len()),
                        BufferArg::from_raw_parts(output_handle.clone(), $expected.len()),
                    )
                };

                let actual = client.read_one_unchecked(output_handle);
                let actual = $out_type::from_bytes(&actual);

                assert_eq!(actual, $expected);
            }
            )*
        }
    };
}

test_unary_impl!(test_sin, F, Vector::sin, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1.570_796_4, 3.141_592_7, -1.570_796_4],
        expected: as_type![F: 0., 1., 0., -1.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1.570_796_4, 3.141_592_7, -1.570_796_4],
        expected: as_type![F: 0., 1., 0., -1.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1.570_796_4, 3.141_592_7, -1.570_796_4],
        expected: as_type![F: 0., 1., 0., -1.]
    },
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 4.5, 6., -7.5, 8., -12.5, 12., 20., -25.],
        expected: as_type![F: -0.977_530_1, -0.279_415_5, -0.937_999_96, 0.989_358_25, 0.066_321_895, -0.536_572_93, 0.912_945_3, 0.132_351_76]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 4.5, 6., -7.5, 8., -12.5, 12., 20., -25.],
        expected: as_type![F: -0.977_530_1, -0.279_415_5, -0.937_999_96, 0.989_358_25, 0.066_321_895, -0.536_572_93, 0.912_945_3, 0.132_351_76]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 4.5, 6., -7.5, 8., -12.5, 12., 20., -25.],
        expected: as_type![F: -0.977_530_1, -0.279_415_5, -0.937_999_96, 0.989_358_25, 0.066_321_895, -0.536_572_93, 0.912_945_3, 0.132_351_76]
    }
]);

test_unary_impl!(test_recip, F, Vector::recip, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 1., 2., 4., 0.5],
        expected: as_type![F: 1., 0.5, 0.25, 2.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 1., 2., 4., 0.5],
        expected: as_type![F: 1., 0.5, 0.25, 2.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 1., 2., 4., 0.5],
        expected: as_type![F: 1., 0.5, 0.25, 2.]
    }
]);

test_unary_impl!(test_cos, F, Vector::cos, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1.570_796_4, 3.141_592_7, -1.570_796_4],
        expected: as_type![F: 1., 0., -1., 0.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1.570_796_4, 3.141_592_7, -1.570_796_4],
        expected: as_type![F: 1., 0., -1., 0.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1.570_796_4, 3.141_592_7, -1.570_796_4],
        expected: as_type![F: 1., 0., -1., 0.]
    },
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 4.5, 6., -7.5, 8., -12.5, 12., 20., -25.],
        expected: as_type![F: -0.210_795_8, 0.960_170_27, 0.346_635_3, -0.145_500_03, 0.997_798_26, 0.843_853_95, 0.408_082_07, 0.991_202_83]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 4.5, 6., -7.5, 8., -12.5, 12., 20., -25.],
        expected: as_type![F: -0.210_795_8, 0.960_170_27, 0.346_635_3, -0.145_500_03, 0.997_798_26, 0.843_853_95, 0.408_082_07, 0.991_202_83]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 4.5, 6., -7.5, 8., -12.5, 12., 20., -25.],
        expected: as_type![F: -0.210_795_8, 0.960_170_27, 0.346_635_3, -0.145_500_03, 0.997_798_26, 0.843_853_95, 0.408_082_07, 0.991_202_83]
    }
]);

test_unary_impl!(test_tan, F, Vector::tan, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 0.785_398_2, 1.047_197_6, -0.785_398_2],
        expected: as_type![F: 0., 1., 1.732_050_8, -1.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 0.785_398_2, 1.047_197_6, -0.785_398_2],
        expected: as_type![F: 0., 1., 1.732_050_8, -1.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 0.785_398_2, 1.047_197_6, -0.785_398_2],
        expected: as_type![F: 0., 1., 1.732_050_8, -1.]
    }
]);

test_unary_impl!(test_asin, F, Vector::asin, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 0.5, 1., -0.5, -1.],
        expected: as_type![F: 0., 0.523_598_8, 1.570_796_4, -0.523_598_8, -1.570_796_4]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 0.5, 1., -0.5],
        expected: as_type![F: 0., 0.523_598_8, 1.570_796_4, -0.523_598_8]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 0.5, 1., -0.5],
        expected: as_type![F: 0., 0.523_598_8, 1.570_796_4, -0.523_598_8]
    }
]);

test_unary_impl!(test_acos, F, Vector::acos, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 1., 0.5, 0., -0.5, -1.],
        expected: as_type![F: 0., 1.047_197_6, 1.570_796_4, 2.094_395_2, 3.141_592_7]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 1., 0.5, 0., -0.5],
        expected: as_type![F: 0., 1.047_197_6, 1.570_796_4, 2.094_395_2]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 1., 0.5, 0., -0.5],
        expected: as_type![F: 0., 1.047_197_6, 1.570_796_4, 2.094_395_2]
    }
]);

test_unary_impl!(test_atan, F, Vector::atan, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1., -1., 1000., -1000.],
        expected: as_type![F: 0., 0.785_398_2, -0.785_398_2, 1.569_796_3, -1.569_796_3]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1., -1., 1000.],
        expected: as_type![F: 0., 0.785_398_2, -0.785_398_2, 1.569_796_3]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1., -1., 1000.],
        expected: as_type![F: 0., 0.785_398_2, -0.785_398_2, 1.569_796_3]
    }
]);

test_unary_impl!(test_sinh, F, Vector::sinh, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1., -1., 2., -2.],
        expected: as_type![F: 0., 1.175_201_2, -1.175_201_2, 3.626_860_4, -3.626_860_4]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1., -1., 2.],
        expected: as_type![F: 0., 1.175_201_2, -1.175_201_2, 3.626_860_4]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1., -1., 2.],
        expected: as_type![F: 0., 1.175_201_2, -1.175_201_2, 3.626_860_4]
    }
]);

test_unary_impl!(test_cosh, F, Vector::cosh, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1., -1., 2., -2.],
        expected: as_type![F: 1., 1.543_080_7, 1.543_080_7, 3.762_195_6, 3.762_195_6]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1., -1., 2.],
        expected: as_type![F: 1., 1.543_080_7, 1.543_080_7, 3.762_195_6]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1., -1., 2.],
        expected: as_type![F: 1., 1.543_080_7, 1.543_080_7, 3.762_195_6]
    }
]);

test_unary_impl!(test_tanh, F, Vector::tanh, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1., -1., 2., -2.],
        expected: as_type![F: 0., 0.761_594_2, -0.761_594_2, 0.964_027_6, -0.964_027_6]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1., -1., 2.],
        expected: as_type![F: 0., 0.761_594_2, -0.761_594_2, 0.964_027_6]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1., -1., 2.],
        expected: as_type![F: 0., 0.761_594_2, -0.761_594_2, 0.964_027_6]
    },
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0.25, 0.5, 0.75, -0.25, 3., -4., 0.125, -0.75],
        expected: as_type![F: 0.244_918_66, 0.462_117_17, 0.635_148_94, -0.244_918_66, 0.995_054_8, -0.999_329_3, 0.124_353, -0.635_148_94]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0.25, 0.5, 0.75, -0.25, 3., -4., 0.125, -0.75],
        expected: as_type![F: 0.244_918_66, 0.462_117_17, 0.635_148_94, -0.244_918_66, 0.995_054_8, -0.999_329_3, 0.124_353, -0.635_148_94]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0.25, 0.5, 0.75, -0.25, 3., -4., 0.125, -0.75],
        expected: as_type![F: 0.244_918_66, 0.462_117_17, 0.635_148_94, -0.244_918_66, 0.995_054_8, -0.999_329_3, 0.124_353, -0.635_148_94]
    }
]);

// `tanh` is `±1` for large `|x|` in every float type, never NaN, also past where `e^|x|`
// overflows (88.7 in `f32`, 11.1 in `f16`). NaN stays NaN.
test_unary_impl!(test_tanh_large, F, Vector::tanh, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 15., 30., 89., 1000., f64::INFINITY, -15., -30., -89.,
            -1000., f64::NEG_INFINITY, f64::NAN, 4.],
        expected: as_type![F: 1., 1., 1., 1., 1., -1., -1., -1., -1., -1., f64::NAN, 0.999_329_3]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 15., 30., 89., 1000., f64::INFINITY, -15., -30., -89.,
            -1000., f64::NEG_INFINITY, f64::NAN, 4.],
        expected: as_type![F: 1., 1., 1., 1., 1., -1., -1., -1., -1., -1., f64::NAN, 0.999_329_3]
    }
], 1e-3);

test_unary_impl!(test_exp, F, Vector::exp, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1., -1., 2., 0.5, -0.5, -2., 1.5],
        expected: as_type![F: 1., 2.718_281_7, 0.367_879_45, 7.389_056, 1.648_721_2, 0.606_530_67, 0.135_335_28, 4.481_689]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1., -1., 2., 0.5, -0.5, -2., 1.5],
        expected: as_type![F: 1., 2.718_281_7, 0.367_879_45, 7.389_056, 1.648_721_2, 0.606_530_67, 0.135_335_28, 4.481_689]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1., -1., 2., 0.5, -0.5, -2., 1.5],
        expected: as_type![F: 1., 2.718_281_7, 0.367_879_45, 7.389_056, 1.648_721_2, 0.606_530_67, 0.135_335_28, 4.481_689]
    }
]);

test_unary_impl!(test_exp2, F, Vector::exp2, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1., -1., 3., 0.5, -0.5, -10., 1.5],
        expected: as_type![F: 1., 2., 0.5, 8., 1.414_213_6, 0.707_106_77, 0.000_976_562_5, 2.828_427_1]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1., -1., 3., 0.5, -0.5, -10., 1.5],
        expected: as_type![F: 1., 2., 0.5, 8., 1.414_213_6, 0.707_106_77, 0.000_976_562_5, 2.828_427_1]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1., -1., 3., 0.5, -0.5, -10., 1.5],
        expected: as_type![F: 1., 2., 0.5, 8., 1.414_213_6, 0.707_106_77, 0.000_976_562_5, 2.828_427_1]
    }
]);

test_unary_impl!(test_ln, F, Vector::ln, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 1., 2., 0.5, 10., 0.25, 4., 100., 0.125],
        expected: as_type![F: 0., 0.693_147_2, -0.693_147_2, 2.302_585_1, -1.386_294_4, 1.386_294_4, 4.605_170_2, -2.079_441_5]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 1., 2., 0.5, 10., 0.25, 4., 100., 0.125],
        expected: as_type![F: 0., 0.693_147_2, -0.693_147_2, 2.302_585_1, -1.386_294_4, 1.386_294_4, 4.605_170_2, -2.079_441_5]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 1., 2., 0.5, 10., 0.25, 4., 100., 0.125],
        expected: as_type![F: 0., 0.693_147_2, -0.693_147_2, 2.302_585_1, -1.386_294_4, 1.386_294_4, 4.605_170_2, -2.079_441_5]
    }
]);

test_unary_impl!(test_asinh, F, Vector::asinh, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1., -1., 2., -2.],
        expected: as_type![F: 0., 0.881_373_6, -0.881_373_6, 1.443_635_5, -1.443_635_5]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1., -1., 2.],
        expected: as_type![F: 0., 0.881_373_6, -0.881_373_6, 1.443_635_5]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1., -1., 2.],
        expected: as_type![F: 0., 0.881_373_6, -0.881_373_6, 1.443_635_5]
    }
]);

test_unary_impl!(test_acosh, F, Vector::acosh, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 1., 2., 3., 10.],
        expected: as_type![F: 0., 1.316_958, 1.762_747_2, 2.993_223]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 1., 2., 3., 10.],
        expected: as_type![F: 0., 1.316_958, 1.762_747_2, 2.993_223]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 1., 2., 3., 10.],
        expected: as_type![F: 0., 1.316_958, 1.762_747_2, 2.993_223]
    }
]);

test_unary_impl!(test_atanh, F, Vector::atanh, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 0.5, -0.5, 0.9, -0.9],
        expected: as_type![F: 0., 0.549_306_15, -0.549_306_15, 1.472_219_5, -1.472_219_5]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 0.5, -0.5, 0.9],
        expected: as_type![F: 0., 0.549_306_15, -0.549_306_15, 1.472_219_5]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 0.5, -0.5, 0.9],
        expected: as_type![F: 0., 0.549_306_15, -0.549_306_15, 1.472_219_5]
    }
]);

test_unary_impl!(test_sqrt, F, Vector::sqrt, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1., 4., 9., 16., 25.],
        expected: as_type![F: 0., 1., 2., 3., 4., 5.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1., 4., 9.],
        expected: as_type![F: 0., 1., 2., 3.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1., 4., 9.],
        expected: as_type![F: 0., 1., 2., 3.]
    }
]);

// Multiples of 90 are where `sin(to_radians(x))` misses 0 and ±1.
test_unary_impl!(test_sind, F, sind, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 30., 90., 180., -90., 270., 360., 390.],
        expected: as_type![F: 0., 0.5, 1., 0., -1., -1., 0., 0.5]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 30., 90., 180., -90., 270., 360., 390.],
        expected: as_type![F: 0., 0.5, 1., 0., -1., -1., 0., 0.5]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 30., 90., 180., -90., 270., 360., 390.],
        expected: as_type![F: 0., 0.5, 1., 0., -1., -1., 0., 0.5]
    }
]);

test_unary_impl!(test_cosd, F, cosd, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 60., 90., 180., -90., 270., 360., 120.],
        expected: as_type![F: 1., 0.5, 0., -1., 0., 0., 1., -0.5]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 60., 90., 180., -90., 270., 360., 120.],
        expected: as_type![F: 1., 0.5, 0., -1., 0., 0., 1., -0.5]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 60., 90., 180., -90., 270., 360., 120.],
        expected: as_type![F: 1., 0.5, 0., -1., 0., 0., 1., -0.5]
    }
]);

test_unary_impl!(test_tand, F, tand, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 45., 60., -45., 135., 180., 225., -30.],
        expected: as_type![F: 0., 1., 1.732_050_8, -1., -1., 0., 1., -0.577_350_26]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 45., 60., -45., 135., 180., 225., -30.],
        expected: as_type![F: 0., 1., 1.732_050_8, -1., -1., 0., 1., -0.577_350_26]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 45., 60., -45., 135., 180., 225., -30.],
        expected: as_type![F: 0., 1., 1.732_050_8, -1., -1., 0., 1., -0.577_350_26]
    }
]);

// `f16` holds 180 to within 0.125, as in `test_degrees`.
test_unary_impl!(test_asind, F, asind, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 0.5, 1., -0.5, -1., 0.707_106_77, -0.866_025_4, 0.],
        expected: as_type![F: 0., 30., 90., -30., -90., 45., -60., 0.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 0.5, 1., -0.5, -1., 0.707_106_77, -0.866_025_4, 0.],
        expected: as_type![F: 0., 30., 90., -30., -90., 45., -60., 0.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 0.5, 1., -0.5, -1., 0.707_106_77, -0.866_025_4, 0.],
        expected: as_type![F: 0., 30., 90., -30., -90., 45., -60., 0.]
    }
], 0.3);

test_unary_impl!(test_acosd, F, acosd, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 1., 0.5, 0., -0.5, -1., 0.707_106_77, -0.866_025_4, 1.],
        expected: as_type![F: 0., 60., 90., 120., 180., 45., 150., 0.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 1., 0.5, 0., -0.5, -1., 0.707_106_77, -0.866_025_4, 1.],
        expected: as_type![F: 0., 60., 90., 120., 180., 45., 150., 0.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 1., 0.5, 0., -0.5, -1., 0.707_106_77, -0.866_025_4, 1.],
        expected: as_type![F: 0., 60., 90., 120., 180., 45., 150., 0.]
    }
], 0.3);

test_unary_impl!(test_atand, F, atand, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 1., -1., 1.732_050_8, -0.577_350_26, 1000., -1000., 0.],
        expected: as_type![F: 0., 45., -45., 60., -30., 89.942_7, -89.942_7, 0.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 1., -1., 1.732_050_8, -0.577_350_26, 1000., -1000., 0.],
        expected: as_type![F: 0., 45., -45., 60., -30., 89.942_7, -89.942_7, 0.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 1., -1., 1.732_050_8, -0.577_350_26, 1000., -1000., 0.],
        expected: as_type![F: 0., 45., -45., 60., -30., 89.942_7, -89.942_7, 0.]
    }
], 0.3);

test_unary_impl!(test_degrees, F, Vector::to_degrees, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., PI / 2., PI, PI * 2., -PI / 2., -PI, -PI * 2.],
        expected: as_type![F: 0., 90., 180., 360., -90., -180., -360.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., PI / 2., PI, -PI / 2.],
        expected: as_type![F: 0., 90., 180., -90.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., PI / 2., PI, -PI / 2.],
        expected: as_type![F: 0., 90., 180., -90.]
    }
], 0.3);

test_unary_impl!(test_radians, F, Vector::to_radians, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0., 90., 180., 360., -90., -180., -360.],
        expected: as_type![F: 0., PI / 2., PI, PI * 2., -PI / 2., -PI, -PI * 2.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 0., 90., 180., -90.],
        expected: as_type![F: 0., PI / 2., PI, -PI / 2.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0., 90., 180., -90.],
        expected: as_type![F: 0., PI / 2., PI, -PI / 2.]
    }
]);

test_unary_impl!(
    test_magnitude,
    F,
    Vector::magnitude,
    [
        {
            input_vectorization: 1,
            out_vectorization: 1,
            input: as_type![F: -1., 23.1, -1.4, 5.1],
            expected: as_type![F: 1., 23.1, 1.4, 5.1]
        },
        {
            input_vectorization: 2,
            out_vectorization: 1,
            input: as_type![F: -1., 0., 1., 5.],
            expected: as_type![F: 1.0, 5.099]
        },
        {
            input_vectorization: 4,
            out_vectorization: 1,
            input: as_type![F: -1., 0., 1., 5.],
            expected: as_type![F: 5.196]
        },
        {
            input_vectorization: 4,
            out_vectorization: 1,
            input: as_type![F: 0., 0., 0., 0.],
            expected: as_type![F: 0.]
        }
    ]
);

test_unary_impl!(
    test_vector_sum,
    F,
    Vector::vector_sum,
    [
        {
            input_vectorization: 1,
            out_vectorization: 1,
            input: as_type![F: -1., 23.1, -1.4, 5.1],
            expected: as_type![F: -1., 23.1, -1.4, 5.1]
        },
        {
            input_vectorization: 2,
            out_vectorization: 1,
            input: as_type![F: 1., 3., 2., 5.],
            expected: as_type![F: 4., 7.]
        },
        {
            input_vectorization: 4,
            out_vectorization: 1,
            input: as_type![F: 1., 2., 3., 4.],
            expected: as_type![F: 10.]
        },
        {
            input_vectorization: 4,
            out_vectorization: 1,
            input: as_type![F: 0., 0., 0., 0.],
            expected: as_type![F: 0.]
        },
        {
            input_vectorization: 4,
            out_vectorization: 1,
            input: as_type![F: -1., 1., -2., 2.],
            expected: as_type![F: 0.]
        }
    ]
);

test_unary_impl!(test_abs, F, Vector::abs, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: -1., 0., 2., -3.],
        expected: as_type![F: 1., 0., 2., 3.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: -1., 0., 2., -3.],
        expected: as_type![F: 1., 0., 2., 3.]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: -1., 0., 2., -3.],
        expected: as_type![F: 1., 0., 2., 3.]
    }
]);

test_unary_impl!(test_inverse_sqrt, F, Vector::inverse_sqrt, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 1.0, 4.0, 16.0, 0.25],
        expected: as_type![F: 1.0, 0.5, 0.25, 2.0]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 9.0, 25.0, 0.0625, 100.0],
        expected: as_type![F: 0.333_333_34, 0.2, 4.0, 0.1]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0.0, 0.01, 64.0, 0.111111],
        expected: as_type![F: f64::INFINITY, 10.0, 0.125, 3.0]
    }
]);

test_unary_impl!(test_cbrt, F, Vector::cbrt, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 0.0, 1.0, 8.0, -27.0],
        expected: as_type![F: 0.0, 1.0, 2.0, -3.0]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 64.0, -0.125, 2.0, 1000.0],
        expected: as_type![F: 4.0, -0.5, 1.259_921, 10.0]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: -1.0, 0.001, 3.0, -125.0],
        expected: as_type![F: -1.0, 0.1, 1.442_25, -5.0]
    }
]);

test_unary_impl!(test_inverse_cbrt, F, Vector::inverse_cbrt, [
    {
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: 1.0, 8.0, -27.0, 0.125],
        expected: as_type![F: 1.0, 0.5, -0.333_333_34, 2.0]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: 64.0, -0.001, 2.0, 1000.0],
        expected: as_type![F: 0.25, -10.0, 0.793_700_5, 0.1]
    },
    {
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: 0.0, -1.0, 0.008, 125.0],
        expected: as_type![F: f64::INFINITY, -1.0, 5.0, 0.2]
    }
]);

// No zero vector: its normalization is `0 / 0`, and these kernels opt into fast math, under which
// a compiler may assume no NaN arises (Metal folds it to 1).
test_unary_impl!(
    test_normalize,
    F,
    Vector::normalize,
    [
        {
            input_vectorization: 1,
            out_vectorization: 1,
            input: as_type![F: -1., -2.5, 1., 5.],
            expected: as_type![F: -1., -1., 1., 1.]
        },
        {
            input_vectorization: 2,
            out_vectorization: 2,
            input: as_type![F: -1., 0., 1., 5.],
            expected: as_type![F: -1.0, 0.0, 0.196, 0.981]
        },
        {
            input_vectorization: 4,
            out_vectorization: 4,
            input: as_type![F: -1., 0., 1., 5.],
            expected: as_type![F: -0.192, 0.0, 0.192, 0.962]
        }
    ]
);

test_unary_impl!(
    test_trunc,
    F,
    Vector::trunc,
    [{
        input_vectorization: 1,
        out_vectorization: 1,
        input: as_type![F: -1.2, -1., -0., 0.],
        expected: as_type![F: -1., -1., -0., 0.]
    },
    {
        input_vectorization: 2,
        out_vectorization: 2,
        input: as_type![F: f64::NAN, 1., 1.2, 1.9],
        expected: as_type![F: f64::NAN, 1., 1., 1.0]
    },{
        input_vectorization: 4,
        out_vectorization: 4,
        input: as_type![F: -0.9, 0.2, f64::NAN, 1.99],
        expected: as_type![F: -0., 0., f64::NAN, 1.]
    }]
);

test_unary_impl_fixed!(
    test_is_nan,
    F,
    u32,
    IsNan::is_nan,
    [
        {
            input_vectorization: 1,
            input: &[F::new(0.), F::NAN, F::INFINITY, F::NEG_INFINITY],
            expected: as_type![u32: false as i64, true as i64, false as i64, false as i64]
        },
        {
            input_vectorization: 2,
            input: &[F::INFINITY, F::new(-100.), F::NAN, F::NEG_INFINITY],
            expected: as_type![u32: false as i64, false as i64, true as i64, false as i64]
        },
        {
            input_vectorization: 4,
            input: &[F::NEG_INFINITY, F::INFINITY, F::new(100.), F::NAN],
            expected: as_type![u32: false as i64, false as i64, false as i64, true as i64]
        }
    ]
);

test_unary_impl_fixed!(
    test_is_inf,
    F,
    u32,
    IsInf::is_inf,
    [
        {
            input_vectorization: 1,
            input: as_type![F: 0., f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
            expected: as_type![u32: false as i64, false as i64, true as i64, true as i64]
        },
        {
            input_vectorization: 2,
            input: as_type![F: f64::INFINITY, -100., f64::NAN, f64::NEG_INFINITY],
            expected: as_type![u32: true as i64, false as i64, false as i64, true as i64]
        },
        {
            input_vectorization: 4,
            input: as_type![F: f64::NEG_INFINITY, f64::INFINITY, 100., f64::NAN],
            expected: as_type![u32: true as i64, true as i64, false as i64, false as i64]
        }
    ]
);

pub fn test_log1p_f32<R: Runtime>(client: Client) {
    #[cube(launch_unchecked)]
    fn test_function<In: Size, Out: Size>(
        input: &[Vector<f32, In>],
        output: &mut [Vector<f32, Out>],
    ) {
        if ABSOLUTE_POS < input.len() {
            output[ABSOLUTE_POS] = Vector::cast_from(input[ABSOLUTE_POS].log1p());
        }
    }

    // Small values where `(1 + x).ln()` is 0 or loses most of its bits, plus ordinary,
    // large and edge inputs.
    let input = &[
        1.0e-8f32, -2.0e-8, 1.0e-5, -1.0e-5, 0.5, 10.0, 1.0e30, -0.999,
    ];

    for &(input_vectorization, out_vectorization) in &[(1usize, 1usize), (2, 2), (4, 4)] {
        let output_handle = client.empty(input.len() * core::mem::size_of::<f32>());
        let input_handle = client.create_from_slice(f32::as_bytes(input));

        unsafe {
            test_function::launch_unchecked(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d((input.len() / input_vectorization) as u32),
                input_vectorization,
                out_vectorization,
                BufferArg::from_raw_parts(input_handle, input.len()),
                BufferArg::from_raw_parts(output_handle.clone(), input.len()),
            )
        };

        let actual = client.read_one_unchecked(output_handle);
        let actual = f32::from_bytes(&actual);

        for (i, &x) in input.iter().enumerate() {
            assert_f32_ulp_le(actual[i], x.ln_1p(), 4);
        }
    }
}

pub fn test_log1p_f32_edges<R: Runtime>(client: Client) {
    #[cube(launch_unchecked)]
    fn test_function(input: &[f32], output: &mut [f32]) {
        if ABSOLUTE_POS < input.len() {
            output[ABSOLUTE_POS] = input[ABSOLUTE_POS].log1p();
        }
    }

    let input = &[0.0f32, -1.0, f32::INFINITY, f32::NAN];
    let output_handle = client.empty(input.len() * core::mem::size_of::<f32>());
    let input_handle = client.create_from_slice(f32::as_bytes(input));

    unsafe {
        test_function::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(input.len() as u32),
            BufferArg::from_raw_parts(input_handle, input.len()),
            BufferArg::from_raw_parts(output_handle.clone(), input.len()),
        )
    };

    let actual = client.read_one_unchecked(output_handle);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual[0], 0.0);
    assert_eq!(actual[1], f32::NEG_INFINITY);
    assert_eq!(actual[2], f32::INFINITY);
    assert!(actual[3].is_nan());
}

#[cube(launch_unchecked)]
fn expm1_f32_kernel<In: Size, Out: Size>(
    input: &[Vector<f32, In>],
    output: &mut [Vector<f32, Out>],
) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] = Vector::cast_from(input[ABSOLUTE_POS].exp_m1());
    }
}

fn run_expm1_f32(client: &Client, input: &[f32], vectorization: usize) -> Vec<f32> {
    let output_handle = client.empty(core::mem::size_of_val(input));
    let input_handle = client.create_from_slice(f32::as_bytes(input));

    unsafe {
        expm1_f32_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d((input.len() / vectorization) as u32),
            vectorization,
            vectorization,
            BufferArg::from_raw_parts(input_handle, input.len()),
            BufferArg::from_raw_parts(output_handle.clone(), input.len()),
        )
    };

    let actual = client.read_one_unchecked(output_handle);
    f32::from_bytes(&actual).to_vec()
}

pub fn test_expm1_f32<R: Runtime>(client: Client) {
    // Both signs, from where `expm1(x) == x` in f32, through the range where `exp(x) - 1`
    // cancels most of its bits, to values where `exp(x)` is far from one.
    let input = &[
        1.0e-7f32, -1.0e-7, 1.5e-5, -1.5e-5, 3.0e-4, -7.0e-4, 1.0e-2, -3.0e-2, 0.25, -0.4, 2.0,
        -3.0, 10.0, -20.0, 0.75, -0.9,
    ];

    for vectorization in [1usize, 2, 4] {
        let actual = run_expm1_f32(&client, input, vectorization);
        for (&x, &actual) in input.iter().zip(actual.iter()) {
            assert!(
                ordered_f32_bits(actual).abs_diff(ordered_f32_bits(x.exp_m1())) <= 4,
                "expm1({x}) with vectorization {vectorization}: actual={actual}, expected={}",
                x.exp_m1()
            );
        }
    }
}

#[cube(launch_unchecked)]
fn expm1_f64_kernel(input: &[f64], output: &mut [f64]) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS].exp_m1();
    }
}

fn ordered_f64_bits(value: f64) -> i64 {
    let bits = value.to_bits() as i64;
    if bits < 0 { i64::MIN - bits } else { bits }
}

pub fn test_expm1_f64<R: Runtime>(client: Client) {
    if !client
        .properties()
        .supports_type(cubecl_ir::ElemType::Float(cubecl_ir::FloatKind::F64))
    {
        return;
    }
    // The f32 series would leave f64 millions of ulp off near |x| = 0.5 (`expm1(-0.49)`); the
    // longer f64 series keeps every magnitude within a few ulp. Only the series range
    // `|x| < 0.5` is checked: past it the polyfill is `exp(x) - 1`, and f64 `exp` isn't exact on
    // every backend that reports f64 support (wgpu gave `expm1(0.5) = -1`).
    let input = &[
        1.0e-300f64,
        -1.0e-17,
        1.5e-5,
        -1.3e-5,
        3.0e-4,
        -7.0e-4,
        1.0e-2,
        -3.0e-2,
        0.25,
        -0.4,
        0.49,
        -0.49,
        0.4999,
        -0.4999,
        0.0,
        -0.0,
    ];
    let output_handle = client.empty(core::mem::size_of_val(input));
    let input_handle = client.create_from_slice(f64::as_bytes(input));

    unsafe {
        expm1_f64_kernel::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(input.len() as u32),
            BufferArg::from_raw_parts(input_handle, input.len()),
            BufferArg::from_raw_parts(output_handle.clone(), input.len()),
        )
    };

    let actual = client.read_one_unchecked(output_handle);
    let actual = f64::from_bytes(&actual);
    for (&x, &actual) in input.iter().zip(actual.iter()) {
        assert!(
            ordered_f64_bits(actual).abs_diff(ordered_f64_bits(x.exp_m1())) <= 4,
            "expm1({x}): actual={actual}, expected={}",
            x.exp_m1()
        );
    }
}

pub fn test_expm1_f32_edges<R: Runtime>(client: Client) {
    let input = &[
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        100.0,
        -100.0,
        f32::MIN_POSITIVE,
    ];

    for vectorization in [1usize, 2, 4] {
        let actual = run_expm1_f32(&client, input, vectorization);

        assert_eq!(actual[0], 0.0, "expm1(0)");
        assert_eq!(actual[1], 0.0, "expm1(-0)");
        assert_eq!(actual[2], f32::INFINITY, "expm1(inf)");
        assert_eq!(actual[3], -1.0, "expm1(-inf)");
        assert!(
            actual[4].is_nan(),
            "expm1(NaN) should be NaN, got {}",
            actual[4]
        );
        assert_eq!(actual[5], f32::INFINITY, "expm1(100)");
        assert_eq!(actual[6], -1.0, "expm1(-100)");
        assert_f32_ulp_le(actual[7], f32::MIN_POSITIVE, 4);
    }
}

test_unary_impl_int_fixed!(test_count_ones, I, u32, Vector::count_ones, [
    {
        input_vectorization: 1,
        input: as_type![I: 0b1110_0010, 0b1000_0000, 0b1111_1111],
        expected: &[4, 1, 8]
    },
    {
        input_vectorization: 2,
        input: as_type![I: 0b1110_0010, 0b1000_0000, 0b1111_1111, 0b1100_0001],
        expected: &[4, 1, 8, 3]
    },
    {
        input_vectorization: 4,
        input: as_type![I: 0b1110_0010, 0b1000_0000, 0b1111_1111, 0b1100_0001],
        expected: &[4, 1, 8, 3]
    }
]);

macro_rules! shift {
    ($value:expr) => {{
        let shift = (size_of::<I>() - 1) * 8;
        $value << shift
    }};
}

test_unary_impl_int!(test_reverse_bits, I, ReverseBits::reverse_bits, [
    {
        input_vectorization: 1,
        input: as_type![I: 0b1110_0010, 0b1000_0000, 0b1111_1111],
        expected: as_type![I: shift!(0b0100_0111), shift!(0b0000_0001), shift!(0b1111_1111)]
    },
    {
        input_vectorization: 2,
        input: as_type![I: 0b1110_0010, 0b1000_0000, 0b1111_1111, 0b1100_0001],
        expected: as_type![I: shift!(0b0100_0111), shift!(0b0000_0001), shift!(0b1111_1111), shift!(0b1000_0011)]
    },
    {
        input_vectorization: 4,
        input: as_type![I: 0b1110_0010, 0b1000_0000, 0b1111_1111, 0b1100_0001],
        expected: as_type![I: shift!(0b0100_0111), shift!(0b0000_0001), shift!(0b1111_1111), shift!(0b1000_0011)]
    }
]);

macro_rules! norm_lead {
    ($value:expr) => {{
        let shift = (size_of::<I>() - 1) * 8;
        $value + shift as u32
    }};
}

test_unary_impl_int_fixed!(test_leading_zeros, I, u32, Vector::leading_zeros, [
    {
        input_vectorization: 1,
        input: as_type![I: 0b1110_0010, 0b0000_0000, 0b0010_1111],
        expected: &[norm_lead!(0), norm_lead!(8), norm_lead!(2)]
    },
    {
        input_vectorization: 2,
        input: as_type![I: 0b1110_0010, 0b0000_0000, 0b0010_1111, 0b1111_1111],
        expected: &[norm_lead!(0), norm_lead!(8), norm_lead!(2), norm_lead!(0)]
    },
    {
        input_vectorization: 4,
        input: as_type![I: 0b1110_0010, 0b0000_0000, 0b0010_1111, 0b1111_1111],
        expected: &[norm_lead!(0), norm_lead!(8), norm_lead!(2), norm_lead!(0)]
    }
]);

test_unary_impl_int_fixed!(test_find_first_set, I, u32, Vector::find_first_set, [
    {
        input_vectorization: 1,
        input: as_type![I: 0b1110_0010, 0b0000_0000, 0b1111_1111],
        expected: &[2, 0, 1]
    },
    {
        input_vectorization: 2,
        input: as_type![I: 0b1110_0010, 0b0000_0000, 0b1111_1111, 0b1000_0000],
        expected: &[2, 0, 1, 8]
    },
    {
        input_vectorization: 4,
        input: as_type![I: 0b1110_0010, 0b0000_0000, 0b1111_1111, 0b1000_0000],
        expected: &[2, 0, 1, 8]
    }
]);

test_unary_impl_int_fixed!(test_trailing_zeros, I, u32, Vector::trailing_zeros, [
    {
        input_vectorization: 1,
        input: as_type![I: 0b1110_0010, 0b0000_0000, 0b0010_1000],
        // trailing zeros: 1, all bits (size*8), 3
        expected: &[1, size_of::<I>() as u32 * 8, 3]
    },
    {
        input_vectorization: 2,
        input: as_type![I: 0b1110_0010, 0b0000_0000, 0b0010_1000, 0b1111_1111],
        expected: &[1, size_of::<I>() as u32 * 8, 3, 0]
    },
    {
        input_vectorization: 4,
        input: as_type![I: 0b1110_0010, 0b0000_0000, 0b0010_1000, 0b1111_1111],
        expected: &[1, size_of::<I>() as u32 * 8, 3, 0]
    }
]);

#[cube(launch_unchecked)]
fn non_finite_constants_kernel<F: Float>(scalars: &mut [F], vectors: &mut [Vector<F, Const<4>>]) {
    if ABSOLUTE_POS == 0 {
        scalars[0] = F::new(f64::INFINITY);
        scalars[1] = F::new(f64::NEG_INFINITY);
        scalars[2] = F::new(f64::NAN);
        vectors[0] = Vector::new(F::new(f64::INFINITY));
        vectors[1] = Vector::new(F::new(f64::NEG_INFINITY));
        vectors[2] = Vector::new(F::new(f64::NAN));
    }
}

#[cube(launch_unchecked)]
fn erf_f32_kernel<In: Size, Out: Size>(input: &[Vector<f32, In>], output: &mut [Vector<f32, Out>]) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] = Vector::cast_from(input[ABSOLUTE_POS].erf());
    }
}

fn run_erf_f32(client: &Client, input: &[f32], vectorization: usize) -> Vec<f32> {
    let output_handle = client.empty(core::mem::size_of_val(input));
    let input_handle = client.create_from_slice(f32::as_bytes(input));

    unsafe {
        erf_f32_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d((input.len() / vectorization) as u32),
            vectorization,
            vectorization,
            BufferArg::from_raw_parts(input_handle, input.len()),
            BufferArg::from_raw_parts(output_handle.clone(), input.len()),
        )
    };

    let actual = client.read_one_unchecked(output_handle);
    f32::from_bytes(&actual).to_vec()
}

/// `erf` of both signs against the exact value rounded to f32, on both sides of `0.84375`, where
/// the polyfill changes form.
pub fn test_erf_f32<R: Runtime>(client: Client) {
    let positive: &[(f32, f32)] = &[
        (0.0, 0.0),
        (1.0e-30, 1.1283791e-30),
        (1.0e-10, 1.1283792e-10),
        (1.0e-6, 1.1283792e-6),
        (1.27e-6, 1.4330416e-6),
        (0.0001, 0.000112837915),
        (0.001, 0.0011283788),
        (0.0207, 0.023354113),
        (0.0314, 0.035419464),
        (0.1, 0.112462915),
        (0.3, 0.32862678),
        (0.4706588, 0.4943409),
        (0.5, 0.5204999),
        (0.7, 0.6778012),
        (0.8, 0.74210095),
        (0.84, 0.7651427),
        (0.84374994, 0.7672256),
        (0.84375, 0.7672257),
        (0.85, 0.7706681),
        (1.0, 0.8427008),
        (1.2, 0.91031396),
        (1.5, 0.96610516),
        (2.0, 0.9953223),
        (2.5, 0.999593),
        (3.5, 0.9999993),
        (4.0, 1.0),
        (5.0, 1.0),
        (5.9, 1.0),
        (6.1, 1.0),
        (10.0, 1.0),
    ];
    let cases: Vec<(f32, f32)> = positive
        .iter()
        .flat_map(|&(x, expected)| [(x, expected), (-x, -expected)])
        .collect();
    let input: Vec<f32> = cases.iter().map(|&(x, _)| x).collect();

    for vectorization in [1usize, 2, 4] {
        let actual = run_erf_f32(&client, &input, vectorization);
        for (&(x, expected), &actual) in cases.iter().zip(actual.iter()) {
            // The polyfill is within 1 ulp below `0.84375`, but targets with a native `erf` run
            // this too. Above, 5 ulp is the polyfill's `3e-7`.
            let max_ulp = if x.abs() < 0.84375 { 2 } else { 5 };
            assert!(
                ordered_f32_bits(actual).abs_diff(ordered_f32_bits(expected)) <= max_ulp,
                "erf({x}) with vectorization {vectorization}: actual={actual}, expected={expected}"
            );
        }
    }
}

pub fn test_erf_f32_edges<R: Runtime>(client: Client) {
    // WGSL, Vulkan and Metal may ignore the sign of a zero.
    let keeps_zero_sign = !["wgpu", "metal"]
        .iter()
        .any(|runtime| client.name().starts_with(runtime));
    let input = &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.0];

    for vectorization in [1usize, 2, 4] {
        let actual = run_erf_f32(&client, input, vectorization);

        assert_eq!(actual[0], 1.0, "erf(inf)");
        assert_eq!(actual[1], -1.0, "erf(-inf)");
        assert!(
            actual[2].is_nan(),
            "erf(NaN) should be NaN, got {}",
            actual[2]
        );
        assert_eq!(actual[3], 0.0, "erf(-0)");
        assert!(
            actual[3].is_sign_negative() || !keeps_zero_sign,
            "erf(-0) should be -0"
        );
    }
}

/// Infinite and NaN constants compile and keep their value, as scalars and vector splats.
pub fn test_non_finite_constants<
    R: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
) {
    let scalars = client.empty(3 * size_of::<F>());
    let vectors = client.empty(3 * 4 * size_of::<F>());
    unsafe {
        non_finite_constants_kernel::launch_unchecked::<F>(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(scalars.clone(), 3),
            BufferArg::from_raw_parts(vectors.clone(), 3 * 4),
        );
    }

    let scalars = client.read_one_unchecked(scalars);
    let vectors = client.read_one_unchecked(vectors);
    let scalars = F::from_bytes(&scalars);
    let vectors = F::from_bytes(&vectors);
    assert_eq!(scalars.len(), 3, "a failed launch reads back nothing");
    for (i, value) in scalars.iter().chain(vectors).enumerate() {
        // Each scalar, then each vector's four lanes: +inf, -inf, NaN.
        let which = if i < 3 { i } else { (i - 3) / 4 };
        let value = num_traits::ToPrimitive::to_f64(value).unwrap();
        let ok = match which {
            0 => value.is_infinite() && value.is_sign_positive(),
            1 => value.is_infinite() && value.is_sign_negative(),
            _ => value.is_nan(),
        };
        assert!(
            ok,
            "value {i} is {value}, expected {}",
            ["inf", "-inf", "NaN"][which]
        );
    }
}

#[derive(CubeType, Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum HalfFunction {
    Exp,
    Exp2,
    Ln,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
    Asin,
    Acos,
    Atan,
    Asinh,
    Acosh,
    Atanh,
    Atan2,
    Powf,
}

#[cube(launch_unchecked)]
fn half_function_kernel<F: Float, N: Size>(
    lhs: &[Vector<F, N>],
    rhs: &[Vector<F, N>],
    output: &mut [Vector<F, N>],
    #[comptime] function: HalfFunction,
) {
    if ABSOLUTE_POS < lhs.len() {
        let x = lhs[ABSOLUTE_POS];
        output[ABSOLUTE_POS] = match function {
            HalfFunction::Exp => x.exp(),
            HalfFunction::Exp2 => x.exp2(),
            HalfFunction::Ln => x.ln(),
            HalfFunction::Sin => x.sin(),
            HalfFunction::Cos => x.cos(),
            HalfFunction::Tan => x.tan(),
            HalfFunction::Sinh => x.sinh(),
            HalfFunction::Cosh => x.cosh(),
            HalfFunction::Tanh => x.tanh(),
            HalfFunction::Asin => x.asin(),
            HalfFunction::Acos => x.acos(),
            HalfFunction::Atan => x.atan(),
            HalfFunction::Asinh => x.asinh(),
            HalfFunction::Acosh => x.acosh(),
            HalfFunction::Atanh => x.atanh(),
            HalfFunction::Atan2 => x.atan2(rhs[ABSOLUTE_POS]),
            HalfFunction::Powf => x.powf(rhs[ABSOLUTE_POS]),
        };
    }
}

/// The bits of a 16-bit float, ordered as its value is, so that adjacent values differ by one.
fn ordered_half_bits<F: CubeElement>(value: F) -> i32 {
    let bytes = F::as_bytes(core::slice::from_ref(&value));
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]) as i32;
    if bits & 0x8000 != 0 {
        -(bits & 0x7fff)
    } else {
        bits
    }
}

/// Transcendental functions of `f16` and `bf16` are within one ulp of the exact value rounded once
/// to the half type, as when they are evaluated in `f32`. The inputs include those where some
/// drivers' half-precision builtins are far off, such as Intel's `tanh(1e-4) = 0`.
pub fn test_half_functions_round_once<
    R: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
) {
    if core::mem::size_of::<F>() != 2 {
        return;
    }
    let half = |value: f64| <F as num_traits::NumCast>::from(value).unwrap();

    #[rustfmt::skip]
    let cases: &[(HalfFunction, &[f64], &[f64], fn(f64, f64) -> f64)] = &[
        (HalfFunction::Exp, &[-10.0, -3.3, 0.7, 10.5], &[], |x, _| x.exp()),
        (HalfFunction::Exp2, &[-12.3, -0.5, 3.7, 15.5], &[], |x, _| x.exp2()),
        (HalfFunction::Ln, &[1e-3, 0.3, 1.7, 99.0], &[], |x, _| x.ln()),
        (HalfFunction::Sin, &[-6.285, -3.0, 0.1, 6.0], &[], |x, _| x.sin()),
        (HalfFunction::Cos, &[-4.711, -1.57, 0.5, 6.2], &[], |x, _| x.cos()),
        (HalfFunction::Tan, &[-1.2, 0.3, 1.0, 1.5], &[], |x, _| x.tan()),
        (HalfFunction::Sinh, &[-5.0, 1e-3, 0.5, 3.0], &[], |x, _| x.sinh()),
        (HalfFunction::Cosh, &[-5.0, 0.25, 2.0, 9.0], &[], |x, _| x.cosh()),
        (HalfFunction::Tanh, &[1e-4, -4e-4, 2.23e-3, -1.5], &[], |x, _| x.tanh()),
        (HalfFunction::Asin, &[-0.9, 0.25, 0.5, 0.99], &[], |x, _| x.asin()),
        (HalfFunction::Acos, &[-0.9, 0.0, 0.5, 0.99], &[], |x, _| x.acos()),
        (HalfFunction::Atan, &[-20.0, -0.5, 1e-3, 3.0], &[], |x, _| x.atan()),
        (HalfFunction::Asinh, &[-10.0, 1e-3, 0.5, 100.0], &[], |x, _| x.asinh()),
        (HalfFunction::Acosh, &[1.01, 1.5, 10.0, 1000.0], &[], |x, _| x.acosh()),
        (HalfFunction::Atanh, &[-0.9, 1e-3, 0.5, 0.99], &[], |x, _| x.atanh()),
        (HalfFunction::Atan2, &[1.0, -0.5, 3.0, -2.0], &[2.0, -1.5, -0.25, 0.75], |y, x| y.atan2(x)),
        (HalfFunction::Powf, &[2.5, 0.7, 10.0, 1.5], &[3.3, 0.5, -2.2, 7.0], |x, y| x.powf(y)),
    ];

    let mut failures = Vec::new();
    for &(function, lhs, rhs, exact) in cases {
        let binary = !rhs.is_empty();
        let lhs: Vec<F> = lhs.iter().map(|&x| half(x)).collect();
        let rhs: Vec<F> = match rhs.is_empty() {
            true => lhs.clone(),
            false => rhs.iter().map(|&x| half(x)).collect(),
        };
        let expected: Vec<F> = lhs
            .iter()
            .zip(&rhs)
            .map(|(x, y)| half(exact(x.to_f64().unwrap(), y.to_f64().unwrap())))
            .collect();

        for vector_size in [1, 4] {
            let len = lhs.len();
            let output = client.empty(len * core::mem::size_of::<F>());
            unsafe {
                half_function_kernel::launch_unchecked::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d((len / vector_size) as u32),
                    vector_size,
                    BufferArg::from_raw_parts(client.create_from_slice(F::as_bytes(&lhs)), len),
                    BufferArg::from_raw_parts(client.create_from_slice(F::as_bytes(&rhs)), len),
                    BufferArg::from_raw_parts(output.clone(), len),
                    function,
                )
            };
            let actual = client.read_one_unchecked(output);
            let actual = F::from_bytes(&actual);
            // A kernel that fails to compile can read back empty, which `zip` would accept.
            assert_eq!(
                actual.len(),
                len,
                "{function:?} with vector size {vector_size}: wrong read-back length"
            );

            for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                let ulps = ordered_half_bits(a).abs_diff(ordered_half_bits(e));
                if ulps > 1 {
                    let operands = match binary {
                        true => alloc::format!("{}, {}", lhs[i], rhs[i]),
                        false => alloc::format!("{}", lhs[i]),
                    };
                    failures.push(alloc::format!(
                        "{function:?}({operands}) with vector size {vector_size} is {a}, \
                         expected {e} ({ulps} ulp off)"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_unary {
    () => {
        mod unary {
            use super::*;

            macro_rules! add_test {
                ($test_name:ident) => {
                    #[$crate::runtime_tests::test_log::test]
                    fn $test_name() {
                        let client = TestRuntime::client(&Default::default());
                        cubecl_core::runtime_tests::unary::$test_name::<TestRuntime, FloatType>(
                            client,
                        );
                    }
                };
            }

            add_test!(test_non_finite_constants);
            add_test!(test_sin);
            add_test!(test_cos);
            add_test!(test_tan);
            add_test!(test_sinh);
            add_test!(test_cosh);
            add_test!(test_tanh);
            add_test!(test_tanh_large);
            add_test!(test_exp);
            add_test!(test_exp2);
            add_test!(test_ln);
            add_test!(test_asin);
            add_test!(test_acos);
            add_test!(test_atan);
            add_test!(test_asinh);
            add_test!(test_acosh);
            add_test!(test_atanh);
            add_test!(test_degrees);
            add_test!(test_radians);
            add_test!(test_sind);
            add_test!(test_cosd);
            add_test!(test_tand);
            add_test!(test_asind);
            add_test!(test_acosd);
            add_test!(test_atand);
            add_test!(test_normalize);
            add_test!(test_magnitude);
            add_test!(test_vector_sum);
            add_test!(test_sqrt);
            add_test!(test_inverse_sqrt);
            add_test!(test_cbrt);
            add_test!(test_inverse_cbrt);
            add_test!(test_recip);
            add_test!(test_abs);
            add_test!(test_trunc);
            add_test!(test_is_nan);
            add_test!(test_is_inf);
            add_test!(test_half_functions_round_once);

            #[$crate::runtime_tests::test_log::test]
            fn test_expm1_f32() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::unary::test_expm1_f32::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_expm1_f64() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::unary::test_expm1_f64::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_expm1_f32_edges() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::unary::test_expm1_f32_edges::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_log1p_f32() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::unary::test_log1p_f32::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_log1p_f32_edges() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::unary::test_log1p_f32_edges::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_erf_f32() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::unary::test_erf_f32::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_erf_f32_edges() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::unary::test_erf_f32_edges::<TestRuntime>(client);
            }
        }
    };
}

test_unary_impl_int!(test_abs_int, I, Abs::abs, [
    {
        input_vectorization: 1,
        input: as_type![I: 3, -5, 0, -127],
        expected: as_type![I: 3, 5, 0, 127]
    },
    {
        input_vectorization: 2,
        input: as_type![I: 3, -5, 0, -127],
        expected: as_type![I: 3, 5, 0, 127]
    },
    {
        input_vectorization: 4,
        input: as_type![I: 3, -5, 0, -127],
        expected: as_type![I: 3, 5, 0, 127]
    }
]);

pub fn test_vector_sum_int<R: Runtime, I: Int + CubeElement>(client: Client) {
    #[cube(launch_unchecked)]
    fn test_function<I: Int, In: Size, Out: Size>(
        input: &[Vector<I, In>],
        output: &mut [Vector<I, Out>],
    ) {
        if ABSOLUTE_POS < input.len() {
            output[ABSOLUTE_POS] = Vector::cast_from(input[ABSOLUTE_POS].vector_sum());
        }
    }

    // vec1: identity
    {
        let input = as_type![I: 3, -5, 7, -2];
        let output_handle = client.empty(input.len() * core::mem::size_of::<I>());
        let input_handle = client.create_from_slice(I::as_bytes(input));

        unsafe {
            test_function::launch_unchecked::<I>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(input.len() as u32),
                1usize,
                1usize,
                BufferArg::from_raw_parts(input_handle, input.len()),
                BufferArg::from_raw_parts(output_handle.clone(), input.len()),
            )
        };

        let actual = client.read_one_unchecked(output_handle);
        let actual = I::from_bytes(&actual);
        assert_eq!(actual, as_type![I: 3, -5, 7, -2]);
    }

    // vec2: sum pairs
    {
        let input = as_type![I: 1, 3, 2, 5];
        let output_handle = client.empty(2 * core::mem::size_of::<I>());
        let input_handle = client.create_from_slice(I::as_bytes(input));

        unsafe {
            test_function::launch_unchecked::<I>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(2),
                2usize,
                1usize,
                BufferArg::from_raw_parts(input_handle, input.len()),
                BufferArg::from_raw_parts(output_handle.clone(), 2),
            )
        };

        let actual = client.read_one_unchecked(output_handle);
        let actual = I::from_bytes(&actual);
        assert_eq!(actual, as_type![I: 4, 7]);
    }

    // vec4: sum all 4
    {
        let input = as_type![I: 1, 2, 3, 4];
        let output_handle = client.empty(core::mem::size_of::<I>());
        let input_handle = client.create_from_slice(I::as_bytes(input));

        unsafe {
            test_function::launch_unchecked::<I>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                4usize,
                1usize,
                BufferArg::from_raw_parts(input_handle, input.len()),
                BufferArg::from_raw_parts(output_handle.clone(), 1),
            )
        };

        let actual = client.read_one_unchecked(output_handle);
        let actual = I::from_bytes(&actual);
        assert_eq!(actual, as_type![I: 10]);
    }
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_unary_int {
    () => {
        mod unary_int {
            use super::*;

            macro_rules! add_test {
                ($test_name:ident) => {
                    #[$crate::runtime_tests::test_log::test]
                    fn $test_name() {
                        let client = TestRuntime::client(&Default::default());
                        cubecl_core::runtime_tests::unary::$test_name::<TestRuntime, IntType>(
                            client,
                        );
                    }
                };
            }

            add_test!(test_abs_int);
            add_test!(test_vector_sum_int);
            add_test!(test_count_ones);
            add_test!(test_reverse_bits);
            add_test!(test_leading_zeros);
            add_test!(test_trailing_zeros);
            add_test!(test_find_first_set);
        }
    };
}
