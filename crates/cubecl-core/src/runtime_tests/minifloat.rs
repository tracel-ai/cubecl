use alloc::{vec, vec::Vec};
use cubecl_runtime::{runtime::Runtime, server::Handle};
use std::println;

use crate::{self as cubecl, as_type};
use cubecl::prelude::*;
use cubecl_common::{e2m1x2, e2m3, e3m2, e4m3, e5m2, ue8m0};
use cubecl_ir::EnumSet;
use cubecl_ir::features::TypeUsage;

#[cube(launch_unchecked)]
pub fn kernel_fp8<F: Float, N: Size>(input: &mut [Vector<F, N>], out: &mut [Vector<u8, N>]) {
    if ABSOLUTE_POS == 0 {
        let value = input[0];

        out[0] = Vector::reinterpret(Vector::<e4m3, N>::cast_from(value));
        out[1] = Vector::reinterpret(Vector::<e5m2, N>::cast_from(value));
        input[0] = Vector::cast_from(Vector::<e4m3, N>::reinterpret(out[0]));
    }
}

#[cube(launch_unchecked)]
pub fn kernel_fp6<F: Float, N: Size>(input: &mut [Vector<F, N>], out: &mut [Vector<u8, N>]) {
    if ABSOLUTE_POS == 0 {
        let value = input[0];

        out[0] = Vector::reinterpret(Vector::<e2m3, N>::cast_from(value));
        out[1] = Vector::reinterpret(Vector::<e3m2, N>::cast_from(value));
        input[0] = Vector::cast_from(Vector::<e2m3, N>::reinterpret(out[0]));
    }
}

#[cube(launch_unchecked)]
pub fn kernel_fp4<F: Float, N: Size, N2: Size>(
    input: &mut [Vector<F, N>],
    out: &mut [Vector<u8, N2>],
) {
    if ABSOLUTE_POS == 0 {
        let value = input[0];

        out[0] = Vector::reinterpret(Vector::<e2m1x2, N2>::cast_from(value));
        input[0] = Vector::cast_from(Vector::<e2m1x2, N2>::reinterpret(out[0]));
    }
}

#[cube(launch_unchecked)]
pub fn kernel_scale<N: Size>(input: &mut [Vector<f32, N>], out: &mut [Vector<ue8m0, N>]) {
    if ABSOLUTE_POS == 0 {
        let value = input[0];

        out[0] = Vector::<ue8m0, N>::cast_from(value);
        input[0] = Vector::cast_from(out[0]);
    }
}

#[allow(clippy::unusual_byte_groupings, reason = "Split by float components")]
pub fn test_fp8<R: Runtime, F: Float + CubeElement>(client: Client, vector_size: VectorSize) {
    let byte_buffers = u8::supported_uses(&client).contains(TypeUsage::Buffer);
    if !e4m3::supported_uses(&client).contains(TypeUsage::Conversion) || !byte_buffers {
        println!("Unsupported, skipping");
        return;
    }

    let data = as_type![F: -2.1, 1.8, 0.4, 1.2];
    let num_out = vector_size;
    let handle1 = client.create_from_slice(F::as_bytes(&data[..num_out]));
    let handle2 = client.empty(2 * num_out * size_of::<u8>());

    unsafe {
        kernel_fp8::launch_unchecked::<F>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            vector_size,
            BufferArg::from_raw_parts(handle1.clone(), num_out),
            BufferArg::from_raw_parts(handle2.clone(), 2 * num_out),
        )
    };

    let actual = client.read_one_unchecked(handle2);
    let actual = u8::from_bytes(&actual);
    let expect_0: Vec<u8> = vec![0b1_1000_000, 0b0_0111_110, 0b0_0101_101, 0b0_0111_010];
    let expect_1: Vec<u8> = vec![0b1_10000_00, 0b0_01111_11, 0b0_01101_10, 0b0_01111_01];
    let mut expected = expect_0[..num_out].to_vec();
    expected.extend(expect_1[..num_out].iter().copied());

    // TODO: Eventually add approx comparison that can deal with arbitrary floats. Manually
    // double check for now
    let actual_2 = client.read_one_unchecked(handle1);
    let actual_2 = F::from_bytes(&actual_2);
    println!("actual_2: {actual_2:?}");

    // Data rounded to the nearest e4m3 value
    let expected_data = as_type![F: -2.0, 1.75, 0.40625, 1.25];

    assert_eq!(actual, &expected);
    assert_eq!(&actual_2[..num_out], &expected_data[..num_out]);
}

#[allow(clippy::unusual_byte_groupings, reason = "Split by float components")]
pub fn test_fp6<R: Runtime, F: Float + CubeElement>(client: Client, vector_size: VectorSize) {
    if !e2m3::supported_uses(&client).contains(TypeUsage::Conversion) {
        println!("Unsupported, skipping");
        return;
    }

    let data = as_type![F: -2.1, 1.8, 0.4, 1.2];
    let num_out = vector_size;
    let handle1 = client.create_from_slice(F::as_bytes(&data[..num_out]));
    let handle2 = client.empty(2 * num_out * size_of::<u8>());

    unsafe {
        kernel_fp6::launch_unchecked::<F>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            vector_size,
            BufferArg::from_raw_parts(handle1.clone(), num_out),
            BufferArg::from_raw_parts(handle2.clone(), 2 * num_out),
        )
    };

    let actual = client.read_one_unchecked(handle2);
    let actual = u8::from_bytes(&actual);
    let expect_0: Vec<u8> = vec![0b1_10_000, 0b0_01_110, 0b0_00_011, 0b0_01_010];
    let expect_1: Vec<u8> = vec![0b1_100_00, 0b0_011_11, 0b0_001_10, 0b0_011_01];
    let mut expected = expect_0[..num_out].to_vec();
    expected.extend(expect_1[..num_out].iter().copied());

    // TODO: Eventually add approx comparison that can deal with arbitrary floats. Manually
    // double check for now
    let actual_2 = client.read_one_unchecked(handle1);
    let actual_2 = F::from_bytes(&actual_2);
    println!("actual_2: {actual_2:?}");

    // Data rounded to the nearest e2m3 value
    let expected_data = as_type![F: -2.0, 1.75, 0.375, 1.25];

    assert_eq!(actual, &expected);
    assert_eq!(&actual_2[..num_out], &expected_data[..num_out]);
}

#[allow(clippy::unusual_byte_groupings, reason = "Split by float components")]
pub fn test_fp4<R: Runtime, F: Float + CubeElement>(client: Client, vector_size: VectorSize) {
    if !e2m1x2::supported_uses(&client).contains(TypeUsage::Conversion) {
        println!("Unsupported, skipping");
        return;
    }

    let data = as_type![F: -2.1, 1.8, 0.4, 1.2];
    let num_out = vector_size;
    let handle1 = client.create_from_slice(F::as_bytes(&data[..num_out]));
    let handle2 = client.empty(num_out / 2 * size_of::<u8>());

    unsafe {
        kernel_fp4::launch_unchecked::<F>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            vector_size,
            vector_size / 2,
            BufferArg::from_raw_parts(handle1.clone(), num_out),
            BufferArg::from_raw_parts(handle2.clone(), num_out / 2),
        )
    };

    let actual = client.read_one_unchecked(handle2);
    let actual = u8::from_bytes(&actual);
    // LITTLE ENDIAN FOR PACKED VALUES
    let expect_0: Vec<u8> = vec![0b0_10_0__1_10_0, 0b0_01_0__0_00_1];
    let expected = expect_0[..num_out / 2].to_vec();

    let actual_2 = client.read_one_unchecked(handle1);
    let actual_2 = F::from_bytes(&actual_2);
    println!("actual_2: {actual_2:?}");

    // Data rounded to the nearest e2m1 value
    let expected_data = as_type![F: -2.0, 2.0, 0.5, 1.0];

    assert_eq!(actual, &expected);
    assert_eq!(&actual_2[..num_out], &expected_data[..num_out]);
}

fn fp8_supported(client: &Client) -> bool {
    let usable = |uses: EnumSet<TypeUsage>| uses.contains(TypeUsage::Conversion);
    usable(e4m3::supported_uses(client)) && usable(e5m2::supported_uses(client))
}

/// Whether kernels convert to `F` and write it to a buffer.
fn fp8_decodes_to<F: Float>(client: &Client) -> bool {
    F::supported_uses(client).is_superset(TypeUsage::Conversion | TypeUsage::Buffer)
}

macro_rules! assert_encoded {
    ($fmt:ident, $actual:expr, $value:expr) => {{
        let actual = $actual;
        let value: f32 = $value;
        if value.is_nan() {
            assert!(
                $fmt::from_bits(actual).is_nan(),
                "{} of NaN: {actual:#04x}",
                stringify!($fmt)
            );
        } else {
            assert_eq!(
                actual,
                $fmt::from_f32(value).to_bits(),
                "{} of {value:e} ({:#010x})",
                stringify!($fmt),
                value.to_bits()
            );
        }
    }};
}

/// Each fp8 test is the same test once per format, so both the kernels and the bodies are
/// generated. The format stays a concrete type: `e4m3` and `e5m2` are `Scalar + CubePrimitive`,
/// not `Float`, so there is no bound to be generic over.
///
/// The fp8 bytes travel in `u32` words so that the same kernels run on backends with no 8-bit
/// buffers: `W` words hold `N = 4 W` lanes.
macro_rules! fp8_format_tests {
    ($fmt:ident, $module:ident) => {
        pub mod $module {
            use super::*;

            #[cube(launch_unchecked)]
            pub fn kernel_decode<F: Float, W: Size, N: Size>(
                input: &[Vector<u32, W>],
                out: &mut [Vector<F, N>],
            ) {
                if ABSOLUTE_POS < input.len() {
                    out[ABSOLUTE_POS] =
                        Vector::cast_from(Vector::<$fmt, N>::reinterpret(input[ABSOLUTE_POS]));
                }
            }

            /// The codes taken out of their words a byte each, for a vector of any width.
            #[cube(launch_unchecked)]
            pub fn kernel_decode_bytes<F: Float, N: Size>(words: &[u32], out: &mut [F]) {
                let first = ABSOLUTE_POS * N::value();
                if first < out.len() {
                    let mut bytes = Vector::<u8, N>::empty();
                    #[unroll]
                    for lane in 0..N::value() {
                        let code = first + lane;
                        let word = words[(code / LANES_PER_WORD) % words.len()];
                        let shift = (code % LANES_PER_WORD) as u32 * u8::BITS;
                        bytes.insert(lane, u8::cast_from((word >> shift) & 0xFF));
                    }
                    let values = Vector::<F, N>::cast_from(Vector::<$fmt, N>::reinterpret(bytes));
                    #[unroll]
                    for lane in 0..N::value() {
                        out[first + lane] = values.extract(lane);
                    }
                }
            }

            #[cube(launch_unchecked)]
            pub fn kernel_encode<N: Size, W: Size>(
                input: &[Vector<f32, N>],
                out: &mut [Vector<u32, W>],
            ) {
                if ABSOLUTE_POS < input.len() {
                    out[ABSOLUTE_POS] =
                        Vector::reinterpret(Vector::<$fmt, N>::cast_from(input[ABSOLUTE_POS]));
                }
            }

            /// The input is derived from the position rather than read, so sweeping every
            /// `f32` uploads no operands at all.
            #[cube(launch_unchecked)]
            pub fn kernel_sweep(base: u32, out: &mut [u32]) {
                if ABSOLUTE_POS < out.len() {
                    let first = base + ABSOLUTE_POS as u32 * LANES_PER_WORD as u32;
                    let mut values = Vector::<f32, Const<LANES_PER_WORD>>::empty();
                    #[unroll]
                    for lane in 0..LANES_PER_WORD {
                        values.insert(lane, f32::reinterpret(first + comptime![lane as u32]));
                    }
                    out[ABSOLUTE_POS] =
                        u32::reinterpret(Vector::<$fmt, Const<LANES_PER_WORD>>::cast_from(values));
                }
            }

            /// Bool casts are the backends' own, so they must meet the polyfill half way: a
            /// `true` encodes as the format's one, and only a zero decodes to `false`.
            #[cube(launch_unchecked)]
            pub fn kernel_bool(
                flags: &[Vector<u32, Const<LANES_PER_WORD>>],
                codes: &[u32],
                encoded: &mut [u32],
                decoded: &mut [Vector<u32, Const<LANES_PER_WORD>>],
            ) {
                if ABSOLUTE_POS < flags.len() {
                    let flags =
                        Vector::<bool, Const<LANES_PER_WORD>>::cast_from(flags[ABSOLUTE_POS]);
                    encoded[ABSOLUTE_POS] =
                        u32::reinterpret(Vector::<$fmt, Const<LANES_PER_WORD>>::cast_from(flags));
                    let fp8 =
                        Vector::<$fmt, Const<LANES_PER_WORD>>::reinterpret(codes[ABSOLUTE_POS]);
                    decoded[ABSOLUTE_POS] =
                        Vector::cast_from(Vector::<bool, Const<LANES_PER_WORD>>::cast_from(fp8));
                }
            }

            /// fp8 has no comparison instruction on any backend, so equality reads the bits.
            /// Comparing every code against `+0.0` is where that parts from a float compare:
            /// `-0.0` is a different code, so it answers `false` where a float says `true`.
            /// Comparing every code against itself covers the other side, NaN, which answers
            /// `true` where a float says `false`.
            ///
            /// `mirror` carries the same bytes as `codes` so that comparing a code with itself
            /// survives to the backend: reading one buffer twice folds away before then.
            #[cube(launch_unchecked)]
            pub fn kernel_equal(
                codes: &[u32],
                mirror: &[u32],
                self_eq: &mut [Vector<u32, Const<LANES_PER_WORD>>],
                zero_eq: &mut [Vector<u32, Const<LANES_PER_WORD>>],
            ) {
                if ABSOLUTE_POS < codes.len() {
                    let lhs =
                        Vector::<$fmt, Const<LANES_PER_WORD>>::reinterpret(codes[ABSOLUTE_POS]);
                    let rhs =
                        Vector::<$fmt, Const<LANES_PER_WORD>>::reinterpret(mirror[ABSOLUTE_POS]);
                    let zero = Vector::<$fmt, Const<LANES_PER_WORD>>::reinterpret(0u32);

                    self_eq[ABSOLUTE_POS] = Vector::cast_from(lhs.equal(&rhs));
                    zero_eq[ABSOLUTE_POS] = Vector::cast_from(lhs.equal(&zero));
                }
            }

            pub fn equality<R: Runtime>(client: Client) {
                if !fp8_supported(&client) {
                    println!("Unsupported, skipping");
                    return;
                }

                let codes: Vec<u8> = (0..=u8::MAX).collect();
                let words = codes.len() / LANES_PER_WORD;

                let codes_buffer = client.create_from_slice(&codes);
                let mirror_buffer = client.create_from_slice(&codes);
                let self_eq = client.empty(codes.len() * size_of::<u32>());
                let zero_eq = client.empty(codes.len() * size_of::<u32>());

                unsafe {
                    kernel_equal::launch_unchecked(
                        &client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(words as u32),
                        BufferArg::from_raw_parts(codes_buffer, words),
                        BufferArg::from_raw_parts(mirror_buffer, words),
                        BufferArg::from_raw_parts(self_eq.clone(), codes.len()),
                        BufferArg::from_raw_parts(zero_eq.clone(), codes.len()),
                    )
                };

                let actual = client.read_one_unchecked(self_eq);
                assert_eq!(
                    actual.len() / size_of::<u32>(),
                    codes.len(),
                    "a failed launch reads back nothing"
                );
                for (code, actual) in codes.iter().zip(u32::from_bytes(&actual)) {
                    assert_eq!(
                        *actual,
                        1,
                        "{} {code:#04x} equals itself on the bits, NaN included",
                        stringify!($fmt)
                    );
                }

                let actual = client.read_one_unchecked(zero_eq);
                assert_eq!(
                    actual.len() / size_of::<u32>(),
                    codes.len(),
                    "a failed launch reads back nothing"
                );
                for (code, actual) in codes.iter().zip(u32::from_bytes(&actual)) {
                    assert_eq!(
                        *actual,
                        (*code == 0) as u32,
                        "{} {code:#04x} against +0.0 on the bits",
                        stringify!($fmt)
                    );
                }
            }

            pub fn bool_casts<R: Runtime>(client: Client) {
                if !fp8_supported(&client) {
                    println!("Unsupported, skipping");
                    return;
                }

                let codes: Vec<u8> = (0..=u8::MAX).collect();
                // Only 0 and 1: the CPU truncates an integer to its low bit on the way to bool.
                let flags: Vec<u32> = (0..codes.len() as u32).map(|i| i % 2).collect();
                let words = codes.len() / LANES_PER_WORD;

                let flags_buffer = client.create_from_slice(u32::as_bytes(&flags));
                let codes_buffer = client.create_from_slice(&codes);
                let encoded = client.empty(codes.len());
                let decoded = client.empty(codes.len() * size_of::<u32>());

                unsafe {
                    kernel_bool::launch_unchecked(
                        &client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(words as u32),
                        BufferArg::from_raw_parts(flags_buffer, codes.len()),
                        BufferArg::from_raw_parts(codes_buffer, words),
                        BufferArg::from_raw_parts(encoded.clone(), words),
                        BufferArg::from_raw_parts(decoded.clone(), codes.len()),
                    )
                };

                let one = $fmt::from_f32(1.0).to_bits();
                let expected: Vec<u8> = flags
                    .iter()
                    .map(|&flag| if flag != 0 { one } else { 0 })
                    .collect();
                let actual = client.read_one_unchecked(encoded);
                assert_eq!(
                    actual.len(),
                    expected.len(),
                    "a failed launch reads back nothing"
                );
                assert_eq!(
                    u8::from_bytes(&actual),
                    &expected,
                    "bool to {}",
                    stringify!($fmt)
                );

                let actual = client.read_one_unchecked(decoded);
                assert_eq!(
                    actual.len() / size_of::<u32>(),
                    codes.len(),
                    "a failed launch reads back nothing"
                );
                for (code, actual) in codes.iter().zip(u32::from_bytes(&actual)) {
                    let value = $fmt::from_bits(*code).to_f32();
                    // NaN to bool is backend-defined: an unordered compare says true, an
                    // ordered one false, and both spellings are in use.
                    if value.is_nan() {
                        continue;
                    }
                    assert_eq!(
                        *actual,
                        (value != 0.0) as u32,
                        "{} {code:#04x} to bool",
                        stringify!($fmt)
                    );
                }
            }

            pub fn decode_exhaustive<R: Runtime, F: Float + CubeElement>(
                client: Client,
                lanes: VectorSize,
            ) {
                if !fp8_supported(&client) || !fp8_decodes_to::<F>(&client) {
                    println!("Unsupported, skipping");
                    return;
                }

                let codes: Vec<u8> = (0..=u8::MAX).collect();
                let words = codes.len() / LANES_PER_WORD;
                let input = client.create_from_slice(&codes);
                let out = client.empty(codes.len() * size_of::<F>());
                let vectors = codes.len() / lanes;

                unsafe {
                    kernel_decode::launch_unchecked::<F>(
                        &client,
                        CubeCount::Static(vectors.div_ceil(32) as u32, 1, 1),
                        CubeDim::new_1d(32),
                        lanes / LANES_PER_WORD,
                        lanes,
                        BufferArg::from_raw_parts(input, words),
                        BufferArg::from_raw_parts(out.clone(), codes.len()),
                    )
                };

                assert_decoded::<F>(client, out, codes.len());
            }

            /// [`decode_exhaustive`] for a vector no whole number of words holds.
            pub fn decode_bytes_exhaustive<R: Runtime, F: Float + CubeElement>(
                client: Client,
                lanes: VectorSize,
            ) {
                let bytes = u8::supported_uses(&client).contains(TypeUsage::Conversion);
                if !bytes || !fp8_supported(&client) || !fp8_decodes_to::<F>(&client) {
                    println!("Unsupported, skipping");
                    return;
                }

                let codes: Vec<u8> = (0..=u8::MAX).collect();
                let words = codes.len() / LANES_PER_WORD;
                let input = client.create_from_slice(&codes);
                let vectors = codes.len().div_ceil(lanes);
                let values = vectors * lanes;
                let out = client.empty(values * size_of::<F>());

                unsafe {
                    kernel_decode_bytes::launch_unchecked::<F>(
                        &client,
                        CubeCount::Static(vectors.div_ceil(32) as u32, 1, 1),
                        CubeDim::new_1d(32),
                        lanes,
                        BufferArg::from_raw_parts(input, words),
                        BufferArg::from_raw_parts(out.clone(), values),
                    )
                };

                assert_decoded::<F>(client, out, values);
            }

            /// `values` holds what each code decoded to in order, the codes starting over past
            /// the last.
            fn assert_decoded<F: Float + CubeElement>(
                client: Client,
                values: Handle,
                count: usize,
            ) {
                let actual = client.read_one_unchecked(values);
                let actual = F::from_bytes(&actual);
                assert_eq!(actual.len(), count, "a failed launch reads back nothing");
                for (code, actual) in (0..=u8::MAX).cycle().zip(actual) {
                    assert_same_float(
                        actual.to_f32().expect("a float should convert to f32"),
                        $fmt::from_bits(code).to_f32(),
                        stringify!($fmt),
                        code as u32,
                    );
                }
            }

            pub fn encode_exhaustive<R: Runtime>(client: Client, lanes: VectorSize) {
                if !fp8_supported(&client) {
                    println!("Unsupported, skipping");
                    return;
                }

                let values = fp8_encode_inputs(lanes);
                let words = values.len() / LANES_PER_WORD;

                let input = client.create_from_slice(f32::as_bytes(&values));
                let out = client.empty(values.len());
                let vectors = values.len() / lanes;

                unsafe {
                    kernel_encode::launch_unchecked(
                        &client,
                        CubeCount::Static(vectors.div_ceil(64) as u32, 1, 1),
                        CubeDim::new_1d(64),
                        lanes,
                        lanes / LANES_PER_WORD,
                        BufferArg::from_raw_parts(input, values.len()),
                        BufferArg::from_raw_parts(out.clone(), words),
                    )
                };

                let actual = client.read_one_unchecked(out);
                assert_eq!(
                    actual.len(),
                    values.len(),
                    "a failed launch reads back nothing"
                );
                for (value, actual) in values.iter().zip(u8::from_bytes(&actual)) {
                    assert_encoded!($fmt, *actual, *value);
                }
            }

            /// Every `f32` bit pattern, in chunks, against the host codec. Slow by
            /// construction, so it is `#[ignore]`d rather than gated: an ignored test still
            /// compiles, so it cannot rot unnoticed.
            pub fn encode_sweep<R: Runtime>(client: Client) {
                if !fp8_supported(&client) {
                    println!("Unsupported, skipping");
                    return;
                }

                // Sized so the cube count stays under the 65535 per dimension every backend
                // allows.
                const CUBE_DIM: usize = 256;
                const CHUNK: usize = 1 << 22;
                const WORDS: usize = CHUNK / LANES_PER_WORD;
                let out = client.empty(CHUNK);

                for base in (0..=(u32::MAX as u64)).step_by(CHUNK) {
                    let base = base as u32;
                    unsafe {
                        kernel_sweep::launch_unchecked(
                            &client,
                            CubeCount::Static((WORDS / CUBE_DIM) as u32, 1, 1),
                            CubeDim::new_1d(CUBE_DIM as u32),
                            base,
                            BufferArg::from_raw_parts(out.clone(), WORDS),
                        )
                    };

                    let actual = client.read_one_unchecked(out.clone());
                    assert_eq!(actual.len(), CHUNK, "a failed launch reads back nothing");
                    for (offset, actual) in u8::from_bytes(&actual).iter().enumerate() {
                        assert_encoded!($fmt, *actual, f32::from_bits(base + offset as u32));
                    }
                }
            }
        }
    };
}

fp8_format_tests!(e4m3, fp8_e4m3);
fp8_format_tests!(e5m2, fp8_e5m2);

/// Every code of both formats, to `f32` and to `bf16`, three lanes at a time.
pub fn fp8_decode_three_lanes<R: Runtime>(client: Client) {
    fp8_e4m3::decode_bytes_exhaustive::<R, f32>(client.clone(), 3);
    fp8_e4m3::decode_bytes_exhaustive::<R, half::bf16>(client.clone(), 3);
    fp8_e5m2::decode_bytes_exhaustive::<R, f32>(client.clone(), 3);
    fp8_e5m2::decode_bytes_exhaustive::<R, half::bf16>(client, 3);
}

/// fp8 bytes travel in `u32` words so that backends without 8-bit buffers run the same tests.
const LANES_PER_WORD: usize = (u32::BITS / u8::BITS) as usize;

/// Every `f16`, so each exponent and every mantissa tie an `f16` can name is covered, plus the
/// boundaries only an `f32` can express. Padded to the vector size the kernel launches at.
fn fp8_encode_inputs(vector_size: VectorSize) -> Vec<f32> {
    let mut values: Vec<f32> = (0..=u16::MAX)
        .map(|bits| half::f16::from_bits(bits).to_f32())
        .collect();
    values.extend(fp8_encode_edges());
    values.resize(values.len().next_multiple_of(vector_size), 0.0);
    values
}

/// Where rounding decisions actually happen, which is nowhere near uniformly spread. Per format:
/// the largest finite value, the tie above it that decides saturation, and the step past it; the
/// smallest normal and the subnormal step, walked at the exact, half, quarter and three-quarter
/// points so round-to-nearest-even is forced both ways; the subnormal-to-normal boundary from
/// either side; and mantissa ties at several exponents together with their neighbouring ULPs.
fn fp8_encode_edges() -> Vec<f32> {
    let mut edges = vec![
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        448.0,
        -448.0,
        464.0,
        480.0,
        57344.0,
        -57344.0,
        61440.0,
        65536.0,
    ];
    for (min_normal, step) in [(1.0 / 64.0, 1.0 / 512.0), (1.0 / 16384.0, 1.0 / 65536.0)] {
        for k in 0..8 {
            let below = k as f32 * step;
            edges.extend([
                below,
                below + step / 2.0,
                below + step / 4.0,
                below + step * 3.0 / 4.0,
            ]);
        }
        edges.extend([
            step / 2.0,
            step / 4.0,
            min_normal,
            min_normal * 0.999,
            min_normal * 1.001,
        ]);
    }
    for value in [1.0f32, 1.5, 3.0, 100.0, 1000.0] {
        for step in [1.0 / 8.0, 1.0 / 4.0] {
            let half = value * step / 2.0;
            edges.extend([value + half, value + half * 3.0, value - half]);
            edges.extend([
                f32::from_bits((value + half).to_bits() + 1),
                f32::from_bits((value + half).to_bits() - 1),
            ]);
        }
    }
    let negatives: Vec<f32> = edges.iter().map(|value| -value).collect();
    edges.extend(negatives);
    edges
}

fn assert_same_float(actual: f32, expected: f32, format: &str, bits: u32) {
    if expected.is_nan() {
        assert!(
            actual.is_nan(),
            "{format} {bits:#04x}: expected NaN, got {actual:e}"
        );
    } else {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{format} {bits:#04x}: expected {expected:e}, got {actual:e}"
        );
    }
}

pub fn test_scale<R: Runtime>(client: Client, vector_size: VectorSize) {
    // The same pair of questions [`test_fp8`] asks, and for the same reason: this kernel writes a
    // buffer of the fp8 type itself, at vector sizes below a word. A backend that converts fp8 but
    // packs it four lanes to a `u32` — WGSL — can do the conversion and has no such binding, so
    // conversion support alone does not mean this launch compiles. The word-packed codec tests in
    // [`fp8_ue8m0`] cover those backends instead.
    let byte_buffers = u8::supported_uses(&client).contains(TypeUsage::Buffer);
    if !ue8m0::supported_uses(&client).contains(TypeUsage::Conversion) || !byte_buffers {
        println!("Unsupported, skipping");
        return;
    }

    let data = [2.0, 1024.0, 57312.0, f32::from_bits(0x7F000000)];
    let num_out = vector_size;
    let handle1 = client.create_from_slice(f32::as_bytes(&data[..num_out]));
    let handle2 = client.empty(num_out * size_of::<u8>());

    unsafe {
        kernel_scale::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            vector_size,
            BufferArg::from_raw_parts(handle1.clone(), num_out),
            BufferArg::from_raw_parts(handle2.clone(), num_out),
        )
    };

    let actual = client.read_one_unchecked(handle2);
    let actual = u8::from_bytes(&actual);
    let expect: Vec<u8> = vec![0b1000_0000, 0b1000_1001, 0b1000_1111, 0b1111_1110];

    // TODO: Eventually add approx comparison that can deal with arbitrary floats. Manually
    // double check for now
    let actual_2 = client.read_one_unchecked(handle1);
    let actual_2 = f32::from_bytes(&actual_2);
    println!("actual_2: {actual_2:?}");

    assert_eq!(actual, &expect[..num_out]);
    //assert_eq!(&actual_2[..num_out], &data[..num_out]);
}

/// The `ue8m0` codec over its whole domain, against the host type.
///
/// Not folded into the macro that generates the `e4m3` and `e5m2` modules: its bool and equality
/// kernels ask questions `ue8m0` has no answer for — it carries no zero to compare against and no
/// sign to lose — but the two conversion directions are the same test, and this is the format
/// whose codec is software on every backend but CUDA. [`test_scale`] pins four values through a `ue8m0` buffer; these run the
/// domain, and they travel in `u32` words like the other fp8 tests so a backend with no 8-bit
/// buffer still reaches them.
/// `e2m1x2` decodes every byte to the two values the host type names, bit for bit, at every
/// vector width: a width under a word decodes byte by byte, a whole word four codes apart.
pub mod fp4_e2m1x2 {
    use super::*;
    use cubecl_common::e2m1;

    #[cube(launch_unchecked)]
    fn kernel_decode<N2: Size, N: Size>(input: &[Vector<e2m1x2, N2>], out: &mut [Vector<f32, N>]) {
        if ABSOLUTE_POS < input.len() {
            out[ABSOLUTE_POS] = Vector::cast_from(input[ABSOLUTE_POS]);
        }
    }

    pub fn decode_exhaustive<R: Runtime>(client: Client, bytes_per_vector: VectorSize) {
        let uses = e2m1x2::supported_uses(&client);
        if !uses.contains(TypeUsage::Conversion) || !uses.contains(TypeUsage::Buffer) {
            println!("Unsupported, skipping");
            return;
        }

        let bytes: Vec<u8> = (0..=u8::MAX).collect();
        let input = client.create_from_slice(&bytes);
        let out = client.empty(2 * bytes.len() * size_of::<f32>());
        let vectors = bytes.len() / bytes_per_vector;

        unsafe {
            kernel_decode::launch_unchecked(
                &client,
                CubeCount::Static(vectors.div_ceil(32) as u32, 1, 1),
                CubeDim::new_1d(32),
                bytes_per_vector,
                2 * bytes_per_vector,
                BufferArg::from_raw_parts(input, bytes.len()),
                BufferArg::from_raw_parts(out.clone(), 2 * bytes.len()),
            )
        };

        let actual = client.read_one_unchecked(out);
        let actual = f32::from_bytes(&actual);
        assert_eq!(
            actual.len(),
            2 * bytes.len(),
            "a failed launch reads back nothing"
        );
        for (&byte, pair) in bytes.iter().zip(actual.chunks(2)) {
            let low = e2m1::from_bits(byte & 0xF).to_f32();
            let high = e2m1::from_bits(byte >> 4).to_f32();
            assert_same_float(pair[0], low, "e2m1x2 low", byte as u32);
            assert_same_float(pair[1], high, "e2m1x2 high", byte as u32);
        }
    }

    /// Every code in every position of a word placed consecutively by byte permutes is the
    /// value the codes are placed as in pairs four apart: the code's value
    /// [`E2M1_F16_LIFT`](crate::post_processing::fp4::E2M1_F16_LIFT) short, in the code's own lane.
    pub fn consecutive_placement_matches_paired<R: Runtime>(client: Client) {
        use crate::post_processing::fp4::{E2M1_F16_LIFT, e2m1_words_to_f16_consecutive};
        let uses = client.features().type_usage(half::f16::elem_type_native());
        if !uses.contains(TypeUsage::Conversion) || !uses.contains(TypeUsage::Buffer) {
            println!("Unsupported, skipping");
            return;
        }
        // Each code in every position, then every code in a position of its own.
        let words = (0..16u32)
            .map(|code| code * 0x1111_1111)
            .chain([0x7654_3210, 0xFEDC_BA98]);
        for word in words {
            let placed = e2m1_words_to_f16_consecutive::harness::<R, Const<1>, Const<8>>(&[word]);
            for (lane, value) in placed.iter().enumerate() {
                let code = ((word >> (4 * lane)) & 0xF) as u8;
                let expected = e2m1::from_bits(code).to_f32() / E2M1_F16_LIFT as f32;
                assert_same_float(value.to_f32(), expected, "e2m1 placed", word);
            }
        }
    }
}

pub mod fp8_ue8m0 {
    use super::*;

    #[cube(launch_unchecked)]
    pub fn kernel_decode<F: Float, W: Size, N: Size>(
        input: &[Vector<u32, W>],
        out: &mut [Vector<F, N>],
    ) {
        if ABSOLUTE_POS < input.len() {
            out[ABSOLUTE_POS] =
                Vector::cast_from(Vector::<ue8m0, N>::reinterpret(input[ABSOLUTE_POS]));
        }
    }

    #[cube(launch_unchecked)]
    pub fn kernel_encode<N: Size, W: Size>(input: &[Vector<f32, N>], out: &mut [Vector<u32, W>]) {
        if ABSOLUTE_POS < input.len() {
            out[ABSOLUTE_POS] =
                Vector::reinterpret(Vector::<ue8m0, N>::cast_from(input[ABSOLUTE_POS]));
        }
    }

    fn supported(client: &Client) -> bool {
        ue8m0::supported_uses(client).contains(TypeUsage::Conversion)
    }

    /// Every one of the 256 codes, to `f32` and to `bf16`, the two floats with the exponents of
    /// them all.
    pub fn decode_exhaustive<R: Runtime>(client: Client, lanes: VectorSize) {
        decode_exhaustive_to::<f32>(client.clone(), lanes);
        decode_exhaustive_to::<half::bf16>(client, lanes);
    }

    /// Codes 1..=254 are the powers of two from 2^-126 to 2^127, all normal in `f32` and in the
    /// `bf16` a backend may convert through, so they are pinned exactly. So is 255, the format's
    /// NaN. Code 0 is 2^-127, which is subnormal in both, so it is only asked not to land on a
    /// *different* exponent — the failure a wrong shift or a missing special case produces.
    fn decode_exhaustive_to<F: Float + CubeElement>(client: Client, lanes: VectorSize) {
        if !supported(&client) || !fp8_decodes_to::<F>(&client) {
            println!("Unsupported, skipping");
            return;
        }

        let bytes: Vec<u8> = (0..=u8::MAX).collect();
        let words = bytes.len() / LANES_PER_WORD;
        let input = client.create_from_slice(&bytes);
        let out = client.empty(bytes.len() * size_of::<F>());
        let vectors = bytes.len() / lanes;

        unsafe {
            kernel_decode::launch_unchecked::<F>(
                &client,
                CubeCount::Static(vectors.div_ceil(32) as u32, 1, 1),
                CubeDim::new_1d(32),
                lanes / LANES_PER_WORD,
                lanes,
                BufferArg::from_raw_parts(input, words),
                BufferArg::from_raw_parts(out.clone(), bytes.len()),
            )
        };

        let actual = client.read_one_unchecked(out);
        let actual = F::from_bytes(&actual);
        assert_eq!(
            actual.len(),
            bytes.len(),
            "a failed launch reads back nothing"
        );
        for (bits, actual) in bytes.iter().zip(actual) {
            let actual = actual.to_f32().expect("a float should convert to f32");
            let expected = ue8m0::from_bits(*bits).to_f32();
            if *bits == 0 {
                assert!(
                    actual == expected || actual == 0.0,
                    "ue8m0 {bits:#04x}: expected {expected:e} (or a flushed zero), got {actual:e}"
                );
                continue;
            }
            assert_same_float(actual, expected, "ue8m0", *bits as u32);
        }
    }

    /// Every value the format holds, and the two rounding decisions between each neighbouring
    /// pair.
    ///
    /// `ue8m0` rounds **up**, so `1.25` and `1.5` times a power of two both belong to the power
    /// above rather than splitting at the midpoint. Both factors are exact in `bf16` as well as
    /// `f32`, so a backend converting through it decides the same way and there is no intermediate
    /// rounding for a disagreement to hide behind.
    ///
    /// Not swept here: infinity and NaN. `__NV_NOSAT` and the software path disagree on what
    /// infinity encodes to, and pinning either answer would assert a divergence rather than a
    /// rule. The saturating end is reached through 2^127 itself.
    pub fn encode_exhaustive<R: Runtime>(client: Client, lanes: VectorSize) {
        if !supported(&client) {
            println!("Unsupported, skipping");
            return;
        }

        let mut values: Vec<f32> = vec![];
        for exp in -126..=127i32 {
            let power = 2f32.powi(exp);
            values.push(power);
            // Above a power of two and below the next: both round up to the next.
            if exp < 127 {
                values.extend([power * 1.25, power * 1.5]);
            }
        }
        // A padding value that is already representable, so it asserts like any other.
        values.resize(values.len().next_multiple_of(lanes), 1.0);

        let words = values.len() / LANES_PER_WORD;
        let input = client.create_from_slice(f32::as_bytes(&values));
        let out = client.empty(values.len());
        let vectors = values.len() / lanes;

        unsafe {
            kernel_encode::launch_unchecked(
                &client,
                CubeCount::Static(vectors.div_ceil(64) as u32, 1, 1),
                CubeDim::new_1d(64),
                lanes,
                lanes / LANES_PER_WORD,
                BufferArg::from_raw_parts(input, values.len()),
                BufferArg::from_raw_parts(out.clone(), words),
            )
        };

        let actual = client.read_one_unchecked(out);
        assert_eq!(
            actual.len(),
            values.len(),
            "a failed launch reads back nothing"
        );
        for (value, actual) in values.iter().zip(u8::from_bytes(&actual)) {
            assert_eq!(
                *actual,
                ue8m0::from_f32(*value).to_bits(),
                "ue8m0 of {value:e} ({:#010x})",
                value.to_bits()
            );
        }
    }
}

/// Not part of `testgen_all`: the C++ dialects declare a vector as a struct aligned to its size,
/// which three lanes make no power of two.
#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_minifloat_three_lanes {
    () => {
        #[$crate::runtime_tests::test_log::test]
        fn fp8_decode_three_lanes() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::minifloat::fp8_decode_three_lanes::<TestRuntime>(client);
        }
    };
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_minifloat {
    () => {
        use super::*;

        #[$crate::runtime_tests::test_log::test]
        fn test_fp8() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::minifloat::test_fp8::<TestRuntime, FloatType>(
                client.clone(),
                1,
            );
            cubecl_core::runtime_tests::minifloat::test_fp8::<TestRuntime, FloatType>(
                client.clone(),
                2,
            );
            cubecl_core::runtime_tests::minifloat::test_fp8::<TestRuntime, FloatType>(
                client.clone(),
                4,
            );
        }

        mod e4m3 {
            use super::*;

            #[$crate::runtime_tests::test_log::test]
            fn decode_exhaustive() {
                let client = TestRuntime::client(&Default::default());
                for lanes in [4, 8] {
                    cubecl_core::runtime_tests::minifloat::fp8_e4m3::decode_exhaustive::<
                        TestRuntime,
                        FloatType,
                    >(client.clone(), lanes);
                }
            }

            #[$crate::runtime_tests::test_log::test]
            fn decode_bytes_exhaustive() {
                let client = TestRuntime::client(&Default::default());
                for lanes in [1, 2] {
                    cubecl_core::runtime_tests::minifloat::fp8_e4m3::decode_bytes_exhaustive::<
                        TestRuntime,
                        FloatType,
                    >(client.clone(), lanes);
                }
            }

            #[$crate::runtime_tests::test_log::test]
            fn encode_exhaustive() {
                let client = TestRuntime::client(&Default::default());
                for lanes in [4, 8] {
                    cubecl_core::runtime_tests::minifloat::fp8_e4m3::encode_exhaustive::<
                        TestRuntime,
                    >(client.clone(), lanes);
                }
            }

            #[$crate::runtime_tests::test_log::test]
            fn bool_casts() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::minifloat::fp8_e4m3::bool_casts::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn equality() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::minifloat::fp8_e4m3::equality::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            #[ignore = "sweeps every f32; run with --ignored"]
            fn encode_sweep() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::minifloat::fp8_e4m3::encode_sweep::<TestRuntime>(
                    client,
                );
            }
        }

        mod e5m2 {
            use super::*;

            #[$crate::runtime_tests::test_log::test]
            fn decode_exhaustive() {
                let client = TestRuntime::client(&Default::default());
                for lanes in [4, 8] {
                    cubecl_core::runtime_tests::minifloat::fp8_e5m2::decode_exhaustive::<
                        TestRuntime,
                        FloatType,
                    >(client.clone(), lanes);
                }
            }

            #[$crate::runtime_tests::test_log::test]
            fn decode_bytes_exhaustive() {
                let client = TestRuntime::client(&Default::default());
                for lanes in [1, 2] {
                    cubecl_core::runtime_tests::minifloat::fp8_e5m2::decode_bytes_exhaustive::<
                        TestRuntime,
                        FloatType,
                    >(client.clone(), lanes);
                }
            }

            #[$crate::runtime_tests::test_log::test]
            fn encode_exhaustive() {
                let client = TestRuntime::client(&Default::default());
                for lanes in [4, 8] {
                    cubecl_core::runtime_tests::minifloat::fp8_e5m2::encode_exhaustive::<
                        TestRuntime,
                    >(client.clone(), lanes);
                }
            }

            #[$crate::runtime_tests::test_log::test]
            fn bool_casts() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::minifloat::fp8_e5m2::bool_casts::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn equality() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::minifloat::fp8_e5m2::equality::<TestRuntime>(client);
            }

            #[$crate::runtime_tests::test_log::test]
            #[ignore = "sweeps every f32; run with --ignored"]
            fn encode_sweep() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::minifloat::fp8_e5m2::encode_sweep::<TestRuntime>(
                    client,
                );
            }
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_fp6() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::minifloat::test_fp6::<TestRuntime, FloatType>(
                client.clone(),
                1,
            );
            cubecl_core::runtime_tests::minifloat::test_fp6::<TestRuntime, FloatType>(
                client.clone(),
                2,
            );
            cubecl_core::runtime_tests::minifloat::test_fp6::<TestRuntime, FloatType>(
                client.clone(),
                4,
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_fp4() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::minifloat::test_fp4::<TestRuntime, FloatType>(
                client.clone(),
                2,
            );
            cubecl_core::runtime_tests::minifloat::test_fp4::<TestRuntime, FloatType>(
                client.clone(),
                4,
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn fp4_decode_exhaustive() {
            let client = TestRuntime::client(&Default::default());
            for bytes_per_vector in [1, 2, 4, 8] {
                cubecl_core::runtime_tests::minifloat::fp4_e2m1x2::decode_exhaustive::<TestRuntime>(
                    client.clone(),
                    bytes_per_vector,
                );
            }
        }

        #[$crate::runtime_tests::test_log::test]
        fn consecutive_placement_matches_paired() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::minifloat::fp4_e2m1x2::consecutive_placement_matches_paired::<
                TestRuntime,
            >(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_scale() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::minifloat::test_scale::<TestRuntime>(client.clone(), 1);
            cubecl_core::runtime_tests::minifloat::test_scale::<TestRuntime>(client.clone(), 2);
            cubecl_core::runtime_tests::minifloat::test_scale::<TestRuntime>(client.clone(), 4);
        }

        mod ue8m0 {
            use super::*;

            #[$crate::runtime_tests::test_log::test]
            fn decode_exhaustive() {
                let client = TestRuntime::client(&Default::default());
                for lanes in [4, 8] {
                    cubecl_core::runtime_tests::minifloat::fp8_ue8m0::decode_exhaustive::<
                        TestRuntime,
                    >(client.clone(), lanes);
                }
            }

            #[$crate::runtime_tests::test_log::test]
            fn encode_exhaustive() {
                let client = TestRuntime::client(&Default::default());
                for lanes in [4, 8] {
                    cubecl_core::runtime_tests::minifloat::fp8_ue8m0::encode_exhaustive::<
                        TestRuntime,
                    >(client.clone(), lanes);
                }
            }
        }
    };
}
