extern crate alloc;

#[cfg(test)]
#[allow(unexpected_cfgs)]
mod tests {
    pub type TestRuntime = crate::CpuRuntime;

    pub use half::bf16;
    pub use half::f16;

    use cubecl_common::stream::StreamId;
    use cubecl_core as cubecl;
    use cubecl_core::prelude::*;
    use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};

    cubecl_core::testgen_all!(f32: [f16, bf16, f32, f64], i32: [i8, i16, i32, i64], u32: [u8, u16, u32, u64]);
    cubecl_core::testgen_stream_untyped!();
    cubecl_std::testgen!();
    cubecl_std::testgen_tensor_identity!([f16, bf16, f32, u32]);
    cubecl_std::testgen_quantized_view!(f32);
    cubecl_core::testgen_complex_validation!();

    /// Lazy CPU snapshots remain zero-copy without permitting writes to their shared source.
    #[test]
    fn lazy_reads_hold_zero_copy_storage() {
        use cubecl_core::server::CopyDescriptor;

        let client = TestRuntime::client(&Default::default());
        let handle = client.create_from_slice(&[1, 2, 3, 4]);
        let eager = client.read_one_unchecked(handle.clone());
        let mut lazy = client.read_lazy(CopyDescriptor::new(
            handle.clone(),
            [4].into(),
            [1].into(),
            1,
        ));
        assert_eq!(lazy.as_ptr(), eager.as_ptr(), "reads must remain zero-copy");
        drop(eager);
        assert!(!handle.can_mut(), "materializing must retain the source");
        assert!(
            lazy.may_alias_mutable_storage(),
            "the source guard does not remove the alias"
        );
        assert!(
            lazy.view(0, 1).is_err(),
            "views must not bypass cached bytes"
        );
        lazy[0] = 8;
        assert!(!lazy.may_alias_mutable_storage());
        assert_eq!(&*client.read_one_unchecked(handle.clone()), &[1, 2, 3, 4]);
        assert!(
            handle.can_mut(),
            "copy-on-write releases the aliased source"
        );
        assert_eq!(&*lazy, &[8, 2, 3, 4]);
    }

    /// The bytes of the binding the write tests target, and the byte it starts filled with.
    const BINDING_BYTES: usize = 8;
    const FILL: u8 = 9;

    /// A write shorter than its binding fills its start and leaves the rest as it was.
    #[test]
    fn a_short_write_fills_the_start_of_its_binding() {
        use cubecl_common::bytes::Bytes;

        let client = TestRuntime::client(&Default::default());
        let written = [1, 2, 3];
        let handle = client.create_from_slice(&[FILL; BINDING_BYTES]);
        client.write(&handle, Bytes::from_bytes_vec(written.to_vec()));
        cubecl_common::future::block_on(client.sync()).unwrap();

        let mut expected = [FILL; BINDING_BYTES];
        expected[..written.len()].copy_from_slice(&written);
        assert_eq!(&*client.read_one_unchecked(handle), &expected);
    }

    /// A write longer than its binding is refused, as on CUDA and HIP: the binding is left
    /// unwritten, so a read of it fails on the refusal.
    #[test]
    fn a_write_past_its_binding_fails_its_read() {
        use cubecl_common::bytes::Bytes;

        let client = TestRuntime::client(&Default::default());
        let written = BINDING_BYTES + 1;
        let handle = client.create_from_slice(&[FILL; BINDING_BYTES]);
        client.write(&handle, Bytes::from_bytes_vec(vec![1; written]));
        let err = client
            .read_one(handle)
            .expect_err("a write past the binding must fail");
        let expected =
            format!("write of {written} bytes exceeds the target buffer of {BINDING_BYTES} bytes");
        assert!(err.to_string().contains(&expected), "got: {err}");
    }

    /// Eager reads remain live aliases; shared views report aliasing until their own copy-on-write.
    #[test]
    fn eager_reads_preserve_source_mutability() {
        use cubecl_common::bytes::Bytes;

        let client = TestRuntime::client(&Default::default());
        let handle = client.create_from_slice(&[1, 2, 3, 4]);
        let bytes = client.read_one_unchecked(handle.clone());
        assert!(
            handle.can_mut(),
            "eager reads must not retain a source handle"
        );
        assert!(bytes.may_alias_mutable_storage());
        client.write(&handle, Bytes::from_bytes_vec(vec![5, 6, 7, 8]));
        cubecl_common::future::block_on(client.sync()).unwrap();
        assert_eq!(&*bytes, &[5, 6, 7, 8], "eager reads remain live aliases");

        let mut shared = bytes.into_shared();
        assert!(
            shared.may_alias_mutable_storage(),
            "sharing must preserve alias information"
        );
        let view = shared.view(0, 2).unwrap();
        assert!(view.may_alias_mutable_storage());
        shared[0] = 9;
        assert!(!shared.may_alias_mutable_storage());
        assert!(
            view.may_alias_mutable_storage(),
            "another view still aliases the source"
        );
    }

    #[cube(launch_unchecked)]
    fn narrow_to_half(input: &[f64], output: &mut [f16]) {
        output[ABSOLUTE_POS] = f16::cast_from(input[ABSOLUTE_POS]);
    }

    /// Going through f32 would turn both neighbours of the midpoint into the same tie.
    #[test]
    fn narrowing_a_double_to_half_rounds_once() {
        let client = TestRuntime::client(&Default::default());
        let tie = 1.0 + 1.0 / 2048.0;
        let values = [tie - f64::EPSILON, tie, tie + f64::EPSILON, -0.0];
        let input = client.create_from_slice(f64::as_bytes(&values));
        let output = client.empty(values.len() * size_of::<f16>());

        // SAFETY: one unit per element of both buffers.
        unsafe {
            narrow_to_half::launch_unchecked(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(values.len() as u32),
                BufferArg::from_raw_parts(input, values.len()),
                BufferArg::from_raw_parts(output.clone(), values.len()),
            )
        }

        let bytes = client.read_one_unchecked(output);
        assert_eq!(u16::from_bytes(&bytes), &[0x3c00, 0x3c00, 0x3c01, 0x8000]);
    }

    #[cube(launch_unchecked)]
    fn transcendentals<N: Size>(
        input: &[Vector<f32, N>],
        exp: &mut [Vector<f32, N>],
        ln: &mut [Vector<f32, N>],
        sin: &mut [Vector<f32, N>],
        cos: &mut [Vector<f32, N>],
        tanh: &mut [Vector<f32, N>],
        exp2: &mut [Vector<f32, N>],
        atan: &mut [Vector<f32, N>],
    ) {
        if ABSOLUTE_POS < input.len() {
            let x = input[ABSOLUTE_POS];
            exp[ABSOLUTE_POS] = x.exp();
            ln[ABSOLUTE_POS] = x.ln();
            sin[ABSOLUTE_POS] = x.sin();
            cos[ABSOLUTE_POS] = x.cos();
            tanh[ABSOLUTE_POS] = x.tanh();
            exp2[ABSOLUTE_POS] = x.exp2();
            atan[ABSOLUTE_POS] = x.atan();
        }
    }

    /// `[exp, ln, sin, cos, tanh, exp2, atan]` of `input`, at `width` lanes to a vector.
    ///
    /// A width above one is what selects the polyfill over the target's own intrinsic.
    fn transcendentals_of(input: &[f32], width: usize) -> [Vec<f32>; 7] {
        assert_eq!(
            input.len() % width,
            0,
            "a {width}-wide launch would leave the last {} of {} inputs unwritten",
            input.len() % width,
            input.len()
        );

        let client = TestRuntime::client(&Default::default());
        let n = input.len();
        let handle = client.create_from_slice(f32::as_bytes(input));
        let out: Vec<_> = (0..7)
            .map(|_| client.empty(core::mem::size_of_val(input)))
            .collect();

        unsafe {
            transcendentals::launch_unchecked(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d((n / width) as u32),
                width,
                BufferArg::from_raw_parts(handle, n),
                BufferArg::from_raw_parts(out[0].clone(), n),
                BufferArg::from_raw_parts(out[1].clone(), n),
                BufferArg::from_raw_parts(out[2].clone(), n),
                BufferArg::from_raw_parts(out[3].clone(), n),
                BufferArg::from_raw_parts(out[4].clone(), n),
                BufferArg::from_raw_parts(out[5].clone(), n),
                BufferArg::from_raw_parts(out[6].clone(), n),
            )
        }

        let read = |handle: &cubecl_server::server::Handle| {
            f32::from_bytes(&client.read_one_unchecked(handle.clone())).to_vec()
        };
        [
            read(&out[0]),
            read(&out[1]),
            read(&out[2]),
            read(&out[3]),
            read(&out[4]),
            read(&out[5]),
            read(&out[6]),
        ]
    }

    #[cube(launch_unchecked)]
    fn binary_transcendentals<N: Size>(
        lhs: &[Vector<f32, N>],
        rhs: &[Vector<f32, N>],
        atan2: &mut [Vector<f32, N>],
        powf: &mut [Vector<f32, N>],
    ) {
        if ABSOLUTE_POS < lhs.len() {
            let a = lhs[ABSOLUTE_POS];
            let b = rhs[ABSOLUTE_POS];
            atan2[ABSOLUTE_POS] = a.atan2(b);
            powf[ABSOLUTE_POS] = a.powf(b);
        }
    }

    /// `[atan2, powf]` of every pair of `lhs` and `rhs`, at `width` lanes to a vector.
    fn binary_transcendentals_of(lhs: &[f32], rhs: &[f32], width: usize) -> [Vec<f32>; 2] {
        assert_eq!(lhs.len(), rhs.len());
        let n = lhs.len();
        assert_eq!(
            n % width,
            0,
            "a {width}-wide launch would leave a tail unwritten"
        );

        let client = TestRuntime::client(&Default::default());
        let lhs_handle = client.create_from_slice(f32::as_bytes(lhs));
        let rhs_handle = client.create_from_slice(f32::as_bytes(rhs));
        let out: Vec<_> = (0..2)
            .map(|_| client.empty(core::mem::size_of_val(lhs)))
            .collect();

        unsafe {
            binary_transcendentals::launch_unchecked(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d((n / width) as u32),
                width,
                BufferArg::from_raw_parts(lhs_handle, n),
                BufferArg::from_raw_parts(rhs_handle, n),
                BufferArg::from_raw_parts(out[0].clone(), n),
                BufferArg::from_raw_parts(out[1].clone(), n),
            )
        }

        let read = |handle: &cubecl_server::server::Handle| {
            f32::from_bytes(&client.read_one_unchecked(handle.clone())).to_vec()
        };
        [read(&out[0]), read(&out[1])]
    }

    /// The binary transcendentals of every pair of edge values, against the library.
    #[test]
    fn binary_transcendentals_match_the_library_at_the_edges() {
        let values = [0.0, -0.0, 1.0, -1.0, 2.0, -3.0, f32::INFINITY, f32::NAN];
        let mut lhs = Vec::new();
        let mut rhs = Vec::new();
        for &a in &values {
            for &b in &values {
                lhs.push(a);
                rhs.push(b);
            }
        }

        for width in [1, 2, 4, 8] {
            let [atan2, powf] = binary_transcendentals_of(&lhs, &rhs, width);
            for (i, (&a, &b)) in lhs.iter().zip(&rhs).enumerate() {
                assert_matches_library("atan2", a, atan2[i], a.atan2(b));
                assert_matches_library("powf", a, powf[i], a.powf(b));
            }
        }
    }

    /// A NaN must arrive as a NaN, an infinity and a zero with their sign. A tolerance sees
    /// none of the three: `+0.0` and `-0.0` differ by nothing at all.
    #[track_caller]
    fn assert_matches_library(op: &str, x: f32, actual: f32, expected: f32) {
        let agrees = if expected.is_nan() {
            actual.is_nan()
        } else if expected.is_infinite() || expected == 0.0 {
            actual.to_bits() == expected.to_bits()
        } else {
            (actual - expected).abs() <= 1e-6 * expected.abs().max(1e-6)
        };
        assert!(
            agrees,
            "{op}({x:e}) gave {actual:e}, the library gives {expected:e}"
        );
    }

    /// Zero, the infinities, a NaN and the subnormals, which an accuracy sweep never lands
    /// on and where the exponent field the polynomials read means none of what it usually
    /// means.
    #[test]
    fn transcendentals_match_the_library_at_the_edges() {
        let finite_angles = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            3.5,
            -3.5,
            100.0,
            -100.0,
            1e-40,
            f32::MIN_POSITIVE,
            REDUCTION_LIMIT,
            -REDUCTION_LIMIT,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            6.5,
        ];
        let magnitudes = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            2.0,
            -2.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-40,
            f32::MIN_POSITIVE,
            1000.0,
            -1000.0,
            1e30,
            -1e30,
            88.0,
            -88.0,
            1e-8,
            10.0,
            -10.0,
            1e-30,
            0.25,
        ];

        for width in [1, 2, 4, 8] {
            let [exp, ln, _, _, tanh, exp2, atan] = transcendentals_of(&magnitudes, width);
            for (i, &x) in magnitudes.iter().enumerate() {
                assert_matches_library("exp", x, exp[i], x.exp());
                assert_matches_library("ln", x, ln[i], x.ln());
                assert_matches_library("tanh", x, tanh[i], x.tanh());
                assert_matches_library("exp2", x, exp2[i], x.exp2());
                assert_matches_library("atan", x, atan[i], x.atan());
            }

            let [_, _, sin, cos, _, _, _] = transcendentals_of(&finite_angles, width);
            for (i, &x) in finite_angles.iter().enumerate() {
                assert_matches_library("sin", x, sin[i], x.sin());
                assert_matches_library("cos", x, cos[i], x.cos());
            }
        }
    }

    /// The largest angle the three-part range reduction still means something for.
    const REDUCTION_LIMIT: f32 = (1u32 << 20) as f32;

    /// Past the limit the answer is unknown, and only the lined path is asked to say so.
    #[test]
    fn a_lined_sin_beyond_the_reduction_limit_is_not_a_number() {
        let beyond = [2.0 * REDUCTION_LIMIT, -2.0 * REDUCTION_LIMIT, 1e7, 1e30];

        for width in [2, 4] {
            let [_, _, sin, cos, _, _, _] = transcendentals_of(&beyond, width);
            for (i, &x) in beyond.iter().enumerate() {
                assert!(
                    sin[i].is_nan(),
                    "sin({x:e}) at width {width} gave {:e}",
                    sin[i]
                );
                assert!(
                    cos[i].is_nan(),
                    "cos({x:e}) at width {width} gave {:e}",
                    cos[i]
                );
            }
        }

        let [_, _, sin, cos, _, _, _] = transcendentals_of(&beyond, 1);
        for (i, &x) in beyond.iter().enumerate() {
            assert!(sin[i].is_finite(), "scalar sin({x:e}) gave {:e}", sin[i]);
            assert!(cos[i].is_finite(), "scalar cos({x:e}) gave {:e}", cos[i]);
        }
    }

    #[cube(launch)]
    fn barrier_smoke(out: &mut [f32]) {
        let barrier = barrier::Barrier::local();
        barrier.arrive_and_wait();
        if UNIT_POS == 0 {
            out[0] = 1.0;
        }
    }

    #[cube(launch)]
    fn sync_cube_magic(out: &mut [u32]) {
        let mut mem = Shared::new_slice(1usize);
        if UNIT_POS == 0 {
            mem[0] = 0xDEADBEEFu32;
        }
        sync_cube();
        out[UNIT_POS as usize] = mem[0];
    }

    #[cube(launch)]
    fn sync_cube_two_phase(out: &mut [u32]) {
        let mut mem = Shared::new_slice(4usize);
        let idx = UNIT_POS as usize;
        mem[idx] = (idx as u32) + 1;
        sync_cube();

        if UNIT_POS == 0 {
            let mut sum = 0u32;
            for i in 0..4 {
                sum += mem[i];
            }
            mem[0] = sum;
        }
        sync_cube();

        out[idx] = mem[0];
    }

    // Two shared memories of different alignments must each be shared by the whole cube, and
    // must not overlap.
    #[cube(launch)]
    fn sync_cube_two_shared(out: &mut [u32]) {
        let mut units = Shared::new_slice(4usize);
        let mut scaled = Shared::new_slice(4usize);
        let idx = UNIT_POS as usize;
        units[idx] = UNIT_POS + 1;
        scaled[idx] = 10u64 * (UNIT_POS as u64 + 1);
        sync_cube();

        let mut sum = 0u32;
        for i in 0..4 {
            sum += units[i] + scaled[i] as u32;
        }
        out[idx] = sum;
    }

    #[cube(launch)]
    fn sync_cube_all_reduce(out: &mut [u32]) {
        let mut mem = Shared::new_slice(8usize);
        let idx = UNIT_POS as usize;
        mem[idx] = idx as u32;
        sync_cube();

        let mut sum = 0u32;
        for i in 0..8 {
            sum += mem[i];
        }
        out[idx] = sum;
    }

    // Reads an input into shared memory at a computed (non-identity) index, then reads it
    // back. If shared memory is reserved from the same pool as the input binding, the two
    // alias and `mem[j] = input[i]` corrupts the input in place.
    #[cube(launch)]
    fn shared_scatter_gather(input: &[f32], output: &mut [f32], #[comptime] n: usize) {
        let mut mem = Shared::new_slice(n);
        let mut i = 0usize;
        while i < n {
            mem[(i + 2) % n] = input[i];
            i += 1;
        }
        sync_cube();
        let mut k = 0usize;
        while k < n {
            output[k] = mem[k];
            k += 1;
        }
    }

    #[cube(launch_unchecked)]
    fn delayed_copy(input: &[u32], output: &mut [u32], num_loop: usize) {
        if UNIT_POS == 0 {
            let mut pos = 0usize;
            for i in 0..num_loop {
                pos = (pos + i) % input.len();
            }
            output[0] = input[pos];
        }
    }

    #[test]
    fn test_barrier_smoke_cpu() {
        let client = TestRuntime::client(&Default::default());
        let out = client.empty(core::mem::size_of::<f32>());

        unsafe {
            barrier_smoke::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(out.clone(), 1),
            )
        }

        let bytes = client.read_one_unchecked(out);
        let actual = f32::from_bytes(&bytes);
        assert_eq!(actual[0], 1.0);
    }

    #[test]
    fn test_sync_cube_magic_cpu() {
        let client = TestRuntime::client(&Default::default());
        let out = client.empty(4 * core::mem::size_of::<u32>());

        unsafe {
            sync_cube_magic::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(4),
                BufferArg::from_raw_parts(out.clone(), 4),
            )
        }

        let bytes = client.read_one_unchecked(out);
        let actual = u32::from_bytes(&bytes);
        assert_eq!(actual, &[0xDEADBEEF; 4]);
    }

    #[test]
    fn test_sync_cube_two_phase_cpu() {
        let client = TestRuntime::client(&Default::default());
        let out = client.empty(4 * core::mem::size_of::<u32>());

        unsafe {
            sync_cube_two_phase::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(4),
                BufferArg::from_raw_parts(out.clone(), 4),
            )
        }

        let bytes = client.read_one_unchecked(out);
        let actual = u32::from_bytes(&bytes);
        assert_eq!(actual, &[10u32; 4]);
    }

    #[test]
    fn test_sync_cube_two_shared_cpu() {
        let client = TestRuntime::client(&Default::default());
        let out = client.empty(4 * core::mem::size_of::<u32>());

        unsafe {
            sync_cube_two_shared::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(4),
                BufferArg::from_raw_parts(out.clone(), 4),
            )
        }

        let bytes = client.read_one_unchecked(out);
        let actual = u32::from_bytes(&bytes);
        // (1 + 2 + 3 + 4) + (10 + 20 + 30 + 40)
        assert_eq!(actual, &[110u32; 4]);
    }

    #[test]
    fn test_sync_cube_all_reduce_cpu() {
        let client = TestRuntime::client(&Default::default());
        let out = client.empty(8 * core::mem::size_of::<u32>());

        unsafe {
            sync_cube_all_reduce::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(8),
                BufferArg::from_raw_parts(out.clone(), 8),
            )
        }

        let bytes = client.read_one_unchecked(out);
        let actual = u32::from_bytes(&bytes);
        assert_eq!(actual, &[28u32; 8]);
    }

    #[test]
    fn shared_memory_does_not_alias_input_binding() {
        let client = TestRuntime::client(&Default::default());
        let n = 8usize;
        let input = client.create_from_slice(f32::as_bytes(&[
            10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0,
        ]));
        let out = client.empty(n * core::mem::size_of::<f32>());

        unsafe {
            shared_scatter_gather::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(input, n),
                BufferArg::from_raw_parts(out.clone(), n),
                n,
            )
        }

        let bytes = client.read_one_unchecked(out);
        let actual = f32::from_bytes(&bytes);
        // output[k] = input[(k + n - 2) % n]
        let expected: Vec<f32> = (0..n).map(|k| (10 + (k + n - 2) % n) as f32).collect();
        assert_eq!(actual, expected.as_slice());
    }

    #[test]
    fn queued_cpu_kernel_keeps_buffer_bindings_alive_until_execution() {
        let client = TestRuntime::client(&Default::default());
        let max_stream_count = CubeClRuntimeConfig::get().streaming.max_stream_count as u64;

        let stream_a = StreamId { value: 0 };
        let stream_b = StreamId {
            value: max_stream_count,
        };

        let client_a = unsafe {
            let mut client = client.clone();
            client.set_stream(stream_a);
            client
        };
        let client_b = unsafe {
            let mut client = client.clone();
            client.set_stream(stream_b);
            client
        };

        let input = client_a.create_from_slice(u32::as_bytes(&[7, 7]));
        let output = client_a.empty(core::mem::size_of::<u32>());

        unsafe {
            delayed_copy::launch_unchecked(
                &client_a,
                CubeCount::new_single(),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(input, 2),
                BufferArg::from_raw_parts(output.clone(), 1),
                5_000_001,
            )
        }

        let replacement = client_b.create_from_slice(u32::as_bytes(&[99, 99]));
        drop(replacement);

        let bytes = client_a.read_one_unchecked(output);
        let actual = u32::from_bytes(&bytes);
        assert_eq!(actual, &[7]);
    }
}

pub mod compute;
pub mod device;
pub mod frontend;
mod processor_times;
pub mod runtime;

pub use device::CpuDevice;
pub use runtime::*;
