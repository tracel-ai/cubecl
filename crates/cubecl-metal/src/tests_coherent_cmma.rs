use cubecl_core::{
    self as cubecl,
    cmma::{self, Matrix, MatrixIdent, MatrixLayout},
    prelude::*,
};
use cubecl_server::runtime::Runtime;
use half::f16;

type R = crate::MetalRuntime;

/// Multi-cube, multi-simdgroup last-arrival hand-off where each simdgroup computes an 8x8 product
/// with `cmma::execute` and drains its accumulator directly into a `coherent(device)` read-write
/// `partials` buffer via `cmma::store` before publishing through `sync_storage()`.
#[cube(launch_unchecked)]
fn last_arrival_cmma_handoff(
    lhs: &[f32],
    rhs: &[f32],
    partials: &mut [f32],
    counter: &[Atomic<u32>],
    out: &mut [f32],
) {
    let tiles_per_cube = (CUBE_DIM / 32u32) as usize;
    let total_tiles = CUBE_COUNT * tiles_per_cube;
    let tile = CUBE_POS * tiles_per_cube + (PLANE_POS as usize);
    let base = tile * 64usize;
    let mut mat_a = unsafe {
        Matrix::<f32>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut mat_b = unsafe {
        Matrix::<f32>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let acc = Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    cmma::load(&mut mat_a, &lhs[base..base + 64usize], 8u32);
    cmma::load(&mut mat_b, &rhs[base..base + 64usize], 8u32);
    cmma::execute(&mat_a, &mat_b, &acc, &acc);
    cmma::store(
        &mut partials[base..base + 64usize],
        &acc,
        8u32,
        MatrixLayout::RowMajor,
    );
    sync_storage();

    let mut arrived = Shared::<u32>::new();
    if UNIT_POS == 0 {
        *arrived = counter[0].fetch_add(1u32);
    }
    sync_cube();

    if *arrived == (CUBE_COUNT - 1) as u32 {
        sync_storage();
        for idx in range_stepped(UNIT_POS as usize, 64usize, CUBE_DIM as usize) {
            let mut sum = 0.0f32;
            for t in 0..total_tiles {
                sum += partials[t * 64usize + idx];
            }
            out[idx] = sum;
        }
        if UNIT_POS == 0 {
            counter[0].store(0u32);
        }
    }
}

/// Exercises coherent `cmma::load` (row-major A and col-major B) and coherent `cmma::store`
/// (row-major and col-major) on read-write `coherent(device)` buffers with a non-tight stride
/// and nonzero slice offset.
#[cube(launch_unchecked)]
fn coherent_cmma_strided_f32(
    a_rw: &mut [f32],
    b_rw: &mut [f32],
    row_rw: &mut [f32],
    col_rw: &mut [f32],
    offset: usize,
    stride: u32,
) {
    let mut mat_a = unsafe {
        Matrix::<f32>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut mat_b = unsafe {
        Matrix::<f32>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let acc = Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let len_a = a_rw.len();
    let len_b = b_rw.len();
    let len_row = row_rw.len();
    let len_col = col_rw.len();
    cmma::load(&mut mat_a, &a_rw[offset..len_a], stride);
    cmma::load(&mut mat_b, &b_rw[offset..len_b], stride);
    cmma::execute(&mat_a, &mat_b, &acc, &acc);
    cmma::store(
        &mut row_rw[offset..len_row],
        &acc,
        stride,
        MatrixLayout::RowMajor,
    );
    cmma::store(
        &mut col_rw[offset..len_col],
        &acc,
        stride,
        MatrixLayout::ColMajor,
    );
    sync_storage();
    // Read all then write all so every buffer is annotated ReadWrite (`coherent(device)`).
    if UNIT_POS == 0 {
        let a0 = a_rw[0];
        let b0 = b_rw[0];
        let r0 = row_rw[0];
        let c0 = col_rw[0];
        a_rw[0] = a0;
        b_rw[0] = b0;
        row_rw[0] = r0;
        col_rw[0] = c0;
    }
}

/// Exercises non-coherent `simdgroup_store` with both `RowMajor` and `ColMajor` layouts.
#[cube(launch_unchecked)]
fn non_coherent_cmma_row_and_col_store(
    a: &[f32],
    b: &[f32],
    row_out: &mut [f32],
    col_out: &mut [f32],
    stride: u32,
) {
    let mut mat_a = unsafe {
        Matrix::<f32>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut mat_b = unsafe {
        Matrix::<f32>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let acc = Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    cmma::load(&mut mat_a, a, stride);
    cmma::load(&mut mat_b, b, stride);
    cmma::execute(&mat_a, &mat_b, &acc, &acc);
    cmma::store(row_out, &acc, stride, MatrixLayout::RowMajor);
    cmma::store(col_out, &acc, stride, MatrixLayout::ColMajor);
    sync_cube();
}

/// Exercises half-precision (`f16`) coherent `cmma::load` and `cmma::store`.
#[cube(launch_unchecked)]
fn coherent_cmma_f16(a_rw: &mut [f16], b_rw: &mut [f16], out_rw: &mut [f16]) {
    let mut mat_a = unsafe {
        Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut mat_b = unsafe {
        Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let acc = Matrix::<f16>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        f16::new(0.0),
    );
    let len_a = a_rw.len();
    let len_b = b_rw.len();
    cmma::load(&mut mat_a, &a_rw[0..len_a], 8u32);
    cmma::load(&mut mat_b, &b_rw[0..len_b], 8u32);
    cmma::execute(&mat_a, &mat_b, &acc, &acc);
    cmma::store(out_rw, &acc, 8u32, MatrixLayout::RowMajor);
    sync_storage();
    if UNIT_POS == 0 {
        let a0 = a_rw[0];
        let b0 = b_rw[0];
        let o0 = out_rw[0];
        a_rw[0] = a0;
        b_rw[0] = b0;
        out_rw[0] = o0;
    }
}

#[test]
fn last_arrival_cmma_store_handoff_compiles_and_matches_cpu() {
    let client = R::client(&Default::default());
    if !client.properties().features.device_memory_scope {
        return;
    }

    let cubes = 16usize;
    let planes_per_cube = 2usize;
    let total_tiles = cubes * planes_per_cube;
    let total = total_tiles * 64;

    let counter_h = client.create_from_slice(u32::as_bytes(&[0u32]));

    for round in 0..20usize {
        let mut lhs = vec![0.0f32; total];
        let mut rhs = vec![0.0f32; total];
        let mut expected = vec![0.0f32; 64];

        for t in 0..total_tiles {
            for r in 0..8 {
                for k in 0..8 {
                    lhs[t * 64 + r * 8 + k] = ((t + r + 2 * k + round) % 7) as f32 - 3.0;
                    rhs[t * 64 + r * 8 + k] = ((2 * t + 3 * r + k + 5 * round) % 5) as f32 - 2.0;
                }
            }
            for r in 0..8 {
                for col in 0..8 {
                    let mut acc = 0.0f32;
                    for k in 0..8 {
                        acc += lhs[t * 64 + r * 8 + k] * rhs[t * 64 + k * 8 + col];
                    }
                    expected[r * 8 + col] += acc;
                }
            }
        }

        let lhs_h = client.create_from_slice(f32::as_bytes(&lhs));
        let rhs_h = client.create_from_slice(f32::as_bytes(&rhs));
        // Poison partials and out with NaN before every round so stale data or a skipped write fails.
        let partials_h = client.create_from_slice(f32::as_bytes(&vec![f32::NAN; total]));
        let out_h = client.create_from_slice(f32::as_bytes(&[f32::NAN; 64]));

        unsafe {
            last_arrival_cmma_handoff::launch_unchecked(
                &client,
                CubeCount::Static(cubes as u32, 1, 1),
                CubeDim::new_1d((planes_per_cube * 32) as u32),
                BufferArg::from_raw_parts(lhs_h, total),
                BufferArg::from_raw_parts(rhs_h, total),
                BufferArg::from_raw_parts(partials_h, total),
                BufferArg::from_raw_parts(counter_h.clone(), 1),
                BufferArg::from_raw_parts(out_h.clone(), 64),
            );
        }
        let bytes = client
            .read_one(out_h)
            .expect("last-arrival coherent cmma kernel should compile and execute");
        let actual = f32::from_bytes(&bytes);
        assert_eq!(actual, expected.as_slice(), "mismatch in round {round}");

        let counter_bytes = client
            .read_one(counter_h.clone())
            .expect("counter readback should succeed");
        let counter_val = u32::from_bytes(&counter_bytes);
        assert_eq!(counter_val, &[0u32], "counter not reset in round {round}");
    }
}

#[test]
fn coherent_cmma_load_and_store_row_and_col_major_strided_matches_cpu() {
    let client = R::client(&Default::default());
    if !client.properties().features.device_memory_scope {
        return;
    }

    let offset = 16usize;
    let stride = 12usize;
    let tile_len = 8 * stride;
    let buf_len = offset + tile_len;
    let mut a_buf = vec![f32::NAN; buf_len];
    let mut b_col_buf = vec![f32::NAN; buf_len];
    let mut expected_row = vec![f32::NAN; buf_len];
    let mut expected_col = vec![f32::NAN; buf_len];
    a_buf[0] = 0.0;
    b_col_buf[0] = 0.0;
    expected_row[0] = 0.0;
    expected_col[0] = 0.0;

    // A is stored row-major with stride 12 at `offset`; B is stored col-major with stride 12 at `offset`.
    for r in 0..8 {
        for c in 0..8 {
            a_buf[offset + r * stride + c] = (r * 3 + c + 1) as f32;
            b_col_buf[offset + c * stride + r] = ((r * 2 + c * 5) % 9) as f32 - 4.0;
        }
    }

    for r in 0..8 {
        for c in 0..8 {
            let mut acc = 0.0f32;
            for k in 0..8 {
                acc += a_buf[offset + r * stride + k] * b_col_buf[offset + c * stride + k];
            }
            expected_row[offset + r * stride + c] = acc;
            expected_col[offset + c * stride + r] = acc;
        }
    }

    let mut row_init = vec![f32::NAN; buf_len];
    let mut col_init = vec![f32::NAN; buf_len];
    row_init[0] = 0.0;
    col_init[0] = 0.0;

    let a_h = client.create_from_slice(f32::as_bytes(&a_buf));
    let b_h = client.create_from_slice(f32::as_bytes(&b_col_buf));
    let row_h = client.create_from_slice(f32::as_bytes(&row_init));
    let col_h = client.create_from_slice(f32::as_bytes(&col_init));

    unsafe {
        coherent_cmma_strided_f32::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            BufferArg::from_raw_parts(a_h, buf_len),
            BufferArg::from_raw_parts(b_h, buf_len),
            BufferArg::from_raw_parts(row_h.clone(), buf_len),
            BufferArg::from_raw_parts(col_h.clone(), buf_len),
            offset,
            stride as u32,
        );
    }

    let row_bytes = client
        .read_one(row_h)
        .expect("strided coherent f32 cmma kernel should execute");
    let col_bytes = client
        .read_one(col_h)
        .expect("strided coherent f32 cmma kernel should execute");
    let row_actual = f32::from_bytes(&row_bytes);
    let col_actual = f32::from_bytes(&col_bytes);
    for r in 0..8 {
        for c in 0..8 {
            assert_eq!(
                row_actual[offset + r * stride + c],
                expected_row[offset + r * stride + c],
                "row-major mismatch at ({r}, {c})"
            );
            assert_eq!(
                col_actual[offset + c * stride + r],
                expected_col[offset + c * stride + r],
                "col-major mismatch at ({r}, {c})"
            );
        }
    }
    assert!(row_actual[1].is_nan(), "prefix sentinel overwritten");
    assert!(col_actual[1].is_nan(), "prefix sentinel overwritten");
}

#[test]
fn non_coherent_cmma_row_and_col_store_matches_cpu() {
    let client = R::client(&Default::default());

    let stride = 12usize;
    let buf_len = 8 * stride;
    let mut a_buf = vec![0.0f32; buf_len];
    let mut b_col_buf = vec![0.0f32; buf_len];
    let mut expected_row = vec![0.0f32; buf_len];
    let mut expected_col = vec![0.0f32; buf_len];

    for r in 0..8 {
        for c in 0..8 {
            a_buf[r * stride + c] = (r * 2 + c + 1) as f32;
            b_col_buf[c * stride + r] = ((r * 3 + c) % 7) as f32 - 3.0;
        }
    }
    for r in 0..8 {
        for c in 0..8 {
            let mut acc = 0.0f32;
            for k in 0..8 {
                acc += a_buf[r * stride + k] * b_col_buf[c * stride + k];
            }
            expected_row[r * stride + c] = acc;
            expected_col[c * stride + r] = acc;
        }
    }

    let a_h = client.create_from_slice(f32::as_bytes(&a_buf));
    let b_h = client.create_from_slice(f32::as_bytes(&b_col_buf));
    let row_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; buf_len]));
    let col_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; buf_len]));

    unsafe {
        non_coherent_cmma_row_and_col_store::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            BufferArg::from_raw_parts(a_h, buf_len),
            BufferArg::from_raw_parts(b_h, buf_len),
            BufferArg::from_raw_parts(row_h.clone(), buf_len),
            BufferArg::from_raw_parts(col_h.clone(), buf_len),
            stride as u32,
        );
    }

    let row_bytes = client
        .read_one(row_h)
        .expect("non-coherent row-major cmma store should execute");
    let col_bytes = client
        .read_one(col_h)
        .expect("non-coherent col-major cmma store should execute");
    assert_eq!(f32::from_bytes(&row_bytes), expected_row.as_slice());
    assert_eq!(f32::from_bytes(&col_bytes), expected_col.as_slice());
}

#[test]
fn coherent_cmma_f16_roundtrip_matches_cpu() {
    let client = R::client(&Default::default());
    if !client.properties().features.device_memory_scope {
        return;
    }

    let mut a = vec![f16::from_f32(0.0); 64];
    let mut b = vec![f16::from_f32(0.0); 64];
    for r in 0..8 {
        for c in 0..8 {
            a[r * 8 + c] = f16::from_f32(((r + c) % 4) as f32);
            b[r * 8 + c] = f16::from_f32(((2 * r + c) % 3) as f32);
        }
    }
    let mut expected = vec![f16::from_f32(0.0); 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut acc = 0.0f32;
            for k in 0..8 {
                acc += a[r * 8 + k].to_f32() * b[k * 8 + c].to_f32();
            }
            expected[r * 8 + c] = f16::from_f32(acc);
        }
    }

    let a_h = client.create_from_slice(f16::as_bytes(&a));
    let b_h = client.create_from_slice(f16::as_bytes(&b));
    let out_h = client.create_from_slice(f16::as_bytes(&[f16::from_f32(0.0); 64]));

    unsafe {
        coherent_cmma_f16::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            BufferArg::from_raw_parts(a_h, 64),
            BufferArg::from_raw_parts(b_h, 64),
            BufferArg::from_raw_parts(out_h.clone(), 64),
        );
    }

    let bytes = client
        .read_one(out_h)
        .expect("coherent f16 cmma kernel should execute");
    assert_eq!(f16::from_bytes(&bytes), expected.as_slice());
}

#[cube(launch)]
fn non_coherent_cube_cmma_row_and_col_store(
    lhs: &[f32],
    rhs: &[f32],
    row: &mut [f32],
    col: &mut [f32],
) {
    let a = cmma::MatrixView::new(lhs, 32u32, MatrixLayout::RowMajor);
    let b = cmma::MatrixView::new(rhs, 32u32, MatrixLayout::RowMajor);
    let acc = Matrix::<f32, cmma::Cube>::from_value(
        MatrixIdent::Accumulator,
        32usize,
        32usize,
        32usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    cmma::execute(&a, &b, &acc, &acc);
    cmma::store(row, &acc, 32u32, MatrixLayout::RowMajor);
    cmma::store(col, &acc, 32u32, MatrixLayout::ColMajor);
}

#[test]
fn non_coherent_cube_cmma_row_and_col_store_matches_cpu() {
    let c = R::client(&Default::default());
    if !c.properties().features.matmul.cube_mma_in_place {
        return;
    }
    let eye: Vec<f32> = (0..1024)
        .map(|i| if i % 33 == 0 { 1.0 } else { 0.0 })
        .collect();
    let b: Vec<f32> = (0..1024).map(|i| i as f32).collect();
    let upload = |v: &[f32]| c.create_from_slice(f32::as_bytes(v));
    let row = upload(&[f32::NAN; 1024]);
    let col = upload(&[f32::NAN; 1024]);
    // SAFETY: One cube reads two distinct 32x32 inputs and writes disjoint outputs.
    unsafe {
        non_coherent_cube_cmma_row_and_col_store::launch(
            &c,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(128),
            BufferArg::from_raw_parts(upload(&eye), 1024),
            BufferArg::from_raw_parts(upload(&b), 1024),
            BufferArg::from_raw_parts(row.clone(), 1024),
            BufferArg::from_raw_parts(col.clone(), 1024),
        );
    }
    let rows = c.read_one(row).unwrap();
    let cols = c.read_one(col).unwrap();
    let r = f32::from_bytes(&rows);
    let s = f32::from_bytes(&cols);
    assert_eq!(r, &b);
    assert_eq!(s.len(), 1024);
    let mismatches = (0..1024)
        .filter(|&i| s[i] != b[i % 32 * 32 + i / 32])
        .count();
    assert_eq!(mismatches, 0);
}

#[cube(launch)]
fn last_arrival_cube_cmma_handoff(
    lhs: &[f32],
    rhs: &[f32],
    rows: &mut [f32],
    cols: &mut [f32],
    counter: &[Atomic<u32>],
    out: &mut [f32],
) {
    let lo = CUBE_POS * 1024usize;
    let hi = lo + 1024usize;
    let base = 16usize + CUBE_POS * 1536usize;
    let end = base + 1536usize;
    let a = cmma::MatrixView::new(&lhs[lo..hi], 32u32, MatrixLayout::RowMajor);
    let b = cmma::MatrixView::new(&rhs[lo..hi], 32u32, MatrixLayout::RowMajor);
    let mut acc = Matrix::<f32, cmma::Cube>::from_value(
        MatrixIdent::Accumulator,
        32usize,
        32usize,
        32usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    cmma::load_with_layout(&mut acc, &rows[base..end], 48u32, MatrixLayout::RowMajor);
    cmma::execute(&a, &b, &acc, &acc);
    cmma::store(&mut rows[base..end], &acc, 48u32, MatrixLayout::RowMajor);
    cmma::store(&mut cols[base..end], &acc, 48u32, MatrixLayout::ColMajor);
    sync_storage();
    let mut arrived = Shared::<u32>::new();
    if UNIT_POS == 0 {
        *arrived = counter[0].fetch_add(1u32);
    }
    sync_cube();
    if *arrived == (CUBE_COUNT - 1) as u32 {
        sync_storage();
        for i in range_stepped(UNIT_POS as usize, 1024usize, CUBE_DIM as usize) {
            let r = i / 32usize;
            let c = i % 32usize;
            let mut row_sum = 0.0f32;
            let mut col_sum = 0.0f32;
            for t in 0..CUBE_COUNT {
                let j = 16usize + t * 1536usize;
                row_sum += rows[j + r * 48usize + c];
                col_sum += cols[j + c * 48usize + r];
            }
            out[i] = row_sum;
            out[1024usize + i] = col_sum;
        }
        if UNIT_POS == 0 {
            counter[0].store(0u32);
        }
    }
}

#[test]
fn last_arrival_cube_cmma_handoff_matches_cpu() {
    let client = R::client(&Default::default());
    let features = &client.properties().features;
    if !features.device_memory_scope || !features.matmul.cube_mma_in_place {
        return;
    }
    const N: usize = 32;
    const PITCH: usize = 48;
    const OFFSET: usize = 16;
    const CUBES: usize = 16;
    const AREA: usize = N * N;
    const SIZE: usize = 2 * OFFSET + CUBES * N * PITCH;
    let counter = client.create_from_slice(u32::as_bytes(&[0]));
    let upload = |data: &[f32]| client.create_from_slice(f32::as_bytes(data));
    for round in 0..20 {
        let values = |salt: usize| {
            (0..CUBES * AREA)
                .map(|i| ((i * salt + round * 7 + i / 19) % 13) as f32 - 6.)
                .collect::<Vec<_>>()
        };
        let lhs = values(3);
        let rhs = values(5);
        let mut rows = vec![31337f32; SIZE];
        let mut expected_rows = rows.clone();
        let mut cols = vec![-31337f32; SIZE];
        let mut expected = vec![0f32; AREA];
        for t in 0..CUBES {
            let j = OFFSET + t * N * PITCH;
            let k = t * AREA;
            for r in 0..N {
                for c in 0..N {
                    let seed = ((3 * t + c + 5 * r + round) % 17) as f32 - 8.;
                    let dot: f32 = (0..N)
                        .map(|d| lhs[k + r * N + d] * rhs[k + d * N + c])
                        .sum();
                    rows[j + r * PITCH + c] = seed;
                    expected_rows[j + r * PITCH + c] = seed + dot;
                    cols[j + c * PITCH + r] = seed + dot;
                    expected[r * N + c] += seed + dot;
                }
            }
        }
        let row_h = upload(&rows);
        let col_h = upload(&vec![-31337.; SIZE]);
        let out = upload(&vec![f32::NAN; 2 * AREA]);
        // SAFETY: All views cover their declared lengths and each cube owns a disjoint tile.
        unsafe {
            last_arrival_cube_cmma_handoff::launch(
                &client,
                CubeCount::Static(CUBES as u32, 1, 1),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(upload(&lhs), lhs.len()),
                BufferArg::from_raw_parts(upload(&rhs), rhs.len()),
                BufferArg::from_raw_parts(row_h.clone(), SIZE),
                BufferArg::from_raw_parts(col_h.clone(), SIZE),
                BufferArg::from_raw_parts(counter.clone(), 1),
                BufferArg::from_raw_parts(out.clone(), 2 * AREA),
            );
        }
        let result = client.read_one(out).unwrap();
        assert_eq!(f32::from_bytes(&result).len(), 2 * AREA);
        for (i, &actual) in f32::from_bytes(&result).iter().enumerate() {
            assert_eq!(actual, expected[i % AREA], "round {round}, sum index {i}");
        }
        let result = client.read_one(counter.clone()).unwrap();
        assert_eq!(u32::from_bytes(&result), &[0]);
        let rb = client.read_one(row_h).unwrap();
        let cb = client.read_one(col_h).unwrap();
        for (name, actual, expected) in [
            ("row", f32::from_bytes(&rb), expected_rows),
            ("col", f32::from_bytes(&cb), cols),
        ] {
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a, e, "round {round} {name} index {i}");
            }
        }
    }
}
