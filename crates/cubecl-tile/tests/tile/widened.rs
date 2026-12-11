//! End-to-end execution of [`Tile::widened`] over a dense shared-memory box.

use crate::support::{HostData, HostDataType, TestInput};
use crate::tile::uncut;
use cubecl::std::tensor::layout::CoordsDyn;
use cubecl::{prelude::*, zspace::Shape};
use cubecl_tile::*;

const A: Dimension = Dimension(0);
const S: Dimension = Dimension(1);
const B: Dimension = Dimension(2);

const ROWS: usize = 3;
const ROLES: usize = 2;
const COLUMNS: usize = 16;

fn value(a: usize, s: usize, b: usize) -> f32 {
    (a * 100 + s * 10 + b) as f32
}

#[cube]
fn coords3(a: u32, s: u32, b: u32) -> CoordsDyn {
    let mut at = CoordsDyn::new();
    at.push(a);
    at.push(s);
    at.push(b);
    at
}

#[cube]
fn coords2(a: u32, b: u32) -> CoordsDyn {
    let mut at = CoordsDyn::new();
    at.push(a);
    at.push(b);
    at
}

/// Stages `x` into a shared-memory box, widens it with [`Tile::widened`], restricts to `role`, and
/// copies that role into `out` while writing the chosen vector width into `chosen_width[0]`.
///
/// Leaves:
/// - `x`: `[ROWS, ROLES, COLUMNS]` `f32` source tensor read once per element into shared memory.
/// - `out`: `[ROWS, COLUMNS]` `f32` destination tensor receiving `x[a, role, b]`.
/// - `chosen_width`: 1-element `f32` buffer receiving `restricted.vector_size()`.
#[cube(launch)]
fn widened_smem_read_kernel(
    x: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    chosen_width: &mut Tensor<f32>,
    space: Partitioning,
    #[comptime] role: usize,
) {
    let src = x.tile(&space);
    let mut staged = src.smem_box();
    let src_view = src.view::<f32, Const<1>>();
    let mut staged_write = staged.view_mut::<f32, Const<1>>();
    for a in 0..comptime!(ROWS as u32) {
        for s in 0..comptime!(ROLES as u32) {
            for b in 0..comptime!(COLUMNS as u32) {
                staged_write.write(coords3(a, s, b), src_view.read(coords3(a, s, b)));
            }
        }
    }
    sync_cube();
    let wide = staged.widened();
    let restricted = wide.restricted(S, role);
    let width = restricted.vector_size();
    chosen_width[0usize] = comptime!(width as f32);
    let size!(W) = width;
    let read = restricted.view::<f32, W>();
    let mut dst = out.tile_mut(&space);
    let mut dst_write = dst.view_mut::<f32, Const<1>>();
    for a in 0..comptime!(ROWS as u32) {
        for b in 0..comptime!((COLUMNS / width) as u32) {
            let values = read.read(coords2(a, b));
            #[unroll]
            for lane in 0..width {
                dst_write.write(
                    coords2(a, b * comptime!(width as u32) + comptime!(lane as u32)),
                    Vector::<f32, Const<1>>::new(values.extract(lane)),
                );
            }
        }
    }
}

#[test]
fn widened_smem_box_reads_matching_restricted_values() {
    let client = cubecl::test_client();
    let values: Vec<f32> = (0..ROWS * ROLES * COLUMNS)
        .map(|i| value(i / (ROLES * COLUMNS), i / COLUMNS % ROLES, i % COLUMNS))
        .collect();
    let input = TestInput::builder(client.clone(), Shape::new([ROWS, ROLES, COLUMNS]))
        .dtype(f32::elem_type_native())
        .custom(values)
        .generate_without_host_data();
    let out = TestInput::builder(client.clone(), Shape::new([ROWS, COLUMNS]))
        .dtype(f32::elem_type_native())
        .custom(vec![-1.0; ROWS * COLUMNS])
        .generate_without_host_data();
    let chosen_width = TestInput::builder(client.clone(), Shape::new([1]))
        .dtype(f32::elem_type_native())
        .zeros()
        .generate_without_host_data();

    let full_space = Space::new(&[(A, ROWS), (S, ROLES), (B, COLUMNS)]);
    let launcher = uncut(&client, &full_space, &full_space);
    let x_arg = TileTensorLaunch::new(
        input.clone().binding().into_tensor_arg(),
        f32::elem_type_native(),
        1,
        TileSpec::direct(&[A, S, B]),
    );
    let out_arg = TileTensorLaunch::new(
        out.clone().binding().into_tensor_arg(),
        f32::elem_type_native(),
        1,
        TileSpec::direct(&[A, B]),
    );

    let role = 1;
    widened_smem_read_kernel::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        x_arg,
        out_arg,
        chosen_width.clone().binding().into_tensor_arg(),
        launcher.partitioning_arg(),
        role,
    );

    let got = HostData::from_tensor_handle(&client, out, HostDataType::F32);
    for a in 0..ROWS {
        for b in 0..COLUMNS {
            assert_eq!(got.get_f32(&[a, b]), value(a, role, b), "cell ({a}, {b})");
        }
    }
    let width_data = HostData::from_tensor_handle(&client, chosen_width, HostDataType::F32);
    let observed_width = width_data.get_f32(&[0]) as usize;
    let features = &client.properties().features;
    if features.memory_reinterpret && (features.alignment || features.unaligned_io) {
        assert!(
            observed_width > 1,
            "expected widening on memory_reinterpret target, got width {observed_width}"
        );
    } else {
        assert_eq!(observed_width, 1);
    }
}
