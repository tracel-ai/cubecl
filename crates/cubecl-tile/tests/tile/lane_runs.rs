//! `acc.mma(a, b)` through the manual-mma instruction at a leaf deeper along `k` than one
//! instruction: the fragments hold `k` in lane runs, each unit's run of the window read in whole
//! served loads, and the contraction issues one instruction after another into the accumulator.
//!
//! Two operands a decode reads that way: a plain 16-bit one, and `e2m1` codes under one level of
//! `e4m3` block scales, decoded and scaled in registers where the instruction reads them. The
//! kernel names neither: the leaf's depth is the whole statement. Out of a stage in shared memory
//! the same fragment loads a step at a time instead, each step in the instruction's own order.
//!
//! The fragments are the device's instruction: NVIDIA's `16 × 8 × 16`, RDNA3's `16 × 16 × 16`,
//! whose units each hold a whole row of `k`, or RDNA4's, whose plane's halves each hold half of it.
//! Every shape below is read off the one it offers.

use crate::support::{HostData, HostDataType, TestInput, ValidationResult};
use cubecl::{
    bytes::Bytes,
    cmma::{MatrixIdent, MmaDefinition},
    ir::{FloatKind, types::Fp8Format},
    prelude::*,
    quant::scheme::QuantValue,
    std::tensor::TensorHandle,
    zspace::Shape,
};
use cubecl_common::{e2m1, e4m3};
use cubecl_tile::stage::FragmentLoads;
use cubecl_tile::stage::Pipelining;
use cubecl_tile::stage::RowChunks;
use cubecl_tile::{
    Dimension, LaneMap, Level, Levels, Partitioning, Projection, Semiring, Space, StageOrder,
    StageStorage, Stages, TileSpec, TileTensor, TileTensorLaunch, kind::Field,
    layout::PhysicalAxisMap,
};
use half::f16;

use super::{Form, implied};

const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);
/// `k` as the two digits a scale block makes of it: the block, and the value inside it.
const KB: Dimension = Dimension(3);
const KI: Dimension = Dimension(4);

/// The leaf's depth along `k`: eight instructions of sixteen, a unit's run thirty-two values.
const WINDOW: usize = 128;
/// Values one scale covers along `k`: NVFP4's block.
const BLOCK: usize = 16;
/// `e4m3` scales one word of them holds.
const SCALES_PER_WORD: usize = 4;

/// What the kernel reads out of a stage in shared memory rather than straight from its tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Staged {
    Nothing,
    /// The activation alone: the weight's fragments still load in lane runs.
    Activation,
    /// Both operands, the weight as it is stored, its scale words beside it: the weight's
    /// fragments load a step at a time.
    Both,
    /// Both operands, the weight as it is stored, its byte scales kept beside it by the stage
    /// (`Tile::scales_kept_beside`): the weight's fragments load in lane runs out of the stage.
    BothKept,
    /// [`BothKept`](Staged::BothKept) out of stages tiled as the 16-bit instruction reads them,
    /// each tile `block`, one fragment's `(M, N)`, and one block of `K` deep, its rows' chunks
    /// laid as `chunks` says.
    BothKeptTiled {
        chunks: RowChunks,
        block: (usize, usize),
    },
}

/// Who multiplies the sum by the scales `b` carries above its block scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Outer {
    /// The kernel: it takes them out of `b` (`Tile::factor`) and multiplies the drained sum by
    /// them, so the fragments read `b` under its block scales alone.
    Factored,
    /// The accumulator: opened over `b` with every level, its codes decoded as each fragment
    /// loads them (`Tile::scales_kept_beside`), it takes the levels their decode leaves it, with
    /// the part of the codes' lift the decode leaves.
    LeftToSum,
}

/// Which factor the accumulator is opened on first: the one filling the instruction's `A`,
/// whose free dimension the accumulator's rows lie along. The contraction names the factors `a · b`
/// either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum First {
    /// `a`, the activation: the accumulator `(m, n)`.
    Activation,
    /// `b`, the weight: the accumulator `(n, m)`, `b` decoded into `A`.
    Weight,
}

/// `c = a · b`, a leaf of `WINDOW` along `k` at a time, through the manual-mma instruction the
/// accumulator picks for an operand decoded as it loads, `b`
/// dequantized at `decoded` into the fragments it meets. An operand under block scales carries
/// them; a per-tensor scale above them is taken out by the kernel or left to the sum as `outer`
/// says. Each operand read straight, or out of a stage in shared memory as `staged` says, its
/// fragments loaded as `fragments` says.
#[cube(launch)]
fn lane_run_matmul(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] staged: Staged,
    #[comptime] decoded: ElemType,
    #[comptime] first: First,
    #[comptime] fragments: FragmentLoads,
    #[comptime] outer: Outer,
) {
    let a = a.tile(&space);
    let mut c = c.tile_mut(&space);
    let b_whole = b.tile(&space);
    let (b_inner, b_global) = b_whole.factor();
    let b = match outer {
        Outer::Factored => b_inner,
        Outer::LeftToSum => b_whole.scales_kept_beside(),
    };
    // `b` decodes as its fragments load, so the accumulator picks the manual mma, which decodes in
    // its registers.
    let acc = match first {
        First::Activation => c.accumulator::<f32>(&a, &b, Semiring::SumProd),
        First::Weight => c.accumulator::<f32>(&b, &a, Semiring::SumProd),
    };
    match staged {
        Staged::Nothing => {
            for region in space.over(&level) {
                let mut acc_r = acc.at(&region);
                let b_r = acc_r.dequantized(&b.at(&region), decoded);
                acc_r.mma_loading(&a.at(&region), &b_r, fragments);
            }
        }
        Staged::Activation => {
            let walk = space.over(&level);
            let mut stages =
                Stages::smem_single(&walk, &a, StageStorage::STRIDED, Pipelining::SINGLE, None);
            stages.walk(walk, |slot, region| {
                let mut acc_r = acc.at(region);
                let b_r = acc_r.dequantized(&b.at(region), decoded);
                slot.consume(|a_r| {
                    acc_r.mma_loading(a_r, &b_r, fragments);
                });
            });
        }
        Staged::Both => {
            let walk = space.over(&level);
            let mut stages = Stages::smem(
                &walk,
                &a,
                &b,
                StageStorage::STRIDED,
                Pipelining::SINGLE,
                None,
            );
            stages.walk(walk, |slot, region| {
                let mut acc_r = acc.at(region);
                slot.consume(|a_r, b_r| {
                    let b_r = acc_r.dequantized(b_r, decoded);
                    acc_r.mma_loading(a_r, &b_r, fragments);
                });
            });
        }
        Staged::BothKept | Staged::BothKeptTiled { .. } => {
            let walk = space.over(&level);
            let b = b.scales_kept_beside();
            let storage = comptime!(match staged {
                Staged::BothKeptTiled { chunks, block } => StageStorage::Tiled {
                    block: vec![(M, block.0), (N, block.1), (KB, 1), (KI, BLOCK)],
                    chunks,
                    order: StageOrder::AsSource,
                },
                _ => StageStorage::STRIDED,
            });
            let mut stages = Stages::smem(&walk, &a, &b, storage, Pipelining::SINGLE, None);
            stages.walk(walk, |slot, region| {
                let mut acc_r = acc.at(region);
                slot.consume(|a_r, b_r| {
                    let b_r = acc_r.dequantized(b_r, decoded);
                    acc_r.mma_loading(a_r, &b_r, fragments);
                });
            });
        }
    }
    match outer {
        Outer::Factored => c.dequantize_from(&acc.mul(&b_global)),
        Outer::LeftToSum => c.dequantize_from(&acc),
    }
}

/// The `m × n` of the 16-bit, 16-deep instruction the device lays lane runs out on, as its
/// target's [`LaneMap`] places it: NVIDIA's `16 × 8`, every cell held once, RDNA3's `16 × 16`,
/// both halves of the plane holding the same cells of `A` and `B`, or RDNA4's `16 × 16`, each half
/// its own half of `k`. `None` where it offers none.
fn lane_run_instruction(client: &cubecl::client::Client) -> Option<(usize, usize)> {
    let offers = |m: u32, n: u32| {
        client
            .properties()
            .features
            .matmul
            .mma
            .iter()
            .any(|config| {
                config.a_type == f16::elem_type_native()
                    && (config.m, config.n, config.k) == (m, n, 16)
            })
    };
    let (m, n) = LaneMap::try_from(client.target_properties()).ok()?.edges();
    offers(m as u32, n as u32).then_some((m, n))
}

/// Whether the device's instruction is NVIDIA's `16 × 8 × 16`, the one layout an `e2m1` weight
/// decodes into a step at a time (`steps_decline`).
fn decodes_steps(client: &cubecl::client::Client) -> bool {
    lane_run_instruction(client) == Some((16, 8))
}

fn skip_without_instruction(client: &cubecl::client::Client) -> bool {
    let offered = lane_run_instruction(client).is_some();
    if !offered {
        ValidationResult::Skipped(
            "the device offers no 16-bit instruction lane runs read: NVIDIA's 16x8x16, RDNA3's \
             16x16x16 or RDNA4's 16x16x16"
                .to_string(),
        )
        .enforce();
    }
    !offered
}

fn tensor(handle: cubecl::server::Handle, rows: usize, cols: usize) -> TensorArg {
    unsafe { TensorArg::from_raw_parts(handle, [cols, 1].into(), [rows, cols].into()) }
}

/// Values small enough, and on a grid fine enough, that every product and sum is exact in `f32`.
fn activation(rows: usize, k: usize) -> Vec<f32> {
    (0..rows * k)
        .map(|i| ((i * 7 + i / k * 3) % 17) as f32 / 8.0 - 1.0)
        .collect()
}

fn assert_product(
    got: &HostData,
    rows: usize,
    n: usize,
    want: impl Fn(usize, usize) -> f32,
    what: &str,
) {
    for i in 0..rows {
        for j in 0..n {
            let (have, want) = (got.get_f32(&[i, j]), want(i, j));
            assert!(
                (have - want).abs() <= 1e-3 * want.abs().max(1.0),
                "{what}, element ({i}, {j}): got {have}, want {want}"
            );
        }
    }
}

/// A plain 16-bit `a · b`, `b` held `[n, k]`, each operand served `width_a` and `width_b` wide.
fn check_plain(k: usize, width_a: usize, width_b: usize) {
    check_plain_handed(k, width_a, width_b, First::Activation)
}

/// [`check_plain`] with the factors handed over as `first` says, the product as many rows and
/// columns as the accumulator's rows and columns then lie along.
fn check_plain_handed(k: usize, width_a: usize, width_b: usize, first: First) {
    check_plain_loaded(
        k,
        width_a,
        width_b,
        first,
        Staged::Nothing,
        FragmentLoads::Whole,
    )
}

/// [`check_plain_handed`] read as `staged` says, its fragments loaded as `fragments` says.
fn check_plain_loaded(
    k: usize,
    width_a: usize,
    width_b: usize,
    first: First,
    staged: Staged,
    fragments: FragmentLoads,
) {
    let client = cubecl::test_device().client();
    if skip_without_instruction(&client) {
        return;
    }
    let (rows, cols) = fragment_edges(&client, first);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, rows), (N, cols), (K, k)]),
            Levels::leaf(&[(M, rows), (N, cols), (K, WINDOW)])
                .walk_every(&[M, N, K])
                .build(),
        ),
        Form::Static,
    );
    let a = activation(rows, k);
    let b: Vec<f32> = (0..cols * k)
        .map(|i| ((i * 5 + i / k) % 13) as f32 / 4.0 - 1.5)
        .collect();
    let half = |values: &[f32]| values.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>();
    let a_handle = client.create_from_slice(f16::as_bytes(&half(&a)));
    let b_handle = client.create_from_slice(f16::as_bytes(&half(&b)));
    let c = TestInput::builder(client.clone(), Shape::from(vec![rows, cols]))
        .zeros()
        .generate_without_host_data();
    lane_run_matmul::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            tensor(a_handle, rows, k),
            f16::elem_type_native(),
            width_a,
            TileSpec::direct(&[M, K]),
        ),
        TileTensorLaunch::new(
            tensor(b_handle, cols, k),
            f16::elem_type_native(),
            width_b,
            TileSpec::direct(&[N, K]),
        ),
        TileTensorLaunch::new(
            c.clone().binding().into_tensor_arg(),
            c.dtype,
            1,
            TileSpec::direct(&[M, N]),
        ),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        staged,
        f16::elem_type_native(),
        first,
        fragments,
        Outer::Factored,
    );
    let got = HostData::from_tensor_handle(&client, c, HostDataType::F32);
    assert_product(
        &got,
        rows,
        cols,
        |i, j| (0..k).map(|l| a[i * k + l] * b[j * k + l]).sum(),
        &format!(
            "plain, k = {k}, served {width_a} and {width_b} wide, {first:?} first, {staged:?}, \
             {fragments:?}"
        ),
    );
}

/// The product's rows and columns one fragment of the device's instruction covers, its `m` rows
/// along the free dimension of the factor handed over first.
fn fragment_edges(client: &cubecl::client::Client, first: First) -> (usize, usize) {
    let (m, n) = lane_run_instruction(client).expect("the test skips without the instruction");
    match first {
        First::Activation => (m, n),
        First::Weight => (n, m),
    }
}

/// `a · (b ⊗ s)` with `b` NVFP4: `e2m1` codes eight to a word along `k`, `e4m3` scales four to a
/// word, one every sixteen codes. `k` is spelled as the two digits a block makes of it,
/// `(KB, KI)`, so the scales are the operand omitting `KI`. [`Nvfp4::new`] is one window read
/// straight by one column of fragments; each setter names what a case varies.
#[derive(Clone, Copy, Debug)]
struct Nvfp4 {
    /// The product's rows; `None` is a whole fragment's. Fewer overhang the fragment, its units
    /// past the edge reading its last row again into accumulator rows the store drops.
    rows: Option<usize>,
    /// The contraction's depth.
    k: usize,
    /// Values of `a` one load serves.
    width_a: usize,
    /// Words of codes one load serves.
    words: usize,
    /// Fragments of the instruction's columns sharing the plane, each contracting the one `a` it
    /// loads.
    columns: usize,
    /// Operands read out of a stage in shared memory, a stage holding the product's rows alone.
    staged: Staged,
    /// A per-tensor scale the weight carries above its block scales.
    global: Option<f32>,
    /// Who multiplies the sum by the per-tensor scale.
    outer: Outer,
    /// The factor handed over first: the weight first decodes its codes into the instruction's
    /// `A`, and its columns are the fragment's rows.
    first: First,
    /// The weight's rows where fewer than its fragments hold, which overhangs the weight's
    /// fragment as fewer rows of the activation overhang its own.
    weight_rows: Option<usize>,
    /// The leaf's depth along `k`.
    window: usize,
    /// How its contractions load their fragments.
    fragments: FragmentLoads,
}

impl Nvfp4 {
    fn new(k: usize) -> Self {
        Self {
            rows: None,
            k,
            width_a: 8,
            words: 2,
            columns: 1,
            staged: Staged::Nothing,
            global: None,
            outer: Outer::Factored,
            first: First::Activation,
            weight_rows: None,
            window: WINDOW,
            fragments: FragmentLoads::Whole,
        }
    }

    fn fragments(self, fragments: FragmentLoads) -> Self {
        Self { fragments, ..self }
    }

    fn rows(self, rows: usize) -> Self {
        Self {
            rows: Some(rows),
            ..self
        }
    }

    fn width_a(self, width_a: usize) -> Self {
        Self { width_a, ..self }
    }

    fn words(self, words: usize) -> Self {
        Self { words, ..self }
    }

    fn columns(self, columns: usize) -> Self {
        Self { columns, ..self }
    }

    fn staged(self, staged: Staged) -> Self {
        Self { staged, ..self }
    }

    fn global(self, global: f32) -> Self {
        Self {
            global: Some(global),
            ..self
        }
    }

    /// The per-tensor scale `global`, left to the sum the accumulator opens over the weight
    /// rather than taken out by the kernel.
    fn global_left_to_sum(self, global: f32) -> Self {
        Self {
            global: Some(global),
            outer: Outer::LeftToSum,
            ..self
        }
    }

    fn weight_first(self) -> Self {
        Self {
            first: First::Weight,
            ..self
        }
    }

    fn weight_rows(self, weight_rows: usize) -> Self {
        Self {
            weight_rows: Some(weight_rows),
            ..self
        }
    }

    /// Launch the product and compare every element with the reference. A staged weight's scales
    /// are words of four, which its stage keeps beside the codes.
    fn check(self) {
        let Nvfp4 {
            rows,
            k,
            width_a,
            words,
            columns,
            staged,
            global,
            outer,
            first,
            weight_rows,
            window,
            fragments,
        } = self;
        let client = cubecl::test_device().client();
        if skip_without_instruction(&client) {
            return;
        }
        if staged == Staged::Both && !decodes_steps(&client) {
            ValidationResult::Skipped(
                "an e2m1 weight decodes a step at a time on NVIDIA's 16x8x16 alone".to_string(),
            )
            .enforce();
            return;
        }
        let blocks = k / BLOCK;
        let (fragment_rows, fragment_cols) = fragment_edges(&client, first);
        let rows = rows.unwrap_or(fragment_rows);
        let n = weight_rows.unwrap_or(fragment_cols * columns);
        let leaf = Levels::leaf(&[
            (M, fragment_rows),
            (N, fragment_cols),
            (KB, window / BLOCK),
            (KI, BLOCK),
        ])
        .walk_every(&[M]);
        // More than one column of fragments: a level below the walk steps them, `k` held whole.
        let leaf = match columns {
            1 => leaf,
            _ => leaf.walk(&[(N, columns)]),
        };
        let launcher = implied(
            &client,
            Partitioning::new(
                Space::new(&[(M, rows), (N, n), (KB, blocks), (KI, BLOCK)]),
                leaf.walk_every(&[N, KB, KI]).build(),
            ),
            Form::Static,
        );
        let a = activation(rows, k);
        // Every code, varied by position so no column repeats another.
        let codes: Vec<u8> = (0..n * k)
            .map(|i| ((i * 5 + 3 * (i / k)) % 16) as u8)
            .collect();
        // Scales exact in `e4m3`: a power of two times one of its mantissas.
        let scale_values: Vec<f32> = (0..n * blocks)
            .map(|i| (1 + i % 8) as f32 * 2f32.powi((i % 5) as i32 - 3))
            .collect();
        let pack = |bytes: Vec<u8>, per_word: usize| -> Vec<u32> {
            let bits = 32 / per_word;
            bytes
                .chunks(per_word)
                .map(|word| {
                    word.iter()
                        .enumerate()
                        .fold(0u32, |acc, (j, &b)| acc | (b as u32) << (bits * j))
                })
                .collect()
        };
        let scale_bytes: Vec<u8> = scale_values
            .iter()
            .map(|&s| e4m3::from_f32(s).to_bits())
            .collect();
        let half: Vec<f16> = a.iter().map(|&v| f16::from_f32(v)).collect();
        let tensor = |bytes: Bytes, shape: Vec<usize>, dtype: ElemType| {
            TensorHandle::new_contiguous(shape, client.create(bytes), dtype).binding()
        };
        let along_k = |rows: Dimension| {
            Projection::new(
                &[rows, KB, KI],
                &[
                    PhysicalAxisMap::of(rows),
                    PhysicalAxisMap::disjoint(&[(KB, BLOCK), (KI, 1)]),
                ],
            )
        };
        let a_op = launcher
            .arg(
                tensor(
                    Bytes::from_elems(half),
                    vec![rows, blocks, BLOCK],
                    f16::elem_type_native(),
                ),
                f16::elem_type_native(),
            )
            // An axis a digit, as a product restates its activation: every dimension an identity,
            // so a fragment's rows past the product's are checked at the edge.
            .dimensions(&[M, KB, KI])
            .vectorize(width_a)
            .build()
            .unwrap();
        let b_op = launcher
            .arg(
                tensor(
                    Bytes::from_elems(pack(codes.clone(), 8)),
                    vec![n, k],
                    u32::elem_type_native(),
                ),
                u32::elem_type_native(),
            )
            .gathered(along_k(N))
            .packed(Field::Quant(QuantValue::E2M1))
            .vectorize(words * 8)
            .build()
            .unwrap();
        // One scale per `(column, block of K)`: `KI` is carried and addressed by nothing. A staged
        // weight's scales stay the words of four they are stored as; otherwise they are read as
        // numbers.
        let scale_words = Bytes::from_elems(pack(scale_bytes, SCALES_PER_WORD));
        let s_op = match staged {
            Staged::Both => launcher
                .arg(
                    tensor(
                        scale_words,
                        vec![n, blocks / SCALES_PER_WORD],
                        u32::elem_type_native(),
                    ),
                    u32::elem_type_native(),
                )
                .gathered(Projection::new(
                    &[N, KB],
                    &[
                        PhysicalAxisMap::of(N),
                        PhysicalAxisMap::of(KB).over(SCALES_PER_WORD),
                    ],
                ))
                .words(Field::Fp8(Fp8Format::E4M3))
                .build(),
            Staged::Nothing
            | Staged::Activation
            | Staged::BothKept
            | Staged::BothKeptTiled { .. } => launcher
                .arg(
                    tensor(scale_words, vec![n, blocks], u32::elem_type_native()),
                    u32::elem_type_native(),
                )
                .dimensions(&[N, KB])
                .packed(Field::Fp8(Fp8Format::E4M3))
                .vectorize(SCALES_PER_WORD)
                .build(),
        }
        .unwrap();
        let c = TestInput::builder(client.clone(), Shape::from(vec![rows, n]))
            .zeros()
            .generate_without_host_data();
        let c_op = launcher
            .arg(c.clone().binding(), c.dtype)
            .dimensions(&[M, N])
            .build()
            .unwrap();
        lane_run_matmul::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            a_op.arg(),
            match global {
                None => b_op
                    .arg()
                    .scales(s_op.arg())
                    .scales(TileTensorLaunch::one()),
                Some(value) => {
                    // One `f32` over the whole weight, read as the word it is stored in.
                    let global = launcher
                        .arg(
                            tensor(
                                Bytes::from_elems(vec![value.to_bits()]),
                                vec![1],
                                u32::elem_type_native(),
                            ),
                            u32::elem_type_native(),
                        )
                        .gathered(Projection::new(
                            &[N, KB, KI],
                            &[PhysicalAxisMap::broadcast()],
                        ))
                        .packed(Field::Float(FloatKind::F32))
                        .build()
                        .unwrap();
                    b_op.arg().scales(s_op.arg()).scales(global.arg())
                }
            },
            c_op.arg(),
            launcher.partitioning_arg(),
            launcher.partitioning().level(0),
            staged,
            f16::elem_type_native(),
            first,
            fragments,
            outer,
        );
        let got = HostData::from_tensor_handle(&client, c, HostDataType::F32);
        let decoded = |code: u8| e2m1::from_bits(code).to_f32();
        assert_product(
            &got,
            rows,
            n,
            |i, j| {
                (0..k)
                    .map(|l| {
                        a[i * k + l] * decoded(codes[j * k + l]) * scale_values[(j * k + l) / BLOCK]
                    })
                    .sum::<f32>()
                    * global.unwrap_or(1.0)
            },
            &format!(
                "nvfp4, {rows} rows, k = {k}, a served {width_a} wide{}, codes {words} words a \
                 load, {columns} column fragments{}, {first:?} first",
                match staged {
                    Staged::Nothing => "",
                    Staged::Activation => " out of a stage",
                    Staged::Both => ", both out of stages",
                    Staged::BothKept => ", both out of stages, byte scales kept beside",
                    Staged::BothKeptTiled {
                        chunks: RowChunks::Swizzled,
                        ..
                    } => ", both out of swizzled tiled stages, byte scales kept beside",
                    Staged::BothKeptTiled { .. } =>
                        ", both out of tiled stages, byte scales kept beside",
                },
                match (global, outer) {
                    (None, _) => "",
                    (Some(_), Outer::Factored) => ", under a per-tensor scale the kernel takes out",
                    (Some(_), Outer::LeftToSum) => ", under a per-tensor scale left to the sum",
                }
            ),
        );
    }
}

/// [`check_plain`] with `k` spelled as `(KB, KI)` on both operands, as a block-scaled operand's
/// partner is.
fn check_plain_split(k: usize, width: usize) {
    let client = cubecl::test_device().client();
    if skip_without_instruction(&client) {
        return;
    }
    let (rows, cols) = fragment_edges(&client, First::Activation);
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, rows), (N, cols), (KB, k / BLOCK), (KI, BLOCK)]),
            Levels::leaf(&[(M, rows), (N, cols), (KB, WINDOW / BLOCK), (KI, BLOCK)])
                .walk_every(&[M, N, KB, KI])
                .build(),
        ),
        Form::Static,
    );
    let a = activation(rows, k);
    let b: Vec<f32> = (0..cols * k)
        .map(|i| ((i * 5 + i / k) % 13) as f32 / 4.0 - 1.5)
        .collect();
    let half = |values: &[f32]| values.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>();
    let tensor = |values: &[f32], rows: usize| {
        TensorHandle::new_contiguous(
            vec![rows, k],
            client.create(Bytes::from_elems(half(values))),
            f16::elem_type_native(),
        )
        .binding()
    };
    let along_k = |rows: Dimension| {
        Projection::new(
            &[rows, KB, KI],
            &[
                PhysicalAxisMap::of(rows),
                PhysicalAxisMap::disjoint(&[(KB, BLOCK), (KI, 1)]),
            ],
        )
    };
    let a_op = launcher
        .arg(tensor(&a, rows), f16::elem_type_native())
        .gathered(along_k(M))
        .vectorize(width)
        .build()
        .unwrap();
    let b_op = launcher
        .arg(tensor(&b, cols), f16::elem_type_native())
        .gathered(along_k(N))
        .vectorize(width)
        .build()
        .unwrap();
    let c = TestInput::builder(client.clone(), Shape::from(vec![rows, cols]))
        .zeros()
        .generate_without_host_data();
    let c_op = launcher
        .arg(c.clone().binding(), c.dtype)
        .dimensions(&[M, N])
        .build()
        .unwrap();
    lane_run_matmul::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        a_op.arg(),
        b_op.arg(),
        c_op.arg(),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        Staged::Nothing,
        f16::elem_type_native(),
        First::Activation,
        FragmentLoads::Whole,
        Outer::Factored,
    );
    let got = HostData::from_tensor_handle(&client, c, HostDataType::F32);
    assert_product(
        &got,
        rows,
        cols,
        |i, j| (0..k).map(|l| a[i * k + l] * b[j * k + l]).sum(),
        &format!("plain over (KB, KI), k = {k}, served {width} wide"),
    );
}

/// Plain values over `k` spelled as two digits.
#[test]
fn a_plain_window_over_two_digits_of_k_contracts_in_lane_runs() {
    check_plain_split(WINDOW, 8);
    check_plain_split(2 * WINDOW, 1);
}

/// One window of plain values, read a whole 16-byte line at a time.
#[test]
fn a_plain_window_contracts_in_lane_runs() {
    check_plain(WINDOW, 8, 8);
}

/// Several windows walked into one accumulator, and lines narrower than a run.
#[test]
fn a_walk_of_plain_windows_contracts_in_lane_runs() {
    check_plain(4 * WINDOW, 8, 8);
    check_plain(2 * WINDOW, 2, 4);
    check_plain(WINDOW, 1, 1);
}

/// **Plain windows out of shared memory load their fragments ahead of each instruction.** Both
/// operands staged, each window eight instructions deep: every step's fragments loaded whole
/// first, or each step's loaded none, one or two steps ahead of its instruction.
#[test]
fn staged_plain_windows_load_their_fragments_ahead() {
    let loads = [
        FragmentLoads::Whole,
        FragmentLoads::Ahead { steps_ahead: 0 },
        FragmentLoads::Ahead { steps_ahead: 1 },
        FragmentLoads::Ahead { steps_ahead: 2 },
    ];
    for fragments in loads {
        check_plain_loaded(2 * WINDOW, 8, 8, First::Activation, Staged::Both, fragments);
        check_plain_loaded(WINDOW, 8, 8, First::Weight, Staged::Both, fragments);
    }
}

/// **A grid of fragments out of shared memory loads each cell's fragments at that cell when they
/// load ahead.** Two and four columns of the weight's fragments, staged with its byte scales
/// kept beside it.
#[test]
fn a_staged_grid_loads_each_cell_ahead() {
    let fragments = FragmentLoads::Ahead { steps_ahead: 0 };
    Nvfp4::new(2 * WINDOW)
        .rows(3)
        .columns(2)
        .staged(Staged::BothKept)
        .fragments(fragments)
        .check();
    Nvfp4::new(WINDOW)
        .columns(4)
        .staged(Staged::BothKept)
        .fragments(fragments)
        .check();
}

/// NVFP4 codes read a block, two words, a load, decoded and scaled in registers: in rows, a
/// line holds no more than one block, since a block is a digit of `k` of its own.
#[test]
fn an_nvfp4_window_contracts_in_lane_runs() {
    Nvfp4::new(WINDOW).check();
}

/// Several NVFP4 windows, and codes read a word a load.
#[test]
fn a_walk_of_nvfp4_windows_contracts_in_lane_runs() {
    Nvfp4::new(3 * WINDOW).check();
    Nvfp4::new(WINDOW).width_a(4).words(1).check();
    Nvfp4::new(2 * WINDOW).width_a(1).words(1).check();
}

/// Two and four fragments of columns on one plane, each contracting the one `a` the plane loads
/// for all of them.
#[test]
fn column_fragments_share_one_lane_run_of_a() {
    Nvfp4::new(2 * WINDOW).columns(2).check();
    Nvfp4::new(WINDOW).columns(4).check();
}

/// **Rows of fragments share one lane run of `b`.** Two and four fragments of rows on one plane,
/// alone and beside a second column, each loading its own rows of `a` in the order of `k` the
/// shared `b` holds.
#[test]
fn row_fragments_share_one_lane_run_of_b() {
    let client = cubecl::test_device().client();
    if skip_without_instruction(&client) {
        return;
    }
    let (rows, _) = fragment_edges(&client, First::Activation);
    Nvfp4::new(2 * WINDOW).rows(2 * rows).check();
    Nvfp4::new(WINDOW).rows(4 * rows).check();
    Nvfp4::new(WINDOW).rows(2 * rows).columns(2).check();
}

/// Fewer rows than a fragment's, one fragment and a grid of them: the units past the product's
/// rows read its last row again, into accumulator rows that drain nowhere.
#[test]
fn a_product_of_fewer_rows_overhangs_its_fragments() {
    Nvfp4::new(2 * WINDOW).rows(3).check();
    Nvfp4::new(2 * WINDOW).rows(3).columns(2).check();
    Nvfp4::new(WINDOW).rows(9).columns(4).check();
}

/// The activation out of a stage in shared memory, which holds the product's rows alone: the
/// units covering rows past them read its last row again rather than past the stage.
#[test]
fn a_staged_activation_of_fewer_rows_than_a_fragment_contracts_in_lane_runs() {
    Nvfp4::new(2 * WINDOW)
        .rows(1)
        .staged(Staged::Activation)
        .check();
    Nvfp4::new(2 * WINDOW)
        .rows(3)
        .columns(2)
        .staged(Staged::Activation)
        .check();
    Nvfp4::new(WINDOW)
        .rows(9)
        .staged(Staged::Activation)
        .check();
    Nvfp4::new(WINDOW).staged(Staged::Activation).check();
}

/// **A weight staged as it is stored decodes at the kernel's element a step at a time.** Out of
/// shared memory the weight's fragment, dequantized at `f16`, loads each instruction step in the
/// instruction's own order, decoding its codes under their scale words as it loads.
#[test]
fn a_staged_nvfp4_weight_dequantizes_a_step_at_a_time() {
    Nvfp4::new(WINDOW).staged(Staged::Both).check();
    Nvfp4::new(3 * WINDOW).staged(Staged::Both).check();
    Nvfp4::new(2 * WINDOW)
        .rows(3)
        .columns(2)
        .staged(Staged::Both)
        .check();
}

/// **A weight staged with its byte scales kept beside it contracts in lane runs.** The stage
/// holds the codes as they are stored and the scales beside them, and the weight's fragments read
/// both in lane runs, as they would straight from the tensor.
#[test]
fn a_staged_nvfp4_weight_under_kept_byte_scales_contracts_in_lane_runs() {
    Nvfp4::new(WINDOW).staged(Staged::BothKept).check();
    Nvfp4::new(2 * WINDOW)
        .columns(2)
        .staged(Staged::BothKept)
        .check();
    Nvfp4::new(2 * WINDOW)
        .rows(3)
        .columns(2)
        .staged(Staged::BothKept)
        .check();
}

#[test]
fn a_tiled_stage_of_an_nvfp4_weight_under_kept_byte_scales_contracts_in_lane_runs() {
    let client = cubecl::test_device().client();
    if skip_without_instruction(&client) {
        return;
    }
    let block = fragment_edges(&client, First::Activation);
    for chunks in [RowChunks::InOrder, RowChunks::Swizzled] {
        let staged = Staged::BothKeptTiled { chunks, block };
        Nvfp4::new(WINDOW).staged(staged).check();
        Nvfp4::new(2 * WINDOW).columns(2).staged(staged).check();
    }
}

/// **A per-tensor scale above the block scales leaves the weight for the sum.** Lane runs convert
/// codes under one level of scales; the per-tensor scale above them is taken out by
/// `Tile::factor` and multiplies the sum once, the weight read straight or out of a stage.
#[test]
fn a_per_tensor_scale_above_lane_runs_scales_the_sum() {
    Nvfp4::new(2 * WINDOW).global(0.375).check();
    Nvfp4::new(WINDOW).rows(3).columns(2).global(1.5).check();
    Nvfp4::new(WINDOW)
        .staged(Staged::Both)
        .global(0.375)
        .check();
}

/// **A per-tensor scale the kernel leaves on the weight is the sum's.** The accumulator opened
/// over the weight under both levels takes the per-tensor scale, and the part of the codes' lift
/// their decode leaves, while the lane runs decode the codes under their `e4m3` block scales
/// alone: read straight, out of a stage that keeps the byte scales beside the codes, and with the
/// weight handed over first.
#[test]
fn a_per_tensor_scale_left_on_an_nvfp4_weight_scales_the_sum_of_its_lane_runs() {
    Nvfp4::new(2 * WINDOW).global_left_to_sum(0.37).check();
    Nvfp4::new(WINDOW)
        .rows(3)
        .columns(2)
        .global_left_to_sum(3.5)
        .check();
    Nvfp4::new(2 * WINDOW)
        .columns(2)
        .staged(Staged::BothKept)
        .global_left_to_sum(0.37)
        .check();
    Nvfp4::new(WINDOW)
        .weight_first()
        .global_left_to_sum(3.5)
        .check();
}

/// **A per-tensor scale left on a weight staged as it is stored is the sum's.** Out of shared
/// memory the weight's fragments decode a step at a time under their scale words alone, and the
/// sum takes the per-tensor scale and the lift the decode leaves.
#[test]
fn a_per_tensor_scale_left_on_a_staged_nvfp4_weight_scales_the_sum_of_its_steps() {
    Nvfp4::new(WINDOW)
        .staged(Staged::Both)
        .global_left_to_sum(0.37)
        .check();
    Nvfp4::new(2 * WINDOW)
        .rows(3)
        .columns(2)
        .staged(Staged::Both)
        .global_left_to_sum(3.5)
        .check();
}

/// **A per-tensor scale left to the sum holds however the weight's fragments load.** Loaded
/// ahead of each instruction out of a stage, and read a word at a time, the decode and the sum
/// split the scales as the sum's opening decided.
#[test]
fn a_per_tensor_scale_left_to_the_sum_holds_however_the_fragments_load() {
    Nvfp4::new(2 * WINDOW)
        .rows(3)
        .columns(2)
        .staged(Staged::BothKept)
        .fragments(FragmentLoads::Ahead { steps_ahead: 0 })
        .global_left_to_sum(0.37)
        .check();
    Nvfp4::new(WINDOW)
        .width_a(4)
        .words(1)
        .global_left_to_sum(3.5)
        .check();
    Nvfp4::new(2 * WINDOW)
        .width_a(1)
        .words(1)
        .global_left_to_sum(0.37)
        .check();
}

/// Each unit's register `i` of instruction role `ident` holds the cells the lane-run map says it
/// does, as `position_of_nth` places them: the run of the unit's part of `k`, and the rows (an
/// `A`) or the column (a `B`) the unit holds. Written to `out` as `(row, k)` pairs per cell.
#[cube(launch)]
fn positions(
    out: &mut [u32],
    #[comptime] ident: MatrixIdent,
    #[comptime] n: usize,
    #[comptime] depth: usize,
) {
    let def = MmaDefinition::<f16, f16, f32>::new(16usize, n, depth);
    let cells = def.elems_per_lane(ident);
    let unit = UNIT_POS_PLANE;
    #[unroll]
    for e in 0..cells {
        let (row, col) = def.position_of_nth(unit, e as u32, ident);
        let at = ((unit as usize) * cells + e) * 2;
        out[at] = row;
        out[at + 1] = col;
    }
}

/// The layout the lane-run map is written for, against the device's own. On `16 × 8 × 16` unit
/// `u` holds quad `u % 4` of `k`, cells `2q + 8p + e` for pair `p` and cell `e` of a register; an
/// `A`'s register `i` row `u / 4 + 8 (i % 2)` and pair `i / 2`, a `B`'s pair `i` and column
/// `u / 4`. On RDNA3's `16 × 16`, sixteen or thirty-two deep, unit `u` holds cell `e` of `k` in
/// order, along row `u % 16` of an `A` or that column of a `B`; on RDNA4's, cell `e` of half
/// `u / 16` of `k`.
#[test]
fn the_lane_run_map_is_the_devices_layout() {
    let client = cubecl::test_device().client();
    if skip_without_instruction(&client) {
        return;
    }
    let (_, n) = fragment_edges(&client, First::Activation);
    let quads = n == 8;
    let map = LaneMap::try_from(client.target_properties())
        .expect("a device offering a lane-run instruction states its lane map");
    let offered = |depth: u32| {
        client
            .properties()
            .features
            .matmul
            .mma
            .iter()
            .any(|config| {
                config.a_type == f16::elem_type_native()
                    && (config.m, config.n, config.k) == (16, n as u32, depth)
            })
    };
    let depths: &[usize] = if quads { &[16] } else { &[16, 32] };
    let cases = depths
        .iter()
        .filter(|&&depth| offered(depth as u32))
        .flat_map(|&depth| [(MatrixIdent::A, depth), (MatrixIdent::B, depth)]);
    for (ident, depth) in cases {
        let cells = match (quads, ident) {
            (true, MatrixIdent::A) => 8usize,
            (true, _) => 4,
            (false, _) => map.values_per_unit(depth),
        };
        let out = client.empty(32 * cells * 2 * 4);
        unsafe {
            positions::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(32),
                BufferArg::from_raw_parts(out.clone(), 32 * cells * 2),
                ident,
                n,
                depth,
            )
        };
        let bytes = client.read_one(out).unwrap();
        let got = u32::from_bytes(&bytes);
        for unit in 0..32u32 {
            let (g, q) = (unit / 4, unit % 4);
            // Units past the sixteen rows hold the next part of `k` where a part is short of it.
            let part = (unit / 16) * cells as u32 % depth as u32;
            for e in 0..cells {
                let (register, cell) = (e / 2, (e % 2) as u32);
                let at = (unit as usize * cells + e) * 2;
                let (row, col) = (got[at], got[at + 1]);
                let (want_row, want_col) = match (quads, ident) {
                    (true, MatrixIdent::A) => (
                        g + 8 * (register as u32 % 2),
                        2 * q + 8 * (register as u32 / 2) + cell,
                    ),
                    (true, _) => (2 * q + 8 * register as u32 + cell, g),
                    (false, MatrixIdent::A) => (unit % 16, part + e as u32),
                    (false, _) => (part + e as u32, unit % 16),
                };
                assert_eq!(
                    (row, col),
                    (want_row, want_col),
                    "{ident:?} {depth} deep, unit {unit}, cell {e}"
                );
            }
        }
    }
}

/// The weight handed over first fills the instruction's `A` and the accumulator's rows lie along
/// its columns; the product still drains into the output as it is laid out, `(m, n)`.
#[test]
fn a_plain_weight_handed_first_contracts_in_lane_runs() {
    check_plain_handed(WINDOW, 8, 8, First::Weight);
    check_plain_handed(2 * WINDOW, 2, 4, First::Weight);
}

/// An NVFP4 weight handed over first decodes its codes into the instruction's `A`, read
/// straight, out of stages under byte scales kept beside the codes, and under a per-tensor scale;
/// a product of fewer rows than the fragment's columns overhangs it. Scales staged as words
/// decode a step at a time, which reads a `B` alone and refuses it.
#[test]
fn an_nvfp4_weight_handed_first_decodes_into_the_left_operand() {
    let weight = Nvfp4::new(2 * WINDOW).weight_first();
    weight.check();
    Nvfp4::new(WINDOW).weight_first().columns(2).check();
    weight.rows(3).check();
    weight.staged(Staged::Activation).check();
    weight.columns(2).staged(Staged::BothKept).check();
    Nvfp4::new(WINDOW).weight_first().global(0.375).check();
}

/// A weight of fewer rows than its fragment's sixteen, handed over first: the units past them
/// read its last row's codes and scales again, as a short activation's do, read straight and out
/// of stages under byte scales kept beside the codes.
#[test]
fn a_short_nvfp4_weight_handed_first_overhangs_the_left_operand() {
    Nvfp4::new(2 * WINDOW).weight_first().weight_rows(5).check();
    Nvfp4::new(WINDOW)
        .weight_first()
        .rows(1)
        .weight_rows(1)
        .check();
    Nvfp4::new(2 * WINDOW)
        .weight_first()
        .rows(3)
        .weight_rows(11)
        .staged(Staged::BothKept)
        .check();
}
