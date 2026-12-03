//! The IR the stage schedules expand to, pinned: each kernel below is expanded through
//! `define()` for a set of stage configurations on stubbed devices, and a hash of its IR is
//! compared with the one recorded. A change that reshapes the schedules without meaning to change
//! a kernel keeps every hash; one that changes a kernel on purpose says which, and why, in
//! [`RECORDED`].
//!
//! The devices are stubs: what the Lowering reads to choose a copy engine and a ring (an async
//! copy engine, a TMA engine and the barrier their copies land on, the shared memory a cube
//! holds) is stated here, not read off the device the test runs on. Their matrix instructions and
//! types are the test device's, the client binds the operands, and a packed operand's binding
//! reads how the device converts its field, so the hashes hold for the device they were recorded
//! on (a gfx1151 under HIP): the test is ignored by default and run with `--ignored` against a
//! change to the schedules. `CUBECL_TILE_RECORD_IR=1` prints the table to
//! record instead of checking it.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use cubecl::ir::features::{MmaConfig, Tma};
use cubecl::ir::{
    DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties, OpaqueType,
    TargetProperties, VectorSize,
};
use cubecl::prelude::*;
use cubecl::profile::TimingMethod;
use cubecl::zspace::shape;
use cubecl_tile::launch::{Delivery, Grid};
use cubecl_tile::stage::{Prefetch, StagedOperands, StepContractor};
use cubecl_tile::*;

use crate::support::TestInput;
use half::f16;

const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);

/// The software instruction the rings' leaves run.
const SOFTWARE_MATMUL: SoftwareMatmul = SoftwareMatmul::with_register_budget(16);

/// `c += a · b` over a walk of `K` whose regions are staged `depth` deep, the next stage waiting
/// where `prefetch` says, each cube's box contracted whole out of each stage.
#[cube(launch, create_dummy_kernel)]
fn ir_ring_pair(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] cubes: Level,
    #[comptime] steps: Level,
    #[comptime] depth: usize,
    #[comptime] prefetch: Prefetch,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space.over(&cubes) {
        let a = a.at(&cube);
        let b = b.at(&cube);
        let c = c.at(&cube);
        let walk = cube.over(&steps);
        let mut stages = Stages::smem(&walk, &a, &b, StageStorage::STRIDED, depth, None);
        stages.walk(walk, prefetch, |slot, region| {
            let mut c_r = c
                .at(region)
                .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
            slot.consume(|a_s, b_s| {
                c_r.mma(a_s, b_s);
            });
        });
    }
}

/// [`ir_ring_pair`] with only `b` staged and `a` read where it lies, each stage contracted a step
/// of `inner` at a time by [`LeafSteps`].
#[cube(launch, create_dummy_kernel)]
fn ir_ring_steps(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] cubes: Level,
    #[comptime] steps: Level,
    #[comptime] inner: Level,
    #[comptime] depth: usize,
    #[comptime] prefetch: Prefetch,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space.over(&cubes) {
        let a = a.at(&cube);
        let b = b.at(&cube);
        let c = c.at(&cube);
        let walk = cube.over(&steps);
        let staged = comptime!(StagedOperands::Rhs);
        let mut stages =
            Stages::smem_staging(&walk, &a, &b, staged, StageStorage::STRIDED, depth, None);
        let contractor = LeafSteps::new(&c, inner.clone());
        stages.walk_steps(walk, prefetch, contractor);
    }
}

/// A stage contracted whole, or a step of `inner` at a time with the lhs read where it lies.
#[derive(CubeType)]
#[allow(dead_code)] // Read through its expand, by the walk.
struct LeafSteps {
    sum: Tile,
    #[cube(comptime)]
    inner: Level,
}

#[cube]
impl LeafSteps {
    fn new(sum: &Tile, #[comptime] inner: Level) -> LeafSteps {
        LeafSteps {
            sum: sum.clone(),
            inner,
        }
    }

    #[allow(dead_code)] // Reached through its expand, from the walk.
    fn contract_whole(&self, stage: &Region, a: &Tile, b: &Tile) {
        let mut sum = self
            .sum
            .at(stage)
            .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
        sum.mma(a, b);
    }

    #[allow(dead_code)] // Reached through its expand, from the walk.
    fn step_count(&self, stage: &Region) -> comptime_type!(usize) {
        let mut count = comptime!(0usize);
        for _ in stage.over(&self.inner).unrolled() {
            comptime!(count += 1);
        }
        comptime!(count)
    }

    #[allow(dead_code)] // Reached through its expand, from the walk.
    fn load_step(&self, stage: &Region, a: &Tile, #[comptime] index: usize) -> Tile {
        let walk = stage.over(&self.inner);
        a.at(&walk.region(index))
    }

    #[allow(dead_code)] // Reached through its expand, from the walk.
    fn contract_step(&self, stage: &Region, b: &Tile, #[comptime] index: usize, held: &Tile) {
        let walk = stage.over(&self.inner);
        let step = walk.region(index);
        let mut sum = self
            .sum
            .at(&step)
            .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
        sum.mma(held, &b.at(&step));
    }
}

impl StepContractor for LeafStepsExpand {
    fn contract_stage(
        &mut self,
        scope: &cubecl::ir::Scope,
        slot: &mut cubecl_tile::stage::SlotExpand<cubecl_tile::stage::OperandPair>,
        region: &RegionExpand,
    ) {
        slot.__expand_consume_method(scope, |scope, a, b| {
            self.__expand_contract_whole_method(scope, region, a, b)
        });
    }

    fn steps(&mut self, scope: &cubecl::ir::Scope, region: &RegionExpand) -> usize {
        self.__expand_step_count_method(scope, region)
    }

    fn load(
        &mut self,
        scope: &cubecl::ir::Scope,
        lhs: &TileExpand,
        _rhs: &TileExpand,
        region: &RegionExpand,
        step: usize,
    ) -> TileExpand {
        self.__expand_load_step_method(scope, region, lhs, step)
    }

    fn contract(
        &mut self,
        scope: &cubecl::ir::Scope,
        _lhs: &TileExpand,
        rhs: &TileExpand,
        region: &RegionExpand,
        step: usize,
        held: TileExpand,
    ) {
        self.__expand_contract_step_method(scope, region, rhs, step, &held)
    }
}

/// A device stub, by what the Lowering reads of it to choose an engine and a ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stub {
    /// No copy engine, no TMA, 64 KiB a cube: an RDNA4-like device, every stage filled by the
    /// units.
    Rdna4,
    /// [`Rdna4`](Stub::Rdna4) with 1.5 KiB a cube: one slot of the small box fits, two do not.
    Rdna4Tight,
    /// An async copy engine, a TMA engine and the barrier their copies land on, 227 KiB a cube:
    /// an H100-like device.
    H100,
}

impl Stub {
    /// The properties a kernel expands against.
    pub(crate) fn properties(self) -> Arc<DeviceProperties> {
        let shared = match self {
            Stub::Rdna4 => 64 * 1024,
            Stub::Rdna4Tight => 1536,
            Stub::H100 => 227 * 1024,
        };
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 32,
            max_shared_memory_size: shared,
            max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        };
        // The matrix instructions and types are the test device's: a decoded stage's planes
        // contract it through one. The engines are the stub's.
        let mut features = cubecl::test_device().client().properties().features.clone();
        // An 8 × 8 × 8 fragment over halves summed in `f32`, which the decoded stage's planes
        // contract through, whether or not the test device has one.
        let (f16, f32) = (f16::elem_type_native(), f32::elem_type_native());
        features.matmul.cmma.insert(MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: f32,
            m: 8,
            n: 8,
            k: 8,
        });
        features.copy_async = self == Stub::H100;
        features.tma.clear();
        features.types.opaque.remove(&OpaqueType::Barrier);
        if self == Stub::H100 {
            features.tma.insert(Tma::Base);
            features.types.opaque.insert(OpaqueType::Barrier);
        }
        Arc::new(DeviceProperties::new(
            features,
            MemoryDeviceProperties::new(u64::MAX, 256),
            hardware,
            TimingMethod::Device,
            DeviceIdentity {
                name: format!("{self:?}"),
                fingerprint: format!("{self:?}"),
                physical: None,
            },
        ))
    }
}

/// The hash of `kernel`'s IR, its entrypoint's name (which hashes its comptime arguments) cut
/// back to `base`, the kernel function's own name.
pub(crate) fn ir_hash(kernel: &impl CubeKernel, base: &str) -> u64 {
    let text = kernel.define().body.to_string();
    let text = strip_entrypoint_suffix(&text, base);
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

/// `text` with every `{base}_xxxxxxxx` (an entrypoint name) written `{base}`.
fn strip_entrypoint_suffix(text: &str, base: &str) -> String {
    let pattern = format!("{base}_");
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(&pattern) {
        out.push_str(&rest[..at + base.len()]);
        let after = &rest[at + pattern.len()..];
        let hex = after
            .chars()
            .take(8)
            .take_while(char::is_ascii_hexdigit)
            .count();
        rest = if hex == 8 {
            &after[8..]
        } else {
            &rest[at + base.len()..]
        };
    }
    out.push_str(rest);
    out
}

/// The box a ring stages: `edge` along `M` and `N`, `depth` along `K` a region, `regions` regions,
/// on a cube of `units` units, every operand read in lines `width` wide.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Box {
    pub edge: usize,
    pub depth: usize,
    pub regions: usize,
    pub units: u32,
    pub width: usize,
}

impl Box {
    /// A 16 × 16 box, 16 deep a region, four regions: each unit fetches a line of each stage, far
    /// within the 64 registers a fill may hold.
    pub(crate) const SMALL: Self = Self {
        edge: 16,
        depth: 16,
        regions: 4,
        units: 64,
        width: 8,
    };
    /// A 64 × 64 box, 128 deep a region: each unit fetches 64 registers of each stage, past the 64
    /// both may hold together.
    pub(crate) const BIG: Self = Self {
        edge: 64,
        depth: 128,
        regions: 4,
        units: 64,
        width: 8,
    };
}

/// How a test binds the ring's staged operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Binding {
    /// As the launch binds them.
    Derived,
    /// Moved by the async copy engine, the caller says.
    AsyncCopy,
}

/// The launch, the bound `a`, `b` and `c` of `boxed` in `f16`, the walk's cube and step levels and,
/// for a step-wise contraction, the level of its steps (half a region deep).
fn ring_operands(
    client: &Client,
    boxed: Box,
    binding: Binding,
) -> (Launcher, [TileTensorLaunch; 3], Level, Level, Level) {
    let (edge, depth) = (boxed.edge, boxed.depth);
    let k = depth * boxed.regions;
    let levels = Levels::leaf(&[(M, edge), (N, edge), (K, depth / 2)])
        .walk(&[(K, 2)])
        .walk_every(&[K])
        .cubes(&[M, N])
        .build();
    let space = Space::new(&[(M, edge), (N, edge), (K, k)]);
    let partitioning = Partitioning::new(space.clone(), levels);
    let grid = Grid::Stated {
        cube_count: partitioning.cube_count(),
        cube_dim: CubeDim::new_1d(boxed.units),
    };
    let launcher = Launcher::new(client, partitioning, &space, grid).unwrap();
    let f16 = f16::elem_type_native();
    let tensor = |rows: usize, cols: usize| {
        TestInput::builder(client.clone(), shape![rows, cols])
            .dtype(f16)
            .zeros()
            .generate_without_host_data()
    };
    let (a, b, c) = (tensor(edge, k), tensor(k, edge), tensor(edge, edge));
    let bind = |handle: &cubecl::std::tensor::TensorHandle, dims: &'static [Dimension], staged| {
        let arg = launcher
            .arg(handle.clone().binding(), f16)
            .dimensions(dims)
            .vectorize(boxed.width);
        match (binding, staged) {
            (Binding::AsyncCopy, true) => arg.delivery(Delivery::AsyncPerUnit),
            _ => arg,
        }
        .build()
        .unwrap()
        .arg()
    };
    let args = [
        bind(&a, &[M, K], true),
        bind(&b, &[K, N], true),
        bind(&c, &[M, N], false),
    ];
    let partitioning = launcher.partitioning();
    let (cubes, steps, inner) = (
        partitioning.level(0),
        partitioning.level(1),
        partitioning.level(2),
    );
    (launcher, args, cubes, steps, inner)
}

/// The IR hash of [`ir_ring_pair`] over `boxed`, `depth` slots under `prefetch`, on `stub`.
fn ring_pair_hash(
    stub: Stub,
    boxed: Box,
    binding: Binding,
    depth: usize,
    prefetch: Prefetch,
) -> u64 {
    let client = cubecl::test_device().client();
    let (launcher, [a, b, c], cubes, steps, _) = ring_operands(&client, boxed, binding);
    let kernel = ir_ring_pair::create_dummy_kernel(
        stub.properties(),
        Arc::new(TargetProperties::default()),
        launcher.cube_count(),
        launcher.cube_dim(),
        a,
        b,
        c,
        launcher.partitioning_arg(),
        cubes,
        steps,
        depth,
        prefetch,
    );
    ir_hash(&kernel, "ir_ring_pair")
}

/// The IR hash of [`ir_ring_steps`] over `boxed`, `depth` slots under `prefetch`, on `stub`.
fn ring_steps_hash(stub: Stub, boxed: Box, depth: usize, prefetch: Prefetch) -> u64 {
    let client = cubecl::test_device().client();
    let (launcher, [a, b, c], cubes, steps, inner) =
        ring_operands(&client, boxed, Binding::Derived);
    let kernel = ir_ring_steps::create_dummy_kernel(
        stub.properties(),
        Arc::new(TargetProperties::default()),
        launcher.cube_count(),
        launcher.cube_dim(),
        a,
        b,
        c,
        launcher.partitioning_arg(),
        cubes,
        steps,
        inner,
        depth,
        prefetch,
    );
    ir_hash(&kernel, "ir_ring_steps")
}

/// Which kernel a row expands.
#[derive(Clone, Copy, Debug)]
enum Kernel {
    /// [`ir_ring_pair`], both operands `f16` and staged.
    Pair(Box, Binding),
    /// [`ir_ring_steps`], the rhs staged, the lhs read where it lies.
    Steps(Box),
    /// An NVFP4 weight decoded by the fill beside an `f16` activation
    /// ([`super::scaled::staged_stepped_ir_hash`]).
    Decoded,
}

/// One configuration: the kernel, the device, the slots and where the next stage waits.
#[derive(Clone, Copy, Debug)]
struct Row {
    name: &'static str,
    kernel: Kernel,
    stub: Stub,
    depth: usize,
    prefetch: Prefetch,
}

impl Row {
    fn hash(&self) -> u64 {
        match self.kernel {
            Kernel::Pair(boxed, binding) => {
                ring_pair_hash(self.stub, boxed, binding, self.depth, self.prefetch)
            }
            Kernel::Steps(boxed) => ring_steps_hash(self.stub, boxed, self.depth, self.prefetch),
            Kernel::Decoded => {
                super::scaled::staged_stepped_ir_hash(self.stub, self.depth, self.prefetch)
            }
        }
    }
}

const fn row(
    name: &'static str,
    kernel: Kernel,
    stub: Stub,
    depth: usize,
    prefetch: Prefetch,
) -> Row {
    Row {
        name,
        kernel,
        stub,
        depth,
        prefetch,
    }
}

const SMALL: Kernel = Kernel::Pair(Box::SMALL, Binding::Derived);
const BIG: Kernel = Kernel::Pair(Box::BIG, Binding::Derived);
const SMALL_ASYNC: Kernel = Kernel::Pair(Box::SMALL, Binding::AsyncCopy);
const STEPS: Kernel = Kernel::Steps(Box::SMALL);

/// Every configuration pinned, by name.
const ROWS: &[Row] = &[
    row(
        "units_small_slots_1",
        SMALL,
        Stub::Rdna4,
        1,
        Prefetch::InSlots,
    ),
    row(
        "units_small_slots_2",
        SMALL,
        Stub::Rdna4,
        2,
        Prefetch::InSlots,
    ),
    row(
        "units_small_slots_3",
        SMALL,
        Stub::Rdna4,
        3,
        Prefetch::InSlots,
    ),
    row(
        "units_small_registers_1",
        SMALL,
        Stub::Rdna4,
        1,
        Prefetch::InRegisters,
    ),
    row(
        "units_small_registers_2",
        SMALL,
        Stub::Rdna4,
        2,
        Prefetch::InRegisters,
    ),
    row(
        "units_small_tight_slots_1",
        SMALL,
        Stub::Rdna4Tight,
        1,
        Prefetch::InSlots,
    ),
    row(
        "units_small_tight_registers_1",
        SMALL,
        Stub::Rdna4Tight,
        1,
        Prefetch::InRegisters,
    ),
    row("units_big_slots_1", BIG, Stub::Rdna4, 1, Prefetch::InSlots),
    row("units_big_slots_2", BIG, Stub::Rdna4, 2, Prefetch::InSlots),
    row(
        "units_big_registers_1",
        BIG,
        Stub::Rdna4,
        1,
        Prefetch::InRegisters,
    ),
    row(
        "units_big_registers_2",
        BIG,
        Stub::Rdna4,
        2,
        Prefetch::InRegisters,
    ),
    row(
        "async_small_slots_1",
        SMALL_ASYNC,
        Stub::H100,
        1,
        Prefetch::InSlots,
    ),
    row(
        "async_small_slots_2",
        SMALL_ASYNC,
        Stub::H100,
        2,
        Prefetch::InSlots,
    ),
    row(
        "async_small_slots_3",
        SMALL_ASYNC,
        Stub::H100,
        3,
        Prefetch::InSlots,
    ),
    row(
        "h100_units_small_slots_1",
        SMALL,
        Stub::H100,
        1,
        Prefetch::InSlots,
    ),
    row(
        "h100_units_small_slots_2",
        SMALL,
        Stub::H100,
        2,
        Prefetch::InSlots,
    ),
    row(
        "h100_units_small_registers_2",
        SMALL,
        Stub::H100,
        2,
        Prefetch::InRegisters,
    ),
    row("steps_slots_1", STEPS, Stub::Rdna4, 1, Prefetch::InSlots),
    row("steps_ahead_1", STEPS, Stub::Rdna4, 1, Prefetch::StepAhead),
    row(
        "decoded_slots_1",
        Kernel::Decoded,
        Stub::Rdna4,
        1,
        Prefetch::InSlots,
    ),
    row(
        "decoded_registers_1",
        Kernel::Decoded,
        Stub::Rdna4,
        1,
        Prefetch::InRegisters,
    ),
    row(
        "decoded_registers_2",
        Kernel::Decoded,
        Stub::Rdna4,
        2,
        Prefetch::InRegisters,
    ),
];

/// The hash each row's IR had when it was recorded, by name.
const RECORDED: &[(&str, u64)] = &[
    ("units_small_slots_1", 0x6162dfdb3da389f8),
    ("units_small_slots_2", 0x8ec9ce62eb04cf0f),
    ("units_small_slots_3", 0xf7992da4b125be81),
    ("units_small_registers_1", 0x52aadc56951a760b),
    ("units_small_registers_2", 0xb3fbfa94f34d1d66),
    ("units_small_tight_slots_1", 0x6162dfdb3da389f8),
    ("units_small_tight_registers_1", 0x52aadc56951a760b),
    ("units_big_slots_1", 0xd53fa1ab0f1d9f6e),
    ("units_big_slots_2", 0x9293a64292a9d129),
    ("units_big_registers_1", 0xd53fa1ab0f1d9f6e),
    ("units_big_registers_2", 0x9293a64292a9d129),
    ("async_small_slots_1", 0xcb2f2f6159d46c19),
    ("async_small_slots_2", 0x959d30472c7c62eb),
    ("async_small_slots_3", 0x8d852c6a4c7511fe),
    ("h100_units_small_slots_1", 0x6162dfdb3da389f8),
    ("h100_units_small_slots_2", 0x8ec9ce62eb04cf0f),
    ("h100_units_small_registers_2", 0xb3fbfa94f34d1d66),
    ("steps_slots_1", 0xe5aeb4d4ee74dda6),
    ("steps_ahead_1", 0xb1c716cb2b740f61),
    ("decoded_slots_1", 0xd80a90b2d3d6aaa1),
    ("decoded_registers_1", 0x922bd5e8e1f8c8f6),
    ("decoded_registers_2", 0x528b5032383ea4ed),
];

/// Every row's IR hashes as recorded.
#[test]
#[ignore = "pins the stage schedules' IR as recorded on the HIP runtime; run with --ignored"]
fn the_stage_schedules_expand_to_the_recorded_ir() {
    let recording = std::env::var("CUBECL_TILE_RECORD_IR").is_ok_and(|value| value == "1");
    let mut mismatches = Vec::new();
    for row in ROWS {
        let hash = row.hash();
        if recording {
            println!("    (\"{}\", 0x{hash:016x}),", row.name);
            continue;
        }
        let recorded = RECORDED
            .iter()
            .find(|(name, _)| *name == row.name)
            .unwrap_or_else(|| panic!("no hash recorded for {}", row.name))
            .1;
        if hash != recorded {
            mismatches.push(format!(
                "{}: 0x{hash:016x}, recorded 0x{recorded:016x}",
                row.name
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "IR changed:\n{}",
        mismatches.join("\n")
    );
}

/// An entrypoint's name hashes its comptime arguments, which a refactor may restate without
/// changing the kernel.
#[test]
fn an_entrypoint_suffix_is_cut_back_to_its_kernel_name() {
    assert_eq!(
        strip_entrypoint_suffix(
            "func @ir_ring_pair_0a1b2c3d() ir_ring_pair_x",
            "ir_ring_pair"
        ),
        "func @ir_ring_pair() ir_ring_pair_x"
    );
}
