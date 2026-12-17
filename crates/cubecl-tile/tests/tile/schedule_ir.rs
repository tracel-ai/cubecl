//! The IR the stage schedules expand to, pinned: each kernel below is expanded through
//! `define()` for a set of stage configurations on stubbed devices, and a hash of its IR is
//! compared with the one recorded. A change that reshapes the schedules without meaning to change
//! a kernel keeps every hash; one that changes a kernel on purpose says which, and why, in
//! [`ROWS`]: each row names the hash the schedules expanded it to before stages in flight were
//! counted apart from the copy engine ([`BASELINE`]), and whether it keeps it. The fragment rows
//! pin how a manual mma loads its fragments, through `ldmatrix` or each unit's own reads, on a
//! CUDA-like and an RDNA4-like stub ([`FragmentStub`]), recorded before the copy engine was
//! chosen per move.
//!
//! The devices are stubs: what the Lowering reads to choose a copy engine and a ring (an async
//! copy engine, a TMA engine and the barrier their copies land on, the shared memory a cube
//! holds) is stated here, not read off the device the test runs on. Their matrix instructions and
//! types are the test device's, the client binds the operands, and a packed operand's binding
//! reads how the device converts its field, so the hashes hold for the device they were recorded
//! on (a gfx1151 under HIP): the test is ignored by default and run with `--ignored` against a
//! change to the schedules. `CUBECL_TILE_RECORD_IR=1` prints the table to
//! record instead of checking it, `CUBECL_TILE_ROW=<name>` expands that row alone, and
//! `CUBECL_TILE_DUMP_IR=<path>` writes the IR last hashed there, to diff against another tree's.
//! The hash reads the IR's text, its values' names and numbers with it: a change that only
//! renames them (the schedules written as `#[cube]` code name the constants they bind) re-records
//! each hash it moved, in both tables, once the dumps of every row show the same operations.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
use cubecl::ir::features::{MmaConfig, Tma};
use cubecl::ir::{
    DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties, MmaLanes,
    MmaProperties, OpaqueType, TargetProperties, VectorSize,
};
use cubecl::prelude::*;
use cubecl::profile::TimingMethod;
use cubecl::zspace::shape;
use cubecl_tile::launch::Grid;
use cubecl_tile::stage::{
    RingRoom, RingShape, StagedOperands, StepContractor, StepContractorExpand,
};
use cubecl_tile::*;

use crate::support::TestInput;
use half::f16;

const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);

/// The software instruction the rings' leaves run.
const SOFTWARE_MATMUL: SoftwareMatmul = SoftwareMatmul::with_register_budget(16);

/// `c += a · b` over a walk of `K`, `depth` of its stages in flight, each cube's box contracted
/// whole out of each stage.
#[cube(launch, create_dummy_kernel)]
fn ir_ring_pair(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] cubes: Level,
    #[comptime] steps: Level,
    #[comptime] depth: usize,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space.over(&cubes) {
        let a = a.at(&cube);
        let b = b.at(&cube);
        let c = c.at(&cube);
        let walk = cube.over(&steps);
        let pipelining = comptime!(crate::support::in_flight(depth));
        let mut stages = Stages::smem(&walk, &a, &b, StageStorage::STRIDED, pipelining, None);
        stages.walk(walk, |slot, region| {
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
        let pipelining = comptime!(crate::support::in_flight(depth));
        let mut stages = Stages::smem_staging(
            &walk,
            &a,
            &b,
            staged,
            StageStorage::STRIDED,
            pipelining,
            None,
        );
        let contractor = LeafSteps::new(&c, inner.clone());
        stages.walk_steps::<LeafSteps>(walk, contractor);
    }
}

/// `lhs · rhs`, the stage at `region`, added into `sum` at `region`.
#[cube]
fn contract_whole(sum: &Tile, region: &Region, lhs: &Tile, rhs: &Tile) {
    let mut sum = sum
        .at(region)
        .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
    sum.mma(lhs, rhs);
}

/// A stage contracted whole, or a step of `inner` at a time with the lhs read where it lies.
#[derive(CubeType)]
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
}

#[cube]
impl StepContractor for LeafSteps {
    fn contract_stage(&self, region: &Region, lhs: &Tile, rhs: &Tile) {
        contract_whole(&self.sum, region, lhs, rhs);
    }

    fn steps(&self, region: &Region) -> comptime_type!(usize) {
        let mut count = comptime!(0usize);
        for _ in region.over(&self.inner).unrolled() {
            comptime!(count += 1);
        }
        comptime!(count)
    }

    fn load(&self, region: &Region, lhs: &Tile, _rhs: &Tile, #[comptime] step: usize) -> Tile {
        let walk = region.over(&self.inner);
        lhs.at(&walk.region(step))
    }

    fn contract(
        &self,
        region: &Region,
        _lhs: &Tile,
        rhs: &Tile,
        #[comptime] step: usize,
        held: &Tile,
    ) {
        let walk = region.over(&self.inner);
        let step = walk.region(step);
        let mut sum = self
            .sum
            .at(&step)
            .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
        sum.mma(held, &rhs.at(&step));
    }
}

/// [`ir_ring_pair`] walked by [`walk_steps`](Stages::walk_steps), both operands staged.
#[cube(launch, create_dummy_kernel)]
fn ir_ring_both_steps(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] cubes: Level,
    #[comptime] steps: Level,
    #[comptime] depth: usize,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space.over(&cubes) {
        let a = a.at(&cube);
        let b = b.at(&cube);
        let c = c.at(&cube);
        let walk = cube.over(&steps);
        let pipelining = comptime!(crate::support::in_flight(depth));
        let mut stages = Stages::smem(&walk, &a, &b, StageStorage::STRIDED, pipelining, None);
        let contractor = WholeStages::new(&c);
        stages.walk_steps::<WholeStages>(walk, contractor);
    }
}

/// A stage contracted whole, and never step by step: the stages hold both operands, so no step
/// has an operand read where it lies to load ahead.
#[derive(CubeType)]
struct WholeStages {
    sum: Tile,
}

#[cube]
impl WholeStages {
    fn new(sum: &Tile) -> WholeStages {
        WholeStages { sum: sum.clone() }
    }
}

const BOTH_STAGED: &str = "a walk staging both operands reads none where it lies";

#[cube]
impl StepContractor for WholeStages {
    fn contract_stage(&self, region: &Region, lhs: &Tile, rhs: &Tile) {
        contract_whole(&self.sum, region, lhs, rhs);
    }

    fn steps(&self, _region: &Region) -> comptime_type!(usize) {
        intrinsic!(|_| panic!("{BOTH_STAGED}"))
    }

    fn load(&self, _region: &Region, _lhs: &Tile, _rhs: &Tile, #[comptime] _step: usize) -> Tile {
        intrinsic!(|_| panic!("{BOTH_STAGED}"))
    }

    fn contract(
        &self,
        _region: &Region,
        _lhs: &Tile,
        _rhs: &Tile,
        #[comptime] _step: usize,
        _held: &Tile,
    ) {
        intrinsic!(|_| panic!("{BOTH_STAGED}"))
    }
}

/// A walk of steps over stages holding both operands contracts each stage whole however many
/// are in flight: it has no operand read where it lies to load a step ahead.
#[test]
fn a_walk_of_steps_staging_both_operands_contracts_each_stage_whole() {
    let client = cubecl::test_device().client();
    // Sixteen units, the most a cube of the CPU runtime holds: the test reads only the expansion.
    let boxed = Box {
        units: 16,
        ..Box::SMALL
    };
    for depth in [1, 2, 3] {
        let (launcher, [a, b, c], cubes, steps, _) = ring_operands(&client, boxed);
        let kernel = ir_ring_both_steps::create_dummy_kernel(
            Stub::Rdna4.properties(),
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
        );
        kernel.define();
    }
}

/// `Stages::smem_factors` lays out its ring in `room` when stated and in the built stage against
/// the device's shared memory otherwise, asserting that the resulting ring matches `expected`.
#[cube(launch, create_dummy_kernel)]
fn ir_ring_factors_room(
    a: &TileTensor<'_>,
    b: &TileTensor<'_>,
    c: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] cubes: Level,
    #[comptime] steps: Level,
    #[comptime] depth: usize,
    #[comptime] room: Option<RingRoom>,
    #[comptime] expected: RingShape,
) {
    let a = a.tile(&space);
    let b = b.tile(&space);
    let c = c.tile_mut(&space);
    for cube in space.over(&cubes) {
        let a = a.at(&cube);
        let b = b.at(&cube);
        let c = c.at(&cube);
        let walk = cube.over(&steps);
        let pipelining = comptime!(crate::support::in_flight(depth));
        let mut stages = Stages::smem_factors(
            &walk,
            &a,
            &b,
            comptime!(StagedOperands::Both),
            K,
            StageStorage::STRIDED,
            pipelining,
            room,
            None,
        );
        let ring = stages.ring();
        comptime!(assert_eq!(ring, expected));
        stages.walk(walk, |slot, region| {
            let mut c_r = c
                .at(region)
                .accumulating(SOFTWARE_MATMUL, Semiring::SumProd);
            slot.consume(|a_s, b_s| {
                c_r.mma(a_s, b_s);
            });
        });
    }
}

/// `Stages::smem_factors` honors a stated `RingRoom` even when the stage it builds would fit two
/// slots in the device's whole shared memory.
#[test]
fn smem_factors_lays_out_its_ring_in_a_stated_room() {
    let client = cubecl::test_device().client();
    let boxed = Box {
        units: 16,
        ..Box::SMALL
    };
    let one_slot = RingRoom {
        stage_bytes: 36864,
        budget_bytes: 64 * 1024 - 4,
    };
    for (room, expected) in [
        (
            None,
            RingShape {
                in_flight: 2,
                slot_count: 2,
                held: true,
            },
        ),
        (
            Some(one_slot),
            RingShape {
                in_flight: 2,
                slot_count: 1,
                held: true,
            },
        ),
    ] {
        let (launcher, [a, b, c], cubes, steps, _) = ring_operands(&client, boxed);
        let kernel = ir_ring_factors_room::create_dummy_kernel(
            Stub::Rdna4.properties(),
            Arc::new(TargetProperties::default()),
            launcher.cube_count(),
            launcher.cube_dim(),
            a,
            b,
            c,
            launcher.partitioning_arg(),
            cubes,
            steps,
            2,
            room,
            expected,
        );
        kernel.define();
    }
}

/// A device stub, by what the Lowering reads of it to choose an engine and a ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stub {
    /// No copy engine, no TMA, 64 KiB a cube: an RDNA4-like device, every stage filled by the
    /// units.
    Rdna4,
    /// [`Rdna4`](Stub::Rdna4) with 1.5 KiB a cube: one slot of the small box fits, two do not,
    /// and two stages of the decoded weight do not either.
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
        let max_unit_register_count = match self {
            Stub::Rdna4 | Stub::Rdna4Tight => Some(256),
            Stub::H100 => Some(255),
        };
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count,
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

/// A device and target stub a manual mma's fragment loads expand against: the [`Stub::Rdna4`]
/// device with no copy engine, offering only the manual mma of its shape over halves summed in
/// `f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FragmentStub {
    /// A `16 × 8 × 16` mma over the `mma.sync` lanes, and `ldmatrix` for halves.
    Cuda,
    /// A `16 × 16 × 16` mma over RDNA4's lanes, and no `ldmatrix`.
    Rdna4,
}

impl FragmentStub {
    /// The instruction shape the stub offers, `m × n × k`.
    pub(crate) fn shape(self) -> [usize; 3] {
        match self {
            FragmentStub::Cuda => [16, 8, 16],
            FragmentStub::Rdna4 => [16, 16, 16],
        }
    }

    /// The properties a kernel expands against.
    pub(crate) fn properties(self) -> Arc<DeviceProperties> {
        let mut device = (*Stub::Rdna4.properties()).clone();
        let matmul = &mut device.features.matmul;
        let (f16, f32) = (f16::elem_type_native(), f32::elem_type_native());
        let [m, n, k] = self.shape().map(|edge| edge as u32);
        matmul.cmma.clear();
        matmul.mma.clear();
        matmul.ldmatrix.clear();
        matmul.ldmatrix_forms.clear();
        matmul.mma.insert(MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: f32,
            m,
            n,
            k,
        });
        if self == FragmentStub::Cuda {
            matmul.ldmatrix.insert(f16);
        }
        Arc::new(device)
    }

    /// The target a kernel expands for.
    pub(crate) fn target(self) -> Arc<TargetProperties> {
        let mma = match self {
            FragmentStub::Cuda => MmaProperties {
                lanes: MmaLanes::MmaSync,
                ..MmaProperties::default()
            },
            FragmentStub::Rdna4 => AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties(),
        };
        Arc::new(TargetProperties { mma })
    }
}

/// The hash of `kernel`'s IR, its entrypoint's name (which hashes its comptime arguments) cut
/// back to `base`, the kernel function's own name.
pub(crate) fn ir_hash(kernel: &impl CubeKernel, base: &str) -> u64 {
    let text = kernel.define().body.to_string();
    let text = strip_entrypoint_suffix(&text, base);
    if let Ok(path) = std::env::var("CUBECL_TILE_DUMP_IR") {
        std::fs::write(path, &text).unwrap();
    }
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

/// `text` with every name that starts `{base}` and ends `_xxxxxxxx` (an entrypoint's, its generic
/// arguments between) cut back to the name without those eight hex digits.
fn strip_entrypoint_suffix(text: &str, base: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(base) {
        let name_end = rest[at..]
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(rest.len(), |end| at + end);
        let name = &rest[at..name_end];
        let hashed = name.len() >= base.len() + 9
            && name.as_bytes()[name.len() - 9] == b'_'
            && name[name.len() - 8..]
                .chars()
                .all(|c| c.is_ascii_hexdigit());
        out.push_str(&rest[..at]);
        out.push_str(if hashed {
            &name[..name.len() - 9]
        } else {
            name
        });
        rest = &rest[name_end..];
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

/// The launch, the bound `a`, `b` and `c` of `boxed` in `f16`, the walk's cube and step levels and,
/// for a step-wise contraction, the level of its steps (half a region deep).
fn ring_operands(
    client: &Client,
    boxed: Box,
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
    let bind = |handle: &cubecl::std::tensor::TensorHandle, dims: &'static [Dimension]| {
        launcher
            .arg(handle.clone().binding(), f16)
            .dimensions(dims)
            .vectorize(boxed.width)
            .build()
            .unwrap()
            .arg()
    };
    let args = [bind(&a, &[M, K]), bind(&b, &[K, N]), bind(&c, &[M, N])];
    let partitioning = launcher.partitioning();
    let (cubes, steps, inner) = (
        partitioning.level(0),
        partitioning.level(1),
        partitioning.level(2),
    );
    (launcher, args, cubes, steps, inner)
}

/// The IR hash of [`ir_ring_pair`] over `boxed`, `depth` stages in flight, on `stub`.
fn ring_pair_hash(stub: Stub, boxed: Box, depth: usize) -> u64 {
    let client = cubecl::test_device().client();
    let (launcher, [a, b, c], cubes, steps, _) = ring_operands(&client, boxed);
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
    );
    ir_hash(&kernel, "ir_ring_pair")
}

/// The IR hash of [`ir_ring_steps`] over `boxed`, `depth` stages in flight, on `stub`.
fn ring_steps_hash(stub: Stub, boxed: Box, depth: usize) -> u64 {
    let client = cubecl::test_device().client();
    let (launcher, [a, b, c], cubes, steps, inner) = ring_operands(&client, boxed);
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
    );
    ir_hash(&kernel, "ir_ring_steps")
}

/// Which kernel a row expands.
#[derive(Clone, Copy, Debug)]
enum Kernel {
    /// [`ir_ring_pair`], both operands `f16` and staged.
    Pair(Box),
    /// [`ir_ring_steps`], the rhs staged, the lhs read where it lies.
    Steps(Box),
    /// An NVFP4 weight decoded by the fill beside an `f16` activation
    /// ([`super::scaled::staged_stepped_ir_hash`]).
    Decoded,
    /// A manual mma's fragments loaded on `stub`, out of a stage or, where `global`, out of the
    /// global tiles ([`super::row_chunks::fragment_ir_hash`]); the row's own stub and stages in
    /// flight are not read.
    Fragment { stub: FragmentStub, global: bool },
}

/// What a row's IR is to the baseline's ([`BASELINE`]).
#[derive(Clone, Copy, Debug)]
enum Expect {
    /// The row's own baseline hash: the refactor keeps the kernel.
    Kept,
    /// The baseline hash of the row named: the kernel is the one that configuration expanded to,
    /// for the reason given.
    AsBaseline(&'static str, &'static str),
    /// A kernel no baseline configuration expanded to, for the reason given.
    Changed(&'static str),
    /// A configuration the baseline did not pin, for the reason given: only its recorded hash
    /// holds it.
    Added(&'static str),
}

impl Expect {
    /// Why the row's IR is what it is to the baseline's.
    fn reason(&self) -> &'static str {
        match self {
            Expect::Kept => "kept",
            Expect::AsBaseline(_, why) | Expect::Changed(why) | Expect::Added(why) => why,
        }
    }
}

/// One configuration: the kernel, the device and the stages in flight, under the name of the
/// baseline row it was, and what its IR is to the baseline's.
#[derive(Clone, Copy, Debug)]
struct Row {
    name: &'static str,
    kernel: Kernel,
    stub: Stub,
    in_flight: usize,
    expect: Expect,
}

impl Row {
    fn hash(&self) -> u64 {
        match self.kernel {
            Kernel::Pair(boxed) => ring_pair_hash(self.stub, boxed, self.in_flight),
            Kernel::Steps(boxed) => ring_steps_hash(self.stub, boxed, self.in_flight),
            Kernel::Decoded => super::scaled::staged_stepped_ir_hash(self.stub, self.in_flight),
            Kernel::Fragment { stub, global } => super::row_chunks::fragment_ir_hash(
                stub.properties(),
                stub.target(),
                stub.shape(),
                global,
            ),
        }
    }
}

const fn row(
    name: &'static str,
    kernel: Kernel,
    stub: Stub,
    in_flight: usize,
    expect: Expect,
) -> Row {
    Row {
        name,
        kernel,
        stub,
        in_flight,
        expect,
    }
}

const SMALL: Kernel = Kernel::Pair(Box::SMALL);
const BIG: Kernel = Kernel::Pair(Box::BIG);
const STEPS: Kernel = Kernel::Steps(Box::SMALL);

/// Two in flight hold the next stage in registers behind two slots where the units fill them.
const HELD_IN_TWO_SLOTS: &str = "two in flight, the units filling: the next stage is held in \
                                 registers behind two slots, the old register prefetch two deep";
/// Two in flight of a decoding fill wait in slots where both fit.
const DECODED_IN_SLOTS: &str = "a decoding fill waits in slots where its stages in flight fit";
/// Two in flight of a decoding fill whose two slots do not fit hold the next stage in registers.
const DECODED_HELD: &str = "a decoding fill whose stages in flight do not fit holds the next \
                            stage in registers behind one slot";
/// The device has a copy engine, which the Lowering now chooses for a stage copied as it lies.
const CHOSEN_ENGINE: &str = "the device has the copy engine, which the Lowering chooses for a \
                             stage copied as it lies; it was the binding's to state";

/// Every configuration pinned, under the name it had in the baseline.
const ROWS: &[Row] = &[
    row("units_small_slots_1", SMALL, Stub::Rdna4, 1, Expect::Kept),
    row(
        "units_small_slots_2",
        SMALL,
        Stub::Rdna4,
        2,
        Expect::AsBaseline("units_small_registers_2", HELD_IN_TWO_SLOTS),
    ),
    row(
        "units_small_slots_3",
        SMALL,
        Stub::Rdna4,
        3,
        Expect::Changed("three in flight hold two stages in two register buffers behind two slots"),
    ),
    row(
        "units_small_registers_1",
        SMALL,
        Stub::Rdna4,
        2,
        Expect::AsBaseline("units_small_registers_2", HELD_IN_TWO_SLOTS),
    ),
    row(
        "units_small_registers_2",
        SMALL,
        Stub::Rdna4,
        2,
        Expect::Kept,
    ),
    row(
        "units_small_tight_slots_1",
        SMALL,
        Stub::Rdna4Tight,
        1,
        Expect::Kept,
    ),
    row(
        "units_small_tight_registers_1",
        SMALL,
        Stub::Rdna4Tight,
        2,
        Expect::Kept,
    ),
    row("units_big_slots_1", BIG, Stub::Rdna4, 1, Expect::Kept),
    row(
        "units_big_slots_2",
        BIG,
        Stub::Rdna4,
        2,
        Expect::Changed(
            "a fill past 64 registers is held in registers with two in flight: no register \
             budget past one in flight",
        ),
    ),
    row(
        "units_big_registers_1",
        BIG,
        Stub::Rdna4,
        2,
        Expect::Changed(
            "a fill past 64 registers is held in registers with two in flight: no register \
             budget past one in flight",
        ),
    ),
    row(
        "units_big_registers_2",
        BIG,
        Stub::Rdna4,
        2,
        Expect::Changed(
            "a fill past 64 registers is held in registers with two in flight: no register \
             budget past one in flight",
        ),
    ),
    row("async_small_slots_1", SMALL, Stub::H100, 1, Expect::Kept),
    row("async_small_slots_2", SMALL, Stub::H100, 2, Expect::Kept),
    row("async_small_slots_3", SMALL, Stub::H100, 3, Expect::Kept),
    row(
        "h100_units_small_slots_1",
        SMALL,
        Stub::H100,
        1,
        Expect::AsBaseline("async_small_slots_1", CHOSEN_ENGINE),
    ),
    row(
        "h100_units_small_slots_2",
        SMALL,
        Stub::H100,
        2,
        Expect::AsBaseline("async_small_slots_2", CHOSEN_ENGINE),
    ),
    row(
        "h100_units_small_registers_2",
        SMALL,
        Stub::H100,
        2,
        Expect::AsBaseline("async_small_slots_2", CHOSEN_ENGINE),
    ),
    row("steps_slots_1", STEPS, Stub::Rdna4, 1, Expect::Kept),
    row(
        "steps_ahead_1",
        STEPS,
        Stub::Rdna4,
        2,
        Expect::Changed(
            "the step lead is the contraction of two in flight: the staged operand is held in \
             registers behind two slots, step 0 loaded in the contraction, each later step's \
             loads issued before the step ahead of it is contracted, a pipeline boundary on \
             either side of the contraction",
        ),
    ),
    row(
        "decoded_slots_1",
        Kernel::Decoded,
        Stub::Rdna4,
        1,
        Expect::Kept,
    ),
    row(
        "decoded_registers_1",
        Kernel::Decoded,
        Stub::Rdna4,
        2,
        Expect::Changed(DECODED_IN_SLOTS),
    ),
    row(
        "decoded_registers_2",
        Kernel::Decoded,
        Stub::Rdna4,
        2,
        Expect::Changed(DECODED_IN_SLOTS),
    ),
    row(
        "decoded_tight_registers_1",
        Kernel::Decoded,
        Stub::Rdna4Tight,
        2,
        Expect::Added(DECODED_HELD),
    ),
    row(
        "fragments_cuda_stage",
        fragments(FragmentStub::Cuda, false),
        Stub::Rdna4,
        1,
        Expect::Kept,
    ),
    row(
        "fragments_cuda_global",
        fragments(FragmentStub::Cuda, true),
        Stub::Rdna4,
        1,
        Expect::Kept,
    ),
    row(
        "fragments_rdna4_stage",
        fragments(FragmentStub::Rdna4, false),
        Stub::Rdna4,
        1,
        Expect::Kept,
    ),
    row(
        "fragments_rdna4_global",
        fragments(FragmentStub::Rdna4, true),
        Stub::Rdna4,
        1,
        Expect::Kept,
    ),
];

/// The fragment loads of `stub`, out of a stage or, where `global`, the global tiles.
const fn fragments(stub: FragmentStub, global: bool) -> Kernel {
    Kernel::Fragment { stub, global }
}

/// The hash each row's IR had before stages in flight were counted apart from the copy engine
/// (an entrypoint's generic arguments kept, its hash cut), under the schedule each named: `slots` a stage in a slot of its own, `registers` the next
/// stage held in registers, `ahead` the operand read in place loaded a step ahead, the number the
/// slots.
const BASELINE: &[(&str, u64)] = &[
    ("units_small_slots_1", 0x76a4afb7c9e86c09),
    ("units_small_slots_2", 0x8ec9ce62eb04cf0f),
    ("units_small_slots_3", 0xf7992da4b125be81),
    ("units_small_registers_1", 0xb9e5470961f810f5),
    ("units_small_registers_2", 0x1ef81a28aad00036),
    ("units_small_tight_slots_1", 0x76a4afb7c9e86c09),
    ("units_small_tight_registers_1", 0xb9e5470961f810f5),
    ("units_big_slots_1", 0x5f6c4786f8dafd0f),
    ("units_big_slots_2", 0x9293a64292a9d129),
    ("units_big_registers_1", 0x5f6c4786f8dafd0f),
    ("units_big_registers_2", 0x9293a64292a9d129),
    ("async_small_slots_1", 0x8f21cbe72782fd41),
    ("async_small_slots_2", 0x87ebf0dfc783df2b),
    ("async_small_slots_3", 0xd7b2dfaba67f4881),
    ("h100_units_small_slots_1", 0x76a4afb7c9e86c09),
    ("h100_units_small_slots_2", 0x8ec9ce62eb04cf0f),
    ("h100_units_small_registers_2", 0x1ef81a28aad00036),
    ("steps_slots_1", 0x881336da26b62fa3),
    ("steps_ahead_1", 0xb1c716cb2b740f61),
    ("decoded_slots_1", 0x7155e468eb3dc262),
    ("decoded_registers_1", 0x6599c1c8e60912ec),
    ("decoded_registers_2", 0xdf5b51ed6e57d634),
    ("fragments_cuda_stage", 0x1e38ddb640e25cf5),
    ("fragments_cuda_global", 0xb5dc1bf483cf993a),
    ("fragments_rdna4_stage", 0x6d1a6bf9a0a2fe6d),
    ("fragments_rdna4_global", 0x8db31d39d287830c),
];

/// The hash each row's IR has now, by name.
const RECORDED: &[(&str, u64)] = &[
    ("units_small_slots_1", 0x626e366b0795e69b),
    ("units_small_slots_2", 0x2ae27463a3d66b2d),
    ("units_small_slots_3", 0xcdcdbaf2155e2821),
    ("units_small_registers_1", 0x2ae27463a3d66b2d),
    ("units_small_registers_2", 0x2ae27463a3d66b2d),
    ("units_small_tight_slots_1", 0x626e366b0795e69b),
    ("units_small_tight_registers_1", 0x1fdf85497851254b),
    ("units_big_slots_1", 0x514426ecd4756548),
    ("units_big_slots_2", 0x926c10a7be1bf106),
    ("units_big_registers_1", 0x926c10a7be1bf106),
    ("units_big_registers_2", 0x926c10a7be1bf106),
    ("async_small_slots_1", 0xd616d1fae2597c90),
    ("async_small_slots_2", 0xa0dc92fe35dcab0d),
    ("async_small_slots_3", 0xe2b863048a1fdd4e),
    ("h100_units_small_slots_1", 0xd616d1fae2597c90),
    ("h100_units_small_slots_2", 0xa0dc92fe35dcab0d),
    ("h100_units_small_registers_2", 0xa0dc92fe35dcab0d),
    ("steps_slots_1", 0xa99891cd3091f417),
    ("steps_ahead_1", 0x2f93ac9bfcc216cb),
    ("decoded_slots_1", 0xd672c87a45571118),
    ("decoded_registers_1", 0x17c3b79b4bb90877),
    ("decoded_registers_2", 0x17c3b79b4bb90877),
    ("decoded_tight_registers_1", 0xcf172a0e4077df40),
    ("fragments_cuda_stage", 0xa580c3b9e94c3187),
    ("fragments_cuda_global", 0x3c96c596bcbf9f23),
    ("fragments_rdna4_stage", 0xcb0611d032f6a627),
    ("fragments_rdna4_global", 0xf302e301579e56d5),
];

/// The hash `table` holds for `name`.
fn hash_in(table: &[(&str, u64)], name: &str) -> u64 {
    table
        .iter()
        .find(|(row, _)| *row == name)
        .unwrap_or_else(|| panic!("no hash recorded for {name}"))
        .1
}

/// Every row's IR hashes as recorded, and is to the baseline's what the row expects.
#[test]
#[ignore = "pins the stage schedules' IR as recorded on the HIP runtime; run with --ignored"]
fn the_stage_schedules_expand_to_the_recorded_ir() {
    let recording = std::env::var("CUBECL_TILE_RECORD_IR").is_ok_and(|value| value == "1");
    let mut mismatches = Vec::new();
    for row in ROWS {
        if std::env::var("CUBECL_TILE_ROW").is_ok_and(|only| only != row.name) {
            continue;
        }
        let hash = row.hash();
        if recording {
            println!(
                "    (\"{}\", 0x{hash:016x}), // {}",
                row.name,
                row.expect.reason()
            );
            continue;
        }
        let recorded = hash_in(RECORDED, row.name);
        if hash != recorded {
            mismatches.push(format!(
                "{}: 0x{hash:016x}, recorded 0x{recorded:016x}",
                row.name
            ));
        }
        let holds = match row.expect {
            Expect::Kept => hash == hash_in(BASELINE, row.name),
            Expect::AsBaseline(other, _) => hash == hash_in(BASELINE, other),
            Expect::Changed(_) => hash != hash_in(BASELINE, row.name),
            Expect::Added(_) => true,
        };
        if !holds {
            mismatches.push(format!("{}: not {:?}", row.name, row.expect));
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
            "func @ir_ring_pair_0a1b2c3d() ir_ring_pair_x ir_ring_pair_a_f32_0a1b2c3d",
            "ir_ring_pair"
        ),
        "func @ir_ring_pair() ir_ring_pair_x ir_ring_pair_a_f32"
    );
}
