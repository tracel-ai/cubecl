//! A manual-mma fragment deeper along `k` than its instruction: the registers of several
//! instructions, which a contraction issues one after another into the same accumulator.
//!
//! A sum does not care which value of `k` meets which slot, only that both factors hold the same
//! one there. So such a fragment lays `k` out in **lane runs**: each unit's slots, across all of
//! the fragment's instructions, hold one contiguous run of `k`. A unit then reads its share in
//! whole served loads rather than a pair of cells an instruction, and a packed operand decodes
//! and scales a whole word in registers. A contraction loads both its factors in lane runs or
//! both a step at a time ([`DeepLoad`]); a plain fragment one instruction deep keeps the
//! instruction's own order.
//!
//! The map is read off the target's 16-bit instruction ([`LaneMap`]), adjacent cells of `k` a
//! register vector: a pair on NVIDIA, eight on RDNA3 and RDNA4. On NVIDIA's `m16n8k16` unit `u`
//! holds the cells of quad `u % 4` along `k`, its first pair from the instruction's first eight
//! values of `k` and its second from the last eight. On RDNA3's `16 × 16`, sixteen or thirty-two
//! deep, unit `u` holds every value of `k` of its row, the plane's two halves holding the same
//! rows. On RDNA4's `16 × 16`, sixteen or thirty-two deep, unit `u` holds half `u / 16` of the
//! `k` of row `u % 16`, in order, so one instruction's own order is already a lane run there.
//! [`LaneMap::new`] admits the targets whose layout is one of these, and the component test
//! checks the map on every unit.
//!
//! A factor of packed codes one instruction deep loads in a lane run too
//! ([`DeepLoad::CodeRuns`](super::DeepLoad::CodeRuns)), since only a lane run decodes a word of
//! codes in registers, where the target's one-instruction run is the instruction's own order
//! (RDNA3, RDNA4) and [`lane_runs_decline()`] admits the window ([`loads_one_deep_run()`]). Its
//! partner then holds the same order whichever way it loads. Elsewhere, NVIDIA's split quads
//! included, the factor loads as it did before lane runs.
//!
//! A window of fewer rows than the units cover leaves the accumulator's cells past its rows
//! holding whatever those units read: the rows a store drops, and that a fused consumer of the
//! accumulator masks as it masks any cell past the product's edge.

use crate::tile::kind::memory::base::Guard;
use cubecl::{
    cmma::{MatrixIdent, MatrixLayout, MatrixShape, MmaDefinition},
    e4m3,
    ir::{ElemType, FloatKind, TargetProperties, types::Fp8Format},
    prelude::*,
};

use super::widths::*;
use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::packing::Packing;
use crate::ops::matmul::instruction::MmaShape;
use crate::space::base::Space;
use crate::space::matrix::MatrixDimensions;
use crate::tile::base::Tile;
use crate::tile::factor::Factor;
use crate::tile::kind::memory::view::masked::Masked;
use crate::tile::kind::memory::view::matrix::TileMatrix;
use crate::tile::kind::plane::mma::base::DeepLoad;
use crate::tile::packing::decoder::{ConversionSupport, DecodeSite, Decoder, decode_facts};
use cubecl_std::tensor::layout::CoordsDyn;
use half::f16;

/// `e2m1` values one stored word holds.
use crate::operand::packing::E2M1_PER_WORD;

/// How a target's 16-bit manual-mma instruction lays `k` out across a plane's units: unit `u`
/// holds one of `units_per_row` parts of the instruction's `k` along one of `rows_spanned` rows
/// of an `A`, and `rows_spanned` further on where it holds a second, or along that column of a
/// `B`; which part and which row its [`LaneOrder`] says. Units past
/// `units_per_row × rows_spanned` hold what the first ones do.
///
/// Public so a host choosing the instruction a packed operand decodes into, before any kernel
/// expands, reads the layout the lane runs load in (its `TryFrom<&TargetProperties>`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LaneMap {
    /// The instruction's `m × n`.
    edges: (usize, usize),
    /// The depths along `k` it lays out so: a deeper one holds its `k` as the shallowest does.
    depths: &'static [usize],
    /// Units sharing one row of `A` or column of `B`, each holding its own part of `k`.
    units_per_row: usize,
    /// Rows the units span: an `A` unit's second row lies this far past its first.
    rows_spanned: usize,
    /// Rows of the window one `A` unit holds; a `B` unit holds one column.
    rows_per_a_unit: usize,
    /// Whether the units sharing a row, or those sharing a part of `k`, lie next to each other.
    order: LaneOrder,
    /// Whether one instruction's own order already gives each unit one contiguous run of `k`, so
    /// a one-instruction lane run fills the registers the instruction's own load fills.
    own_order_is_run: bool,
}

/// Which of its row and its part of `k` a unit's place in the plane counts first.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LaneOrder {
    /// Unit `u` holds part `u % units_per_row` of row `(u / units_per_row) % rows_spanned`: the
    /// units sharing a row lie next to each other.
    PartsFirst,
    /// Unit `u` holds row `u % rows_spanned` and part `u / rows_spanned`: the plane holds every
    /// row once a part.
    RowsFirst,
}

impl LaneOrder {
    /// The row of `A` (first held row) or column of `B` that unit `u` holds.
    fn row_of(self, u: usize, units_per_row: usize, rows_spanned: usize) -> usize {
        match self {
            LaneOrder::PartsFirst => (u / units_per_row) % rows_spanned,
            LaneOrder::RowsFirst => u % rows_spanned,
        }
    }

    /// Which part of `k` unit `u` holds along its row.
    fn part_of(self, u: usize, units_per_row: usize, rows_spanned: usize) -> usize {
        match self {
            LaneOrder::PartsFirst => u % units_per_row,
            LaneOrder::RowsFirst => (u / rows_spanned) % units_per_row,
        }
    }
}

impl LaneMap {
    /// Units of the plane a lane map lays out: the plane a kernel reading lane runs is launched
    /// at, which a host sizing one reads rather than stating its own.
    pub const PLANE_UNITS: usize = 32;

    /// The instruction's `m × n`.
    pub fn edges(&self) -> (usize, usize) {
        self.edges
    }

    /// The depths along `k` it lays out, shallowest first.
    pub fn depths(&self) -> &'static [usize] {
        self.depths
    }

    /// Values of `k` one unit holds of one `depth`-deep instruction: the run a fragment that deep
    /// has each unit read, decode and scale.
    pub fn values_per_unit(&self, depth: usize) -> usize {
        depth / self.units_per_row
    }
}

impl TryFrom<&TargetProperties> for LaneMap {
    type Error = &'static str;

    /// The lane map `target` lays its 16-bit instruction out in, derived from its stated per-lane
    /// element positions (`MmaProperties::element_positions_of`): a 32-unit plane of 32-bit
    /// registers, `A` along its rows and `B` along its columns, every unit holding one column of
    /// `B` and `m / n` rows of `A` spaced `n` apart across the same `k` slots.
    ///
    /// # Errors
    ///
    /// A target with unstated element positions or whose 16-bit instruction lays out its registers
    /// otherwise, which lane runs do not read.
    fn try_from(target: &TargetProperties) -> Result<Self, Self::Error> {
        cached_lane_map(target)
    }
}

/// Cached [`LaneMap`] per target: a target's lane map depends only on its static MMA properties,
/// while kernel planning reads it for every candidate.
fn cached_lane_map(target: &TargetProperties) -> Result<LaneMap, &'static str> {
    const MAX_CACHED_TARGET_COUNT: usize = 64;
    static CACHE: cubecl::sync::RwLock<Vec<(TargetProperties, Result<LaneMap, &'static str>)>> =
        cubecl::sync::RwLock::new(Vec::new());

    if let Some((_, map)) = CACHE.read().iter().find(|(kept, _)| kept == target) {
        return *map;
    }
    let map = derive_lane_map(target);
    let mut cache = CACHE.write();
    if cache.len() < MAX_CACHED_TARGET_COUNT && !cache.iter().any(|(kept, _)| kept == target) {
        cache.push((target.clone(), map));
    }
    map
}

fn derive_lane_map(target: &TargetProperties) -> Result<LaneMap, &'static str> {
    let mma = &target.mma;
    let refused = "the target states no 16-bit manual-mma element layout that lane runs read";
    if mma.const_plane_lane_count as usize != LaneMap::PLANE_UNITS
        || mma.register_size_bits != 32
        || mma.register_layout_a != MatrixLayout::RowMajor
        || mma.register_layout_b != MatrixLayout::ColMajor
        || mma.register_copy_count_a != mma.register_copy_count_b
    {
        return Err(refused);
    }
    for (m, n) in [(16, 8), (16, 16)] {
        if let Some(base) = lane_map_for_shape(mma, m, n, 16) {
            let depths: &'static [usize] = match lane_map_for_shape(mma, m, n, 32) {
                Some(deep) if deep == base => &[16, 32],
                _ => &[16],
            };
            return Ok(LaneMap { depths, ..base });
        }
    }
    Err(refused)
}

/// Derives and verifies a [`LaneMap`] for `mma`'s 16-bit `(m, n, k)` instruction directly from its
/// per-lane element positions (`element_positions_of`). Returns `None` if positions are unstated
/// or do not match a lane-run layout.
fn lane_map_for_shape(
    mma: &cubecl::ir::MmaProperties,
    m: usize,
    n: usize,
    k: usize,
) -> Option<LaneMap> {
    let lanes = LaneMap::PLANE_UNITS;
    let copies = mma.register_copy_count_a;
    if copies == 0 || !lanes.is_multiple_of(copies) || !m.is_multiple_of(n) {
        return None;
    }
    let elem = ElemType::Float(FloatKind::F16);
    let shape = MatrixShape::from((m, n, k));
    let pos_a = mma.element_positions_of(MatrixIdent::A, shape, elem)?;
    let pos_b = mma.element_positions_of(MatrixIdent::B, shape, elem)?;
    let a_cells = mma.elems_per_lane(MatrixIdent::A, m * k);
    let b_cells = mma.elems_per_lane(MatrixIdent::B, k * n);
    if b_cells == 0 || !k.is_multiple_of(b_cells) {
        return None;
    }
    let rows_spanned = n;
    let units_per_row = k / b_cells;
    let rows_per_a_unit = m / rows_spanned;
    if a_cells != rows_per_a_unit * b_cells || units_per_row * rows_spanned * copies != lanes {
        return None;
    }
    let order = [LaneOrder::PartsFirst, LaneOrder::RowsFirst]
        .into_iter()
        .find(|&candidate| {
            (0..lanes).all(|u| {
                let expected_col = candidate.row_of(u, units_per_row, rows_spanned);
                (0..b_cells).all(|nth| pos_b.of_nth(u, nth).1 == expected_col)
            })
        })?;
    let mut b_covered = vec![0usize; k * n];
    let mut part_k: Vec<Option<Vec<usize>>> = vec![None; units_per_row];
    for u in 0..lanes {
        let part = order.part_of(u, units_per_row, rows_spanned);
        let mut ks = Vec::with_capacity(b_cells);
        for nth in 0..b_cells {
            let (k_idx, col) = pos_b.of_nth(u, nth);
            if k_idx >= k || col >= n {
                return None;
            }
            b_covered[k_idx * n + col] += 1;
            ks.push(k_idx);
        }
        match &part_k[part] {
            Some(prev) if *prev != ks => return None,
            Some(_) => {}
            None => part_k[part] = Some(ks),
        }
    }
    if !b_covered.iter().all(|&count| count == copies) {
        return None;
    }
    let part_k: Vec<Vec<usize>> = part_k.into_iter().collect::<Option<_>>()?;
    let a_vec = mma.vector_size(MatrixIdent::A, shape, elem);
    let b_vec = mma.vector_size(MatrixIdent::B, shape, elem);
    if a_vec == 0 || b_vec == 0 || !b_cells.is_multiple_of(a_vec) || !b_cells.is_multiple_of(b_vec)
    {
        return None;
    }
    let mut a_covered = vec![0usize; m * k];
    for u in 0..lanes {
        let row0 = order.row_of(u, units_per_row, rows_spanned);
        let part = order.part_of(u, units_per_row, rows_spanned);
        for nth in 0..a_cells {
            let vec_idx = nth / a_vec;
            let in_vec = nth % a_vec;
            let held_row = vec_idx % rows_per_a_unit;
            let k_slot = (vec_idx / rows_per_a_unit) * a_vec + in_vec;
            let expected_row = row0 + held_row * rows_spanned;
            let expected_k = part_k[part][k_slot];
            let (row, col) = pos_a.of_nth(u, nth);
            if (row, col) != (expected_row, expected_k) {
                return None;
            }
            a_covered[row * k + col] += 1;
        }
    }
    if !a_covered.iter().all(|&count| count == copies) {
        return None;
    }
    let own_order_is_run = part_k.iter().enumerate().all(|(part, ks)| {
        ks.iter()
            .enumerate()
            .all(|(i, &k_idx)| k_idx == part * b_cells + i)
    });
    Some(LaneMap {
        edges: (m, n),
        depths: &[16],
        units_per_row,
        rows_spanned,
        rows_per_a_unit,
        order,
        own_order_is_run,
    })
}

#[cube]
impl LaneMap {
    /// The target's lane map ([`LaneMap::try_from`]) where `instruction` is one it lays out.
    pub(crate) fn new(#[comptime] instruction: MmaShape) -> comptime_type!(Option<LaneMap>) {
        intrinsic!(|scope| {
            let map = LaneMap::try_from(&scope.state().target_properties).ok()?;
            Some(map).filter(|map| {
                map.edges == (instruction.m, instruction.n) && map.depths.contains(&instruction.k)
            })
        })
    }
}

/// The depth along `k` one instruction of an `m × n` fragment of `T` contracts: `k` itself where
/// the device offers that instruction, else the deepest one it offers that divides `k`, else `k`,
/// which the instruction's expansion refuses.
// `T` is read by the expansion, which is where a type has its element.
#[allow(clippy::extra_unused_type_parameters)]
#[cube]
pub fn instruction_depth<T: Numeric>(#[comptime] shape: MmaShape) -> comptime_type!(usize) {
    intrinsic!(|scope| {
        let MmaShape { m, n, k } = shape;
        let element = T::elem_type(scope);
        let Some(properties) = scope.state().device_properties.as_ref() else {
            return k;
        };
        let depths = properties
            .features
            .matmul
            .mma
            .iter()
            .filter(|config| {
                config.a_type == element
                    && config.b_type == element
                    && (config.m as usize, config.n as usize) == (m, n)
            })
            .map(|config| config.k as usize)
            .collect::<Vec<_>>();
        if depths.contains(&k) {
            return k;
        }
        depths
            .into_iter()
            .filter(|&depth| k.is_multiple_of(depth))
            .max()
            .unwrap_or(k)
    })
}

/// Instructions one `m × n × k` fragment of `T` holds along `k`: one, unless it is deeper than its
/// instruction, when it holds `k` in lane runs.
#[cube]
pub fn lane_run_steps<T: Numeric>(#[comptime] shape: MmaShape) -> comptime_type!(usize) {
    let depth = instruction_depth::<T>(shape);
    comptime!(shape.k / depth)
}

/// Why `src`, a window of an `m × n × k` fragment of `T` in role `ident`, cannot load in lane
/// runs; `None` where it can.
///
/// It can where the fragment is deeper than its instruction, or one instruction deep where the
/// contraction holds packed codes (`load`, [`DeepLoad::CodeRuns`]), a 16-bit one whose shape is
/// the target's [`LaneMap`]; its window runs along `k`; and it is plain, or `e2m1` codes under
/// one level of scales whose product with a code is exact in 16 bits, NVFP4's `e4m3` or a power
/// of two, a unit's run of them whole words and whole loads. Every coarser level is one value over
/// the operand, which the sum opened over it takes ([`ScaleSplit`]).
///
/// # Assumptions
///
/// - A power-of-two (UE8M0) scale, and its product with every code, lies within `T`'s range
///   (about `2^-24..2^15` for `f16`), as [`DecodeSite::Fragment`] multiplies them in `T`;
///   outside it the product overflows or underflows.
#[cube]
pub fn lane_runs_decline<T: Numeric>(
    src: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] layout: MatrixLayout,
    #[comptime] shape: MmaShape,
    #[comptime] load: DeepLoad,
) -> comptime_type!(Option<&'static str>) {
    let k = shape.k;
    let depth = instruction_depth::<T>(shape);
    let map = LaneMap::new(comptime!(MmaShape { k: depth, ..shape }));
    let bytes = T::size().comptime();
    let packing = src.packing();
    let levels = src.factor_levels();
    let kept = kept_levels(src);
    let scales = src.innermost_factor().inner_fp8();
    let one_step = comptime!(load == DeepLoad::CodeRuns);
    // Values of `k` a unit's run holds, which a packed run reads in whole words and whole loads.
    let run = comptime!(map.map_or(0, |map| map.values_per_unit(depth) * (k / depth)));
    let load_values = packed_load_values(src);
    let along_k = comptime!(match ident {
        MatrixIdent::A => layout == MatrixLayout::RowMajor,
        MatrixIdent::B => layout == MatrixLayout::ColMajor,
        MatrixIdent::Accumulator => false,
    });
    let e2m1 = comptime!(matches!(packing, Packing::Packed { field } if field.holds_e2m1()));
    // Packed as fields or read one apiece alike: what makes the product exact is the scales'
    // format.
    let exact_scales = comptime!(matches!(scales, Some(Fp8Format::E4M3 | Fp8Format::UE8M0)));
    // A plain window loads as it lies; a packed or scaled one is refused unless it decodes
    // exactly.
    let plain = comptime!(packing.as_stored() && levels == 0);
    // Each refusal, in the order they are checked: the first that holds is the one named.
    comptime!(first_refusal([
        (
            k <= depth && !one_step,
            "the fragment is one instruction deep, which keeps the instruction's own order",
        ),
        (
            bytes != 2 || map.is_none(),
            "lane runs read a 16-bit m16n8k16, RDNA3 16x16 or RDNA4 16x16 layout, which this \
                 target or element is not",
        ),
        (
            !along_k,
            "a window loads in lane runs along `k`: an A row-major, a B col-major",
        ),
        (
            !plain && !e2m1,
            "a packed or scaled window loads in lane runs only as e2m1 codes",
        ),
        (
            !plain && (kept != 1 || !exact_scales),
            "e2m1 codes load in lane runs under one level of e4m3 or power-of-two scales, \
                 whose product with a code is exact in 16 bits, every level outside it one value \
                 over the operand, which the sum takes",
        ),
        (
            !plain && !run.is_multiple_of(E2M1_PER_WORD),
            "a unit's run of e2m1 codes holds whole words, and this target's run holds fewer \
                 codes than a word",
        ),
        (
            !plain && !run.is_multiple_of(load_values),
            "a unit's run of e2m1 codes reads whole loads, and this window's load reaches past it",
        ),
    ]))
}

/// The decoder of `src`'s codes as lane runs and steps decode them into fragments: under the
/// split the sum they feed decided ([`Tile::read_following_sum`]).
#[cube]
pub fn fragment_decoder(src: &Tile) -> Decoder {
    intrinsic!(|scope| Decoder::of(
        scope,
        src.clone().__expand_packing_method(scope),
        DecodeSite::Fragment,
        src.carried_scales().decode_split(),
    ))
}

/// The levels of `src`'s scales lane runs and steps multiply in: every level but those the sum
/// takes.
#[cube]
pub fn kept_levels(src: &Tile) -> comptime_type!(usize) {
    intrinsic!(|_| src.carried_scales().decoded_depth())
}

/// Values one load of `src` reads where it holds packed codes, whose run reads whole loads; `1` for
/// a window stored as its values are.
#[cube]
fn packed_load_values(src: &Tile) -> comptime_type!(usize) {
    let packing = src.packing();
    match comptime!(packing.as_stored()) {
        true => comptime!(1usize),
        false => load_values(src),
    }
}

/// Values one load of `src` reads.
#[cube]
fn load_values(src: &Tile) -> comptime_type!(usize) {
    let load = src.vector_tile();
    comptime!(load.values())
}

/// Whether `src`, a window of an `m × n × k` fragment of `T` in role `ident` one instruction deep,
/// loads in a lane run under `load`: where the contraction holds packed codes
/// ([`DeepLoad::CodeRuns`]), the target's one-instruction run is the instruction's own order, so
/// its partner holds the same order however it loads, and [`lane_runs_decline()`] admits the
/// window. Everywhere else the fragment loads in the instruction's own order.
#[cube]
pub fn loads_one_deep_run<T: Numeric>(
    src: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] layout: MatrixLayout,
    #[comptime] shape: MmaShape,
    #[comptime] load: DeepLoad,
) -> comptime_type!(bool) {
    let steps = lane_run_steps::<T>(shape);
    match comptime!(load == DeepLoad::CodeRuns && steps == 1) {
        true => one_deep_run_admitted::<T>(src, ident, layout, shape),
        false => comptime!(false),
    }
}

/// [`loads_one_deep_run()`] of a contraction of packed codes one instruction deep.
#[cube]
fn one_deep_run_admitted<T: Numeric>(
    src: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] layout: MatrixLayout,
    #[comptime] shape: MmaShape,
) -> comptime_type!(bool) {
    let map = LaneMap::new(shape);
    let decline = lane_runs_decline::<T>(src, ident, layout, shape, DeepLoad::CodeRuns);
    comptime!(map.is_some_and(|map| map.own_order_is_run) && decline.is_none())
}

/// Why the first of `refusals` that holds refuses, in the order they are listed; `None` where
/// none holds.
pub fn first_refusal(
    refusals: impl IntoIterator<Item = (bool, &'static str)>,
) -> Option<&'static str> {
    refusals
        .into_iter()
        .find(|(refused, _)| *refused)
        .map(|(_, why)| why)
}

/// A unit's run of a lane-run window: how long it is, which window it reads, and the register
/// each of its slots lands in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct LaneRun {
    /// The fragment's role.
    pub ident: MatrixIdent,
    /// The target's layout of one instruction.
    pub map: LaneMap,
    /// The instruction's depth along `k`.
    pub depth: usize,
    /// Values of `k` the run holds: [`LaneMap::values_per_unit`] of each instruction.
    pub len: usize,
    /// Registers one instruction holds in this role.
    pub registers_per_step: usize,
    /// Adjacent cells of `k` one register holds: a pair on `m16n8k16`, eight on RDNA3 and RDNA4.
    pub cells_per_register: usize,
    /// The window's rows, its free edge: fewer than the units cover where a product of fewer rows
    /// leaves it short, the units past them reading its last row again
    /// ([`LaneRun::window_row`]). What they read lands in accumulator cells past the product's
    /// edge, which hold no value of it.
    pub rows: usize,
    /// The window's `k`, however many dimensions spell it.
    pub k: usize,
}

impl LaneRun {
    /// Rows of the window the plane's units cover: on `m16n8k16` an `A`'s sixteen, `g` and
    /// `g + 8` for each of the eight `g`, a `B`'s eight columns; on RDNA3 and RDNA4 sixteen of
    /// either.
    fn covered_rows(&self) -> usize {
        self.rows_per_unit() * self.map.rows_spanned
    }

    /// Whether the window holds fewer rows than the units cover.
    fn short(&self) -> bool {
        self.rows < self.covered_rows()
    }

    /// Rows of the window one unit holds: an `m16n8k16` `A`'s `g` and `g + 8`, one otherwise.
    fn rows_per_unit(&self) -> usize {
        match self.ident {
            MatrixIdent::A => self.map.rows_per_a_unit,
            MatrixIdent::B => 1,
            MatrixIdent::Accumulator => unreachable!("an accumulator holds no slots of `k`"),
        }
    }

    /// The register holding cell `cell` of the run along the unit's held row `held_row`, the first
    /// of the [`cells_per_register`](Self::cells_per_register) adjacent cells it holds. Cell
    /// `S s + j` is slot `j` of instruction `s`, `S` the slots a unit holds of one; a unit holding
    /// two rows holds them in alternate registers, its first pair of `k` in registers 0 and 1.
    fn register(&self, cell: usize, held_row: usize) -> usize {
        let slots = self.map.values_per_unit(self.depth);
        let (step, vector) = (cell / slots, cell % slots / self.cells_per_register);
        step * self.registers_per_step + vector * self.rows_per_unit() + held_row
    }
}

#[cube]
impl LaneRun {
    /// The run of `src`, a window of an `m × n × k` fragment of `T` in role `ident` that
    /// [`lane_runs_decline()`] admits.
    fn new<T: Numeric>(
        src: &Tile,
        #[comptime] ident: MatrixIdent,
        #[comptime] shape: MmaShape,
    ) -> comptime_type!(LaneRun) {
        let MmaShape { m, n, k } = shape;
        let depth = instruction_depth::<T>(shape);
        let def = MmaDefinition::<T, T, T>::new(m, n, depth);
        let registers_per_step = def.vectors_per_lane(ident);
        let cells_per_register = def.vector_size(ident);
        let map = LaneMap::new(comptime!(MmaShape { k: depth, ..shape }));
        let space = comptime!(&src.placement().space);
        comptime!({
            let map = map.expect("lane_runs_decline admits a target with a lane map alone");
            let cells = space
                .dimensions()
                .map(|dimension| space.extent(dimension))
                .product::<usize>();
            assert!(
                cells >= k,
                "MmaData::load: a lane-run window holds {cells} cells, fewer than one row of its \
                 {k} values of `k`"
            );
            let slots = map.values_per_unit(depth);
            assert!(
                slots.is_multiple_of(cells_per_register),
                "MmaData::load: a {cells_per_register}-cell register runs past a unit's {slots} \
                 slots of one instruction"
            );
            LaneRun {
                ident,
                map,
                depth,
                len: slots * (k / depth),
                registers_per_step,
                cells_per_register,
                rows: cells / k,
                k,
            }
        })
    }

    /// The first value of `k` of this unit's run: its part of the instruction's `k`.
    fn first(#[comptime] run: LaneRun) -> u32 {
        LaneRun::unit_part(run) * comptime!(run.len as u32)
    }

    /// The part of the instruction's `k` this unit holds ([`lane_part`]).
    fn unit_part(#[comptime] run: LaneRun) -> u32 {
        lane_part(UNIT_POS_PLANE, run.map)
    }

    /// The window row this unit reads for its held row `held_row`. Past a short window's rows the
    /// unit reads its last row again rather than branch around the read, so the read stays in
    /// the block the contraction issues from. A row of the instruction meets only its own row of
    /// the accumulator, which lies past the product's rows too ([`LaneRun::rows`]).
    fn window_row(#[comptime] run: LaneRun, #[comptime] held_row: usize) -> u32 {
        let at = LaneRun::unit_row(run) + comptime!((held_row * run.map.rows_spanned) as u32);
        if run.short() {
            at.min(comptime!(run.rows as u32 - 1))
        } else {
            at
        }
    }

    /// The first row this unit holds ([`lane_row`]).
    fn unit_row(#[comptime] run: LaneRun) -> u32 {
        lane_row(UNIT_POS_PLANE, run.map)
    }
}

/// The part of the instruction's `k` that unit `unit` of a plane holds under `map`, as its
/// [`LaneOrder`] counts it.
#[cube(harness)]
fn lane_part(unit: u32, #[comptime] map: LaneMap) -> u32 {
    let units_per_row = comptime!(map.units_per_row as u32);
    let rows_spanned = comptime!(map.rows_spanned as u32);
    match map.order {
        LaneOrder::PartsFirst => unit % units_per_row,
        LaneOrder::RowsFirst => unit / rows_spanned % units_per_row,
    }
}

/// The first row that unit `unit` of a plane holds under `map`: its group of units sharing a row,
/// or its place among the rows where the plane counts them first, wrapped onto the rows the units
/// span where the plane's later units hold what its first ones do.
#[cube(harness)]
fn lane_row(unit: u32, #[comptime] map: LaneMap) -> u32 {
    let units_per_row = comptime!(map.units_per_row as u32);
    let rows_spanned = comptime!(map.rows_spanned as u32);
    match map.order {
        LaneOrder::PartsFirst => unit / units_per_row % rows_spanned,
        LaneOrder::RowsFirst => unit % rows_spanned,
    }
}

/// Load `fragment`, an `m × n × k` fragment of role `ident` deeper than its instruction, or one
/// instruction deep where `load` is [`DeepLoad::CodeRuns`], from `src` in lane runs: each unit
/// reads its run along each of its rows of the window.
#[cube]
pub fn load_lane_runs<T: Numeric, N: Size>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    #[comptime] ident: MatrixIdent,
    #[comptime] layout: MatrixLayout,
    #[comptime] shape: MmaShape,
    #[comptime] load: DeepLoad,
) {
    let decline = lane_runs_decline::<T>(src, ident, layout, shape, load);
    comptime!(if let Some(why) = decline {
        panic!("MmaData::load: a fragment deeper than its instruction loads in lane runs: {why}")
    });
    let run = LaneRun::new::<T>(src, ident, shape);
    let packing = src.packing();
    match comptime!(packing) {
        Packing::Plain | Packing::Words { .. } => load_plain_run::<T, N>(src, fragment, run),
        Packing::Packed { .. } => load_e2m1_run::<T, N>(src, fragment, run),
    }
}

/// [`load_lane_runs()`] of a plain window: the run read a served line at a time.
#[cube]
fn load_plain_run<T: Numeric, N: Size>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    #[comptime] run: LaneRun,
) {
    let width = src.vector_size();
    comptime!(assert!(
        run.len.is_multiple_of(width),
        "MmaData::load: a {width}-wide line runs past a unit's {}-cell run of `k`; serve the \
         operand at most {} wide",
        run.len,
        run.len,
    ));
    let size!(W) = width;
    let view = src.fragment_matrix_packed::<T, W>(run.rows, run.k);
    let lines = comptime!(run.len / width);
    let first = LaneRun::first(run);
    #[unroll]
    for held_row in 0..run.rows_per_unit() {
        let at = LaneRun::window_row(run, held_row);
        let mut cells = Array::<Vector<T, W>>::new(lines);
        #[unroll]
        for l in 0..lines {
            cells[l] = view.read((at, first / comptime!(width as u32) + comptime!(l as u32)));
        }
        #[unroll]
        for p in 0..(run.len / run.cells_per_register) {
            let cell = p * run.cells_per_register;
            let mut vector = Vector::<T, N>::empty();
            #[unroll]
            for e in 0..run.cells_per_register {
                let c = cell + e;
                vector.insert(e, cells[comptime!(c / width)].extract(comptime!(c % width)));
            }
            fragment[run.register(cell, held_row)] = vector;
        }
    }
}

/// [`load_lane_runs()`] of `e2m1` codes under one level of block scales: the run read as the stored
/// words it is, each word decoded to eight values and multiplied by its block's scale in `T`,
/// exact under [`lane_runs_decline()`]'s conditions.
#[cube]
fn load_e2m1_run<T: Numeric, N: Size>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    #[comptime] run: LaneRun,
) {
    let space = comptime!(src.placement().space.clone());
    let dimensions = comptime!(
        MatrixDimensions::new(&space, run.rows, run.k).unwrap_or_else(|no| {
            panic!(
                "MmaData::load: a lane-run window is a {} x {} matrix: {no:?}",
                run.rows, run.k
            )
        })
    );
    let load = src.vector_tile();
    let values = comptime!(load.values());
    // A load lies along `k` alone: one that also spans rows would place another row's codes in
    // this unit's run.
    let along_k = comptime!(load.space().dimensions().all(|dimension| {
        (dimensions.col_split..space.rank()).any(|p| space.dimension_at(p) == dimension)
    }));
    comptime!(assert!(
        along_k,
        "MmaData::load: a unit's run of `k` reads loads along `k` alone, and this window's load \
         spans {:?}",
        load.space()
    ));
    let factor = src.innermost_factor();
    // Values of `k` a run reads one scale for: the window's own scale block, or the whole run where
    // one scale covers it.
    let scale_read = factor.values_a_scale(space.clone(), dimensions.col_split);
    let scale_read = comptime!(scale_read.min(run.len));
    comptime!(assert!(
        values.is_multiple_of(E2M1_PER_WORD)
            && run.len.is_multiple_of(values)
            && run.len.is_multiple_of(scale_read),
        "MmaData::load: a unit's {}-value run of `k` reads whole loads and whole scale blocks, \
         and this window is read {values} values a load",
        run.len,
    ));
    let size!(WP) = comptime!(values / E2M1_PER_WORD);
    let val_overhangs = src.overhangs();
    let val_guard = comptime!(if val_overhangs {
        Guard::Checked
    } else {
        Guard::Proved
    });
    let words = src.nd_words::<WP>(val_guard);
    // Under its block's scale alone: the sum takes every coarser level, and the lift a narrow
    // decode leaves.
    let decoder = fragment_decoder(src);
    let first = LaneRun::first(run);
    let num_scales = comptime!(run.len / scale_read);
    let packed_field =
        factor.innermost_packed_scale_field(space.clone(), dimensions.col_split, num_scales);
    let facts = decode_facts();
    let target_16bit = is_f16_or_bf16::<T>();
    // Gate the f16x2 multiply path strictly on E4M3 scales where `scale * decode_lift` fits in
    // f16 (max E4M3 scale = 448.0, f16::MAX = 65504.0; admits Native E2M1 at lift = 1.0 and
    // narrowed F16 Emulated E2M1 at lift = 128.0, while excluding BF16 Emulated E2M1 at
    // lift = 16384.0 which would overflow f16 for scales >= 4.0). Never route UE8M0 through f16
    // because its exponent range overflows f16.
    let lift = decoder.decode_lift();
    let lift_fits_f16 = comptime!(448.0f32 * lift <= 65504.0f32);
    let fast_e4m3_f16 = comptime!(
        packed_field.is_some_and(|field| field.fp8() == Some(Fp8Format::E4M3))
            && num_scales == 2
            && facts.native_f16
            && target_16bit
            && lift_fits_f16
    );
    if comptime!(fast_e4m3_f16) {
        load_e2m1_run_e4m3_f16::<T, N, WP>(
            &words,
            &factor,
            &decoder,
            fragment,
            first,
            run,
            space,
            dimensions,
            load,
            values,
            scale_read,
            comptime!(facts.e4m3_conversion == ConversionSupport::Native),
        );
    } else {
        load_e2m1_run_general::<T, N, WP>(
            &words,
            &factor,
            &decoder,
            fragment,
            first,
            run,
            space,
            dimensions,
            load,
            values,
            scale_read,
            num_scales,
            comptime!(packed_field.is_some()),
        );
    }
}

/// Whether `T` is `f16` or `bf16` at expansion.
#[allow(clippy::extra_unused_type_parameters)]
#[cube]
fn is_f16_or_bf16<T: Numeric>() -> comptime_type!(bool) {
    intrinsic!(|scope| matches!(
        T::elem_type(scope),
        ElemType::Float(FloatKind::F16 | FloatKind::BF16)
    ))
}

/// [`load_e2m1_run`] fast path for 2 packed `e4m3` scales per run on devices with native `f16`:
/// loads one `u32` scale word per row, converts both scales to `f16`, multiplies decoded `f16`
/// codes in packed `f16x2`, and converts once to `T`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_e2m1_run_e4m3_f16<T: Numeric, N: Size, WP: Size>(
    words: &Masked<'_, Vector<u32, WP>, CoordsDyn>,
    factor: &Factor,
    decoder: &Decoder,
    fragment: &mut Array<Vector<T, N>>,
    first: u32,
    #[comptime] run: LaneRun,
    #[comptime] space: Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] load: VectorTile,
    #[comptime] values: usize,
    #[comptime] scale_read: usize,
    #[comptime] native_e4m3: bool,
) {
    let inner = factor.innermost_scale();
    let scale_overhangs = inner.overhangs();
    let scale_guard = comptime!(if scale_overhangs {
        Guard::Checked
    } else {
        Guard::Proved
    });
    let lift = decoder.decode_lift();
    #[unroll]
    for held_row in 0..run.rows_per_unit() {
        let at = LaneRun::window_row(run, held_row);
        let scales_f16 = read_e4m3_scale_pair_f16(
            &inner,
            at,
            first,
            space.clone(),
            dimensions,
            scale_read,
            scale_guard,
            native_e4m3,
            lift,
        );
        #[unroll]
        for l in 0..(run.len / values) {
            let col = first + comptime!((l * values) as u32);
            let coords = TileMatrix::value_coords(at, col, 0usize, &space, dimensions, 1usize);
            let line = words.read(load.index(&coords, &space));
            #[unroll]
            for w in 0..comptime!(values / E2M1_PER_WORD) {
                let word = comptime!(l * values + w * E2M1_PER_WORD);
                let codes_f16 = decoder
                    .decode::<f16, u32, Const<1>, Const<8>>(Vector::new(line.extract(w)), 0usize);
                let scale_f16 = scales_f16.extract(comptime!(word / scale_read));
                let scaled_f16 = codes_f16 * Vector::<f16, Const<8>>::new(scale_f16);
                let decoded = Vector::<T, Const<8>>::cast_from(scaled_f16);
                store_decoded_word::<T, N>(fragment, decoded, word, held_row, run);
            }
        }
    }
}

/// Read two adjacent `e4m3` scales from one `u32` word of `inner` as `Vector<f16, Const<2>>`,
/// applying `lift` when `lift != 1.0`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn read_e4m3_scale_pair_f16(
    inner: &Tile,
    at: u32,
    first: u32,
    #[comptime] space: Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] scale_read: usize,
    #[comptime] scale_guard: Guard,
    #[comptime] native_e4m3: bool,
    #[comptime] lift: f32,
) -> Vector<f16, Const<2>> {
    let coords0 = TileMatrix::value_coords(at, first, 0usize, &space, dimensions, 1usize);
    let own0 = inner.scale_coords(&coords0, &space);
    let word = inner.scale_word_at(&own0, scale_guard);
    let scales = if comptime!(native_e4m3) {
        let shift = inner.position_in_word(&own0) * 8u32;
        let pair_u16 = u16::cast_from(word >> shift);
        Vector::<f16, Const<2>>::cast_from(Vector::<e4m3, Const<2>>::reinterpret(pair_u16))
    } else {
        decode_word_pair_f16(inner, word, at, first, space, dimensions, scale_read)
    };
    apply_f16_pair_lift(scales, lift)
}

/// Fallback two-scale extraction from one `u32` word when the device lacks native `e4m3` casts.
#[cube]
fn decode_word_pair_f16(
    inner: &Tile,
    word: u32,
    at: u32,
    first: u32,
    #[comptime] space: Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] scale_read: usize,
) -> Vector<f16, Const<2>> {
    let mut scales = Vector::<f16, Const<2>>::empty();
    #[unroll]
    for b in 0..2usize {
        let col = first + comptime!((b * scale_read) as u32);
        let coords = TileMatrix::value_coords(at, col, 0usize, &space, dimensions, 1usize);
        let own = inner.scale_coords(&coords, &space);
        scales.insert(b, f16::cast_from(inner.scale_in_word::<f32>(word, &own)));
    }
    scales
}

/// Multiply a pair of `f16` scales by `lift` when `lift != 1.0`.
#[cube]
fn apply_f16_pair_lift(
    scales: Vector<f16, Const<2>>,
    #[comptime] lift: f32,
) -> Vector<f16, Const<2>> {
    if comptime!(lift == 1.0) {
        scales
    } else {
        scales * Vector::<f16, Const<2>>::new(f16::new(comptime!(lift as f64)))
    }
}

/// [`load_e2m1_run`] general path: handles `UE8M0` scales, non-2 scale counts, plain scale tiles,
/// and devices without native `f16` arithmetic, reading one `u32` word when packed contiguously.
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_e2m1_run_general<T: Numeric, N: Size, WP: Size>(
    words: &Masked<'_, Vector<u32, WP>, CoordsDyn>,
    factor: &Factor,
    decoder: &Decoder,
    fragment: &mut Array<Vector<T, N>>,
    first: u32,
    #[comptime] run: LaneRun,
    #[comptime] space: Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] load: VectorTile,
    #[comptime] values: usize,
    #[comptime] scale_read: usize,
    #[comptime] num_scales: usize,
    #[comptime] single_word_scales: bool,
) {
    let scale_overhangs = factor.overhangs();
    let scale_guard = comptime!(if scale_overhangs {
        Guard::Checked
    } else {
        Guard::Proved
    });
    #[unroll]
    for held_row in 0..run.rows_per_unit() {
        let at = LaneRun::window_row(run, held_row);
        let scales = read_run_scales(
            factor,
            at,
            first,
            space.clone(),
            dimensions,
            scale_read,
            num_scales,
            scale_guard,
            single_word_scales,
        );
        #[unroll]
        for l in 0..(run.len / values) {
            let col = first + comptime!((l * values) as u32);
            let coords = TileMatrix::value_coords(at, col, 0usize, &space, dimensions, 1usize);
            let line = words.read(load.index(&coords, &space));
            #[unroll]
            for w in 0..comptime!(values / E2M1_PER_WORD) {
                let word = comptime!(l * values + w * E2M1_PER_WORD);
                let codes = decoder
                    .decode::<T, u32, Const<1>, Const<8>>(Vector::new(line.extract(w)), 0usize);
                // No check that the scale lies within `T`'s range, as `lane_runs_decline`
                // assumes: this is a hot path, a per-word decode.
                let decoded = decoder.scaled::<T, T, Const<8>>(codes, scales[word / scale_read]);
                store_decoded_word::<T, N>(fragment, decoded, word, held_row, run);
            }
        }
    }
}

/// Read `num_scales` scales for a lane run, from one `u32` word when packed contiguously or via
/// `factor.at_coords` otherwise.
#[cube]
#[allow(clippy::too_many_arguments)]
fn read_run_scales(
    factor: &Factor,
    at: u32,
    first: u32,
    #[comptime] space: Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] scale_read: usize,
    #[comptime] num_scales: usize,
    #[comptime] scale_guard: Guard,
    #[comptime] single_word_scales: bool,
) -> Array<f32> {
    if comptime!(single_word_scales) {
        read_run_scales_packed(
            &factor.innermost_scale(),
            at,
            first,
            space,
            dimensions,
            scale_read,
            num_scales,
            scale_guard,
        )
    } else {
        read_run_scales_plain(
            factor,
            at,
            first,
            space,
            dimensions,
            scale_read,
            num_scales,
            scale_guard,
        )
    }
}

/// Read `num_scales` scales from one packed `u32` word of `inner`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn read_run_scales_packed(
    inner: &Tile,
    at: u32,
    first: u32,
    #[comptime] space: Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] scale_read: usize,
    #[comptime] num_scales: usize,
    #[comptime] scale_guard: Guard,
) -> Array<f32> {
    let coords0 = TileMatrix::value_coords(at, first, 0usize, &space, dimensions, 1usize);
    let own0 = inner.scale_coords(&coords0, &space);
    let word = inner.scale_word_at(&own0, scale_guard);
    let mut scales = Array::<f32>::new(num_scales);
    #[unroll]
    for b in 0..num_scales {
        let col = first + comptime!((b * scale_read) as u32);
        let coords = TileMatrix::value_coords(at, col, 0usize, &space, dimensions, 1usize);
        let own = inner.scale_coords(&coords, &space);
        scales[b] = inner.scale_in_word::<f32>(word, &own);
    }
    scales
}

/// Read `num_scales` scales via `factor.at_coords`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn read_run_scales_plain(
    factor: &Factor,
    at: u32,
    first: u32,
    #[comptime] space: Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] scale_read: usize,
    #[comptime] num_scales: usize,
    #[comptime] scale_guard: Guard,
) -> Array<f32> {
    let mut scales = Array::<f32>::new(num_scales);
    #[unroll]
    for b in 0..num_scales {
        let col = first + comptime!((b * scale_read) as u32);
        let coords = TileMatrix::value_coords(at, col, 0usize, &space, dimensions, 1usize);
        scales[b] = factor.at_coords(&coords, space.clone(), scale_guard);
    }
    scales
}

/// Store one decoded 8-value word into `fragment` at `word` along `held_row`.
#[cube]
fn store_decoded_word<T: Numeric, N: Size>(
    fragment: &mut Array<Vector<T, N>>,
    decoded: Vector<T, Const<8>>,
    #[comptime] word: usize,
    #[comptime] held_row: usize,
    #[comptime] run: LaneRun,
) {
    #[unroll]
    for p in 0..comptime!(E2M1_PER_WORD / run.cells_per_register) {
        let mut vector = Vector::<T, N>::empty();
        #[unroll]
        for e in 0..run.cells_per_register {
            vector.insert(e, decoded.extract(p * run.cells_per_register + e));
        }
        let cell = word + p * run.cells_per_register;
        fragment[run.register(cell, held_row)] = vector;
    }
}

/// `acc += lhs · rhs` over fragments `steps` instructions of `def` deep, issued in turn into the
/// one accumulator.
#[cube]
pub fn mma_execute_lane_runs<L: Numeric, R: Numeric, A: Numeric>(
    def: &MmaDefinition<L, R, A>,
    lhs: &Array<Vector<L, NL>>,
    rhs: &Array<Vector<R, NR>>,
    acc: &mut Array<Vector<A, NA>>,
    #[comptime] steps: usize,
) {
    let a_registers = def.vectors_per_lane(MatrixIdent::A);
    let b_registers = def.vectors_per_lane(MatrixIdent::B);
    let mut a = Array::<Vector<L, NL>>::new(a_registers);
    let mut b = Array::<Vector<R, NR>>::new(b_registers);
    #[unroll]
    for s in 0..steps {
        #[unroll]
        for i in 0..a_registers {
            a[i] = lhs[comptime!(s * a_registers + i)];
        }
        #[unroll]
        for i in 0..b_registers {
            b[i] = rhs[comptime!(s * b_registers + i)];
        }
        def.execute_inplace(&a, &b, acc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::amd::{AmdMatrixCore, AmdMfma, AmdWmma};
    use cubecl::ir::{MmaLanes, MmaProperties};
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    fn mma_sync_map() -> LaneMap {
        LaneMap::try_from(&TargetProperties {
            mma: MmaProperties {
                lanes: MmaLanes::MmaSync,
                ..Default::default()
            },
        })
        .expect("MmaSync should derive a LaneMap")
    }

    fn rdna3_map() -> LaneMap {
        LaneMap::try_from(&TargetProperties {
            mma: AmdMatrixCore::Wmma(AmdWmma::Rdna3).mma_properties(),
        })
        .expect("RDNA3 should derive a LaneMap")
    }

    fn rdna4_map() -> LaneMap {
        LaneMap::try_from(&TargetProperties {
            mma: AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties(),
        })
        .expect("RDNA4 should derive a LaneMap")
    }

    /// A run two sixteen-deep instructions deep on `map`.
    fn two_steps(
        map: LaneMap,
        ident: MatrixIdent,
        registers_per_step: usize,
        cells_per_register: usize,
    ) -> LaneRun {
        LaneRun {
            ident,
            map,
            depth: 16,
            len: 2 * map.values_per_unit(16),
            registers_per_step,
            cells_per_register,
            rows: 16,
            k: 32,
        }
    }

    /// Every register of every instruction receives exactly one vector of the run, an
    /// `m16n8k16` `A`'s first pair of `k` in registers 0 (rows `g`) and 1 (rows `g + 8`), an
    /// RDNA3 or RDNA4 one's eights in order.
    #[test]
    fn each_register_takes_one_vector_of_the_run() {
        let mma_sync = mma_sync_map();
        let rdna3 = rdna3_map();
        let rdna4 = rdna4_map();
        for (map, ident, registers_per_step, cells_per_register) in [
            (mma_sync, MatrixIdent::A, 4, 2),
            (mma_sync, MatrixIdent::B, 2, 2),
            (rdna3, MatrixIdent::A, 2, 8),
            (rdna3, MatrixIdent::B, 2, 8),
            (rdna4, MatrixIdent::A, 1, 8),
            (rdna4, MatrixIdent::B, 1, 8),
        ] {
            let run = two_steps(map, ident, registers_per_step, cells_per_register);
            let mut registers: Vec<_> = (0..run.rows_per_unit())
                .flat_map(|held_row| {
                    (0..run.len)
                        .step_by(run.cells_per_register)
                        .map(move |cell| run.register(cell, held_row))
                })
                .collect();
            registers.sort();
            assert_eq!(
                registers,
                (0..2 * registers_per_step).collect::<Vec<_>>(),
                "{map:?}, {ident:?}"
            );
        }
        let a = two_steps(mma_sync, MatrixIdent::A, 4, 2);
        assert_eq!(
            (a.register(0, 0), a.register(0, 1), a.register(2, 0)),
            (0, 1, 2)
        );
        let a = two_steps(rdna3, MatrixIdent::A, 2, 8);
        assert_eq!(
            (a.register(0, 0), a.register(8, 0), a.register(16, 0)),
            (0, 1, 2)
        );
    }

    /// The units cover sixteen rows of an `A`, and of a `B` eight columns on `m16n8k16`, sixteen
    /// on RDNA3; a window of fewer is short.
    #[test]
    fn a_window_of_fewer_rows_than_the_units_cover_is_short() {
        let mma_sync = mma_sync_map();
        let rdna3 = rdna3_map();
        let rdna4 = rdna4_map();
        let run = |map, ident, rows| LaneRun {
            rows,
            ..two_steps(map, ident, 2, 2)
        };
        assert_eq!(run(mma_sync, MatrixIdent::A, 16).covered_rows(), 16);
        assert_eq!(run(mma_sync, MatrixIdent::B, 8).covered_rows(), 8);
        assert_eq!(run(rdna3, MatrixIdent::B, 16).covered_rows(), 16);
        assert!(run(rdna3, MatrixIdent::B, 8).short());
        assert!(!run(mma_sync, MatrixIdent::B, 8).short());
        assert_eq!(run(rdna4, MatrixIdent::A, 16).covered_rows(), 16);
    }

    /// Supported 32-lane targets derive their lane maps purely from stated element positions.
    #[test]
    fn targets_derive_their_lane_maps_from_stated_positions() {
        assert_eq!(
            mma_sync_map(),
            LaneMap {
                edges: (16, 8),
                depths: &[16],
                units_per_row: 4,
                rows_spanned: 8,
                rows_per_a_unit: 2,
                order: LaneOrder::PartsFirst,
                own_order_is_run: false,
            }
        );
        assert_eq!(
            rdna3_map(),
            LaneMap {
                edges: (16, 16),
                depths: &[16, 32],
                units_per_row: 1,
                rows_spanned: 16,
                rows_per_a_unit: 1,
                order: LaneOrder::PartsFirst,
                own_order_is_run: true,
            }
        );
        assert_eq!(
            rdna4_map(),
            LaneMap {
                edges: (16, 16),
                depths: &[16, 32],
                units_per_row: 2,
                rows_spanned: 16,
                rows_per_a_unit: 1,
                order: LaneOrder::RowsFirst,
                own_order_is_run: true,
            }
        );
    }

    #[test]
    fn unstated_positions_derive_no_lane_map() {
        assert!(LaneMap::try_from(&TargetProperties::default()).is_err());
    }

    #[test]
    fn simdgroup_layout_derives_no_lane_map() {
        assert!(
            LaneMap::try_from(&TargetProperties {
                mma: MmaProperties {
                    lanes: MmaLanes::Simdgroup,
                    ..Default::default()
                },
            })
            .is_err()
        );
    }

    #[test]
    fn non_32_lane_target_derives_no_lane_map() {
        assert!(
            LaneMap::try_from(&TargetProperties {
                mma: AmdMatrixCore::Mfma(AmdMfma::Cdna3).mma_properties(),
            })
            .is_err()
        );
    }

    #[test]
    fn mismatched_register_properties_derive_no_lane_map() {
        let base = MmaProperties {
            lanes: MmaLanes::MmaSync,
            ..Default::default()
        };
        for invalid in [
            MmaProperties {
                register_size_bits: 64,
                ..base.clone()
            },
            MmaProperties {
                register_layout_a: MatrixLayout::ColMajor,
                ..base.clone()
            },
            MmaProperties {
                register_layout_b: MatrixLayout::RowMajor,
                ..base.clone()
            },
            MmaProperties {
                register_copy_count_b: 2,
                ..base
            },
        ] {
            assert!(LaneMap::try_from(&TargetProperties { mma: invalid }).is_err());
        }
    }

    /// A unit of `m16n8k16` holds quad `u % 4` of `k` along row `u / 4`.
    #[test]
    fn an_m16n8k16_unit_counts_its_quad_first() {
        let map = mma_sync_map();
        assert_eq!(lane_part::harness::<TestRuntime>(13, map), 1);
        assert_eq!(lane_row::harness::<TestRuntime>(13, map), 3);
    }

    /// A unit of RDNA3's `16 × 16` holds the whole `k` of row `u % 16`, the plane's halves alike.
    #[test]
    fn an_rdna3_unit_holds_all_of_k_along_its_row() {
        let map = rdna3_map();
        assert_eq!(lane_part::harness::<TestRuntime>(17, map), 0);
        assert_eq!(lane_row::harness::<TestRuntime>(17, map), 1);
    }

    /// A unit of RDNA4's `16 × 16` holds half `u / 16` of `k` along row `u % 16`.
    #[test]
    fn an_rdna4_unit_holds_half_of_k_along_its_row() {
        let map = rdna4_map();
        assert_eq!(lane_part::harness::<TestRuntime>(17, map), 1);
        assert_eq!(lane_row::harness::<TestRuntime>(17, map), 1);
        assert_eq!(lane_part::harness::<TestRuntime>(3, map), 0);
    }
}
