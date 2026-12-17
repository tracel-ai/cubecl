//! The encoding copy: a float tile written packed, under the block scales it computes
//! ([`Tile::quantize_from`]), the mirror of the decoding copy ([`Tile::dequantize_from`]).

use crate::tile::kind::memory::base::Guard;
use crate::tile::packing::view::place_at;
use cubecl::ir::DeviceProperties;
use cubecl::ir::features::Plane;
use cubecl::prelude::*;
use cubecl::quant::scheme::{QuantValue, ScaleDtype};
use cubecl_std::quant::round::round_up_to_dtype;
use cubecl_std::tensor::layout::CoordsDyn;

use super::scaled::check_scaled_copy;
use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::packing::Packing;
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::level::COPIED_LINE_DIMENSION;
use crate::space::walk::base::Walk;
use crate::space::walk::distribution::DimensionDistribution;
use crate::tile::base::Tile;
use crate::tile::kind::memory::view::masked::Masked;
use crate::tile::kind::memory::view::masked_mut::MaskedMut;

#[cube]
pub fn copy_quantized_from<F: Float>(this: &mut Tile, src: &Tile) {
    let coarse = this.carried_scales().coarse();
    let packing = this.packing();
    let value = comptime!(packing.quantized_value(this.element()));
    let scales = this.carried_scales().innermost_scale();
    let space = comptime!(this.placement().space.clone());
    let (load, scale_load) = (this.vector_tile(), scales.vector_tile());
    let fused = comptime!(one_block_a_load(
        &load,
        &space,
        &scales.placement().space,
        &scale_load
    ));
    if !fused {
        calibrate_and_publish::<F>(this, src, coarse, value);
    }
    let sw = comptime!(load.values());
    // The written view borrows its own handle on this tile, which the copy still reads.
    let mut into = this.clone();
    match comptime!(packing) {
        Packing::Plain | Packing::Words { .. } => {
            copy_encoded_as_stored::<F>(&*this, src, &mut into, coarse, sw)
        }
        Packing::Packed { field: _ } => copy_encoded_as_words::<F>(
            &*this,
            src,
            &mut into,
            coarse,
            comptime!(packing.physical(sw)),
        ),
    }
}

/// Calibrate this tile's scales from `src`, then publish them to every unit that reads them
/// back, from wherever they are stored, global memory included.
#[cube]
fn calibrate_and_publish<F: Float>(
    this: &mut Tile,
    src: &Tile,
    coarse: f32,
    #[comptime] value: QuantValue,
) {
    this.carried_scales()
        .calibrate_from::<F>(src, coarse, value);
    match comptime!(this.placement().holder()) {
        ComputeScope::Plane => sync_plane_storage(),
        _ => sync_storage(),
    }
}

/// [`copy_encoded`] into `into` read as its stored element, `sw` values a load.
#[cube]
fn copy_encoded_as_stored<F: Float>(
    this: &Tile,
    src: &Tile,
    into: &mut Tile,
    coarse: f32,
    #[comptime] sw: usize,
) {
    let define!(Stored) = this.element();
    let size!(SW) = sw;
    copy_encoded::<F, Stored, SW>(this, src, into.nd_mut::<Stored, SW>(), coarse);
}

/// [`copy_encoded`] into `into` read as `wp` words a load.
#[cube]
fn copy_encoded_as_words<F: Float>(
    this: &Tile,
    src: &Tile,
    into: &mut Tile,
    coarse: f32,
    #[comptime] wp: usize,
) {
    let size!(WP) = wp;
    copy_encoded::<F, u32, WP>(this, src, into.nd_words_mut::<WP>(), coarse);
}

/// The copy, into `out`: this tile's loads as its buffer holds them, cyclically across the
/// units that fill it.
#[cube]
fn copy_encoded<F: Float, I: Numeric, WP: Size>(
    this: &Tile,
    src: &Tile,
    out: MaskedMut<'_, Vector<I, WP>, CoordsDyn>,
    coarse: f32,
) {
    let (load, line) = (this.vector_tile(), src.vector_tile());
    let lw = comptime!(line.values());
    let size!(LW) = lw;
    let space = comptime!(this.placement().space.clone());
    let from = comptime!(src.placement().space.clone());
    let along = from.dimension_at(from.rank() - 1);
    let varies = this.carried_scales().varies_along(comptime!(along));
    comptime!(check_scaled_copy(
        "Tile::quantize_from",
        &space,
        &from,
        &load,
        lw,
        varies
    ));
    let read = src.nd_packed::<F, LW>(comptime!(Guard::Checked));
    let mut out = out;
    // A window its holder shares is the holder's units' to fill, as a plain copy's is.
    let holder = comptime!(this.placement().holder());
    let fill = this.copy_level();
    let fill = comptime!(fill.held_by(holder));
    let loads = comptime!(load_count(&load, &space));
    // The loads dealt to the units that fill, as a straight fill's lines are.
    for load in Walk::copy(&fill, comptime!(loads).runtime()) {
        encode_load_into::<F, I, WP, LW>(
            this,
            &read,
            &mut out,
            load.coord(COPIED_LINE_DIMENSION) as u32,
            coarse,
            &from,
            line.clone(),
        );
    }
}

/// This tile's `at_load`-th load, its lines read out of `read`, a source spanning `from` read
/// in `line`s, encoded under their scales and written into `out`. Where the load is one block
/// alone under its scale, the scale is calibrated here, from the load's lines, and written
/// beside it; elsewhere it was, and is read back.
#[cube]
fn encode_load_into<F: Float, I: Numeric, WP: Size, LW: Size>(
    this: &Tile,
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    out: &mut MaskedMut<'_, Vector<I, WP>, CoordsDyn>,
    at_load: u32,
    coarse: f32,
    #[comptime] from: &Space,
    #[comptime] line: VectorTile,
) {
    let load = this.vector_tile();
    let (sw, lw) = comptime!((load.values(), line.values()));
    let lines = sw / lw;
    let packing = this.packing();
    let value = comptime!(packing.quantized_value(this.element()));
    let two_levels = comptime!(this.carried_scales().depth() > 1);
    let scales = this.carried_scales().innermost_scale();
    let space = comptime!(this.placement().space.clone());
    let scale_load = scales.vector_tile();
    let fused = comptime!(one_block_a_load(
        &load,
        &space,
        &scales.placement().space,
        &scale_load
    ));
    let rank = space.rank();
    let start = load.start(at_load, &space);
    // The source lines this load holds, `offset` their place in it, where each is read, and
    // the scale it is over.
    let mut held = Array::<Vector<F, LW>>::new(lines);
    let mut over = Array::<f32>::new(lines);
    let mut most = F::new(0.0);
    #[unroll]
    for c in 0..lines {
        let offset = c * lw;
        let mut at = Coords::<u32>::new();
        let mut to = Coords::<u32>::new();
        #[unroll]
        for p in 0..rank {
            let inner =
                comptime!(load.as_stated().offset_along(offset, space.dimension_at(p)) as u32);
            let coord = start.at(p) + inner;
            at.push(coord);
            push_where_spanned(&mut to, coord, from.contains(space.dimension_at(p)));
        }
        held[c] = read.read(line.index(&to, from));
        if fused {
            most = max(most, largest::<F, LW>(held[c]));
        } else {
            over[c] =
                this.carried_scales()
                    .at_coords(&at, space.clone(), comptime!(Guard::Checked));
        }
    }
    write_fused_scale::<F>(
        this, &scales, &mut over, most, coarse, &start, &space, value, two_levels, fused, lines,
    );
    let mut words = Vector::<I, WP>::new(I::from_int(0));
    #[unroll]
    for c in 0..lines {
        let values = encoded::<F, LW>(held[c], over[c], value, two_levels);
        words = place_at::<I, WP, LW>(words, values, c * lw, packing);
    }
    out.write(load.index(&start, &space), words);
}

/// Push `coord` onto `to` where the source spans its dimension, `spanned`.
#[cube]
fn push_where_spanned(to: &mut Coords<u32>, coord: u32, #[comptime] spanned: bool) {
    if spanned {
        to.push(coord);
    }
}

/// Where each load is one block alone under its scale, `fused`, calibrate the scale of the load
/// starting at `start` from `most`, its largest magnitude, write it beside the load into
/// `scales`, and set it as every one of its `lines` lines' scale in `over`.
#[cube]
fn write_fused_scale<F: Float>(
    this: &Tile,
    scales: &Tile,
    over: &mut Array<f32>,
    most: F,
    coarse: f32,
    start: &Coords<u32>,
    #[comptime] space: &Space,
    #[comptime] value: QuantValue,
    #[comptime] two_levels: bool,
    #[comptime] fused: bool,
    #[comptime] lines: usize,
) {
    if fused {
        write_load_scale::<F>(
            this, scales, over, most, coarse, start, space, value, two_levels, lines,
        );
    }
}

/// [`write_fused_scale`] once the load is one block alone under its scale.
#[cube]
fn write_load_scale<F: Float>(
    this: &Tile,
    scales: &Tile,
    over: &mut Array<f32>,
    most: F,
    coarse: f32,
    start: &Coords<u32>,
    #[comptime] space: &Space,
    #[comptime] value: QuantValue,
    #[comptime] two_levels: bool,
    #[comptime] lines: usize,
) {
    let scale_packing = scales.packing();
    let dtype = comptime!(scale_packing.scale_dtype(scales.element()));
    let inner = f32::cast_from(block_scale::<F>(most, coarse, value, dtype, two_levels));
    this.carried_scales()
        .write_at::<Const<1>>(start, space.clone(), Vector::new(inner));
    let effective = if two_levels { inner * coarse } else { inner };
    #[unroll]
    for c in 0..lines {
        over[c] = effective;
    }
}

#[cube]
pub fn calibrate<F: Float>(
    this: &mut Tile,
    src: &Tile,
    coarse: f32,
    #[comptime] value: QuantValue,
    #[comptime] two_levels: bool,
) {
    let (load, line) = (this.vector_tile(), src.vector_tile());
    let n = comptime!(load.values());
    let size!(N) = n;
    let size!(LW) = comptime!(line.values());
    let space = comptime!(this.placement().space.clone());
    let from = comptime!(src.placement().space.clone());
    let read = src.nd_packed::<F, LW>(comptime!(Guard::Checked));
    let holder = comptime!(this.placement().holder());
    let fill = this.copy_level();
    let fill = comptime!(fill.held_by(holder));
    let fill_units = comptime!(fill.copied_units());
    let blocks = comptime!(load_count(&load, &space) * n);
    let block_lines = comptime!(block_line_count(&space, &from, &line));
    let device = comptime::device_properties().comptime();
    if comptime!(uses_plane_cooperative(
        n,
        holder,
        fill_units,
        blocks,
        block_lines,
        &device,
    )) {
        calibrate_plane_cooperative::<F, LW>(this, &read, coarse, &from, line, value, two_levels);
    } else {
        calibrate_per_unit::<F, N, LW>(this, &read, coarse, &from, line, value, two_levels);
    }
}

/// Calibrate each scale of `this` cooperatively across the plane: every lane scans strided lines
/// of the block (`max` over magnitudes reduced via `plane_max`, matching per-unit calibration),
/// and lane 0 computes and writes the scale.
///
/// Assumes `this` holds one scale per load (`load.values() == 1`), is plane-held with full-plane
/// participation, and executes on a device supporting `Plane::Ops` with `plane_size_max > 1`.
#[cube]
fn calibrate_plane_cooperative<F: Float, LW: Size>(
    this: &mut Tile,
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    coarse: f32,
    #[comptime] from: &Space,
    #[comptime] line: VectorTile,
    #[comptime] value: QuantValue,
    #[comptime] two_levels: bool,
) {
    let load = this.vector_tile();
    comptime!(assert_eq!(
        load.values(),
        1,
        "calibrate_plane_cooperative should receive one scale per load"
    ));
    let packing = this.packing();
    let dtype = comptime!(packing.scale_dtype(this.element()));
    let space = comptime!(this.placement().space.clone());
    let blocks = comptime!(ScaleBlocks::from_tile_spaces(
        &load,
        space.clone(),
        from.clone(),
        line.clone(),
    ));
    let lines = comptime!(blocks.line_count());
    let count = comptime!(load_count(&load, &space) as u32);
    let unit = UNIT_POS_PLANE;
    let width = PLANE_DIM;
    for b in 0..count {
        let start = load.start(b, &space);
        let most = plane_block_largest::<F, LW>(read, &start, unit, width, &blocks, lines);
        write_plane_scale::<F>(this, &start, unit, most, coarse, value, dtype, two_levels);
    }
}

/// Largest magnitude of the block at `start`, reduced cooperatively across the plane with `max`
/// and `plane_max` (matching per-unit calibration's NaN-dropping magnitude reduction).
///
/// Assumes every lane of the plane enters together (`unit == UNIT_POS_PLANE`,
/// `width == PLANE_DIM > 1`), the device supports `Plane::Ops`, and `lines == blocks.line_count()`.
#[cube]
fn plane_block_largest<F: Float, LW: Size>(
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    start: &Coords<u32>,
    unit: u32,
    width: u32,
    #[comptime] blocks: &ScaleBlocks,
    #[comptime] lines: usize,
) -> F {
    let mut most = F::new(0.0);
    let mut l = unit;
    while l < comptime!(lines as u32) {
        let at = block_line_at(start, 0u32, comptime!(None), l, blocks);
        most = max(
            most,
            line_largest::<F, LW>(read, &at, &blocks.from, blocks.line.clone()),
        );
        l += width;
    }
    plane_max(most)
}

/// Compute and write a plane-reduced block scale from lane 0 into `this` at `start`.
///
/// Assumes `this` holds one scale per load, `most` is the uniform plane-reduced block maximum,
/// and `unit == UNIT_POS_PLANE`.
#[cube]
fn write_plane_scale<F: Float>(
    this: &mut Tile,
    start: &Coords<u32>,
    unit: u32,
    most: F,
    coarse: f32,
    #[comptime] value: QuantValue,
    #[comptime] dtype: ScaleDtype,
    #[comptime] two_levels: bool,
) {
    if unit == 0 {
        this.write_scales::<Const<1>>(
            start,
            Vector::new(f32::cast_from(block_scale::<F>(
                most, coarse, value, dtype, two_levels,
            ))),
        );
    }
}

/// Calibrate `this`'s scales one unit (or lane-shared word) per block.
#[cube]
fn calibrate_per_unit<F: Float, N: Size, LW: Size>(
    this: &mut Tile,
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    coarse: f32,
    #[comptime] from: &Space,
    #[comptime] line: VectorTile,
    #[comptime] value: QuantValue,
    #[comptime] two_levels: bool,
) {
    let load = this.vector_tile();
    let n = comptime!(load.values());
    let space = comptime!(this.placement().space.clone());
    let holder = comptime!(this.placement().holder());
    let fill = this.copy_level();
    let fill = comptime!(fill.held_by(holder));
    let blocks = comptime!((load_count(&load, &space) * n) as u32);
    // Lanes share a word's blocks where the plane is a word wide; a unit alone, or a plane
    // narrower than a word, takes a word at a time. The plane's width is the launch's, the
    // same for every unit, so the shuffles below are the whole plane's.
    let lanes = lanes_share_words(n, holder);
    let per = select(lanes, 1u32, comptime!(n as u32));
    let shares = blocks.runtime() / per;
    let (within, units, fillers) = fill.copied_units();
    let unit = DimensionDistribution::unit_within(within, fillers) as u32;
    let width = DimensionDistribution::units_within(within, units, fillers) as u32;
    // A block too wide to scan unrolled, one scale a row, is scanned by a team of a plane's
    // lanes rather than by one unit while the others wait: lanes share no word of scales there.
    let wide = comptime!(block_lines(&space, &from, &line) > UNROLLED_BLOCK_LINES);
    let team = if wide {
        select(lanes, 1u32, block_team(shares, width, PLANE_DIM))
    } else {
        1u32.runtime()
    };
    let place = team_place(unit, team, width);
    let team_unit = place.team_unit;
    let member = place.member;
    let teams = place.team_count;
    for turn in 0..shares.div_ceil(teams) {
        let calibrated = calibrated_block(turn, teams, team_unit, shares, per, comptime!(n as u32));
        let start = load.start(calibrated.load, &space);
        let in_load = calibrated.in_load;
        let held = calibrated.held;
        let mut scales = Vector::<f32, N>::empty();
        calibrate_word::<F, N, LW>(
            &mut scales,
            &*this,
            read,
            &start,
            in_load,
            per,
            coarse,
            member,
            team,
            from,
            line.clone(),
            value,
            two_levels,
        );
        merge_team::<N>(&mut scales, team);
        share_across_lanes::<N>(&mut scales, in_load, lanes);
        if held && in_load == 0 && member == 0 {
            this.write_scales::<N>(&start, scales);
        }
    }
}

/// Units scanning one block together where `shares` blocks are dealt to `width` units, lanes of
/// a `plane` wide plane: the largest power of two that the units left over per block hold, that
/// fits in a plane and that divides `width`, so a team never spans two planes. One where every
/// unit already has a block of its own.
#[cube(harness)]
fn block_team(shares: u32, width: u32, plane: u32) -> u32 {
    let spare = width / max(shares, 1u32);
    let mut team = 1u32;
    #[unroll]
    for _ in 0..MAX_TEAM_DOUBLINGS {
        let next = team * 2u32;
        if next <= spare && next <= plane && width.is_multiple_of(next) {
            team = next;
        }
    }
    team
}

/// Doublings of a team past which no plane is wider: 64 lanes.
const MAX_TEAM_DOUBLINGS: u32 = 6;

/// The scales each lane of a team calibrated from its share of the lines, merged across the
/// team: a block's scale grows with its largest magnitude, so the largest of the shares' scales
/// is the block's.
#[cube]
fn merge_team<N: Size>(scales: &mut Vector<f32, N>, team: u32) {
    #[unroll]
    for step in 0..MAX_TEAM_DOUBLINGS {
        let mask = 1u32 << step;
        if mask < team {
            #[unroll]
            for k in 0..N::value() {
                let mine = scales.extract(k);
                scales.insert(k, max(mine, plane_shuffle_xor(mine, mask)));
            }
        }
    }
}

/// The lines one block covers of a source spanning `from` in `line`s, under scales spanning
/// `space`.
fn block_lines(space: &Space, from: &Space, line: &VectorTile) -> usize {
    block_of(space, from).tiles(&line.space())
}

/// The space one block of the scales over `space` covers of a source spanning `from`: the
/// dimensions the scales omit.
fn block_of(space: &Space, from: &Space) -> Space {
    from.subspace(&from.shape().difference(space.shape()).collect::<Vec<_>>())
}

/// Where a unit of a fill lies among the teams the fill's units are cut into.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct TeamPlace {
    /// The unit's team, which takes a share of the blocks as one unit alone would.
    pub team_unit: u32,
    /// The unit's place in its team.
    pub member: u32,
    /// The number of teams the fill's units make.
    pub team_count: u32,
}

/// Where unit `unit` of `width` lies among the teams of `team` units each that the fill's units
/// are cut into.
///
/// # Assumptions
///
/// - `team` is at least one and divides `width`.
#[cube(harness)]
fn team_place(unit: u32, team: u32, width: u32) -> TeamPlace {
    TeamPlace {
        team_unit: unit / team,
        member: unit % team,
        team_count: width / team,
    }
}

/// The block of scales a unit calibrates at one turn of a fill, and where its scale lies.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalibratedBlock {
    /// The load of scales the block's scale lies in.
    pub load: u32,
    /// The scale's place in its load, in scales.
    pub in_load: u32,
    /// Whether the unit holds a block at this turn: a unit past the scales calibrates the first
    /// blocks again, and writes nothing.
    pub held: bool,
}

/// The block unit `unit` of `width` calibrates at turn `turn`, of `shares` shares of `per` blocks
/// each, the scales `n` a load.
#[cube(harness)]
fn calibrated_block(
    turn: u32,
    width: u32,
    unit: u32,
    shares: u32,
    per: u32,
    #[comptime] n: u32,
) -> CalibratedBlock {
    let at = turn * width + unit;
    let held = at < shares;
    let at = select(held, at, 0u32);
    let block = at * per;
    CalibratedBlock {
        load: block / n,
        in_load: block % n,
        held,
    }
}

/// Whether a plane's lanes share the blocks of a word of `n` scales, its holder `holder`: where
/// the word holds several and a plane, a word wide, holds the scales; a unit alone, or a plane
/// narrower than a word, takes a word at a time.
#[cube]
fn lanes_share_words(#[comptime] n: usize, #[comptime] holder: ComputeScope) -> bool {
    if comptime!(n > 1 && holder != ComputeScope::Unit) {
        CUBE_DIM_X >= comptime!(n as u32)
    } else {
        false.runtime()
    }
}

/// Calibrate into `scales` the first `per` of the word of `N` scales starting at the `c`-th
/// block of this tile's load of scales starting at `start` ([`calibrate_block`]), from every
/// `team`-th line from the `member`-th, the share of one lane of a team scanning it together.
#[cube]
fn calibrate_word<F: Float, N: Size, LW: Size>(
    scales: &mut Vector<f32, N>,
    this: &Tile,
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    start: &Coords<u32>,
    c: u32,
    per: u32,
    coarse: f32,
    member: u32,
    team: u32,
    #[comptime] from: &Space,
    #[comptime] line: VectorTile,
    #[comptime] value: QuantValue,
    #[comptime] two_levels: bool,
) {
    #[unroll]
    for k in 0..N::value() {
        if comptime!(k as u32) < per {
            scales.insert(
                k,
                calibrate_block::<F, LW>(
                    this,
                    read,
                    start,
                    c + comptime!(k as u32),
                    coarse,
                    member,
                    team,
                    from,
                    line.clone(),
                    value,
                    two_levels,
                ),
            );
        }
    }
}

/// Where the plane's `lanes` share a word, hand each lane the word's scales, the one the lane
/// `c` blocks into it calibrated first.
#[cube]
fn share_across_lanes<N: Size>(scales: &mut Vector<f32, N>, c: u32, lanes: bool) {
    if lanes {
        gather_lane_scales::<N>(scales, c);
    }
}

/// [`share_across_lanes`] once the lanes share the word.
#[cube]
fn gather_lane_scales<N: Size>(scales: &mut Vector<f32, N>, c: u32) {
    let scale = scales.extract(0usize);
    let first = UNIT_POS_PLANE - c;
    #[unroll]
    for k in 0..N::value() {
        scales.insert(k, plane_shuffle(scale, first + comptime!(k as u32)));
    }
}

/// The blocks one scale each covers of a source.
#[derive(Clone, Debug)]
struct ScaleBlocks {
    /// The dimension the blocks step along.
    pub along: Dimension,
    /// The space the scales span.
    pub space: Space,
    /// The space the source spans.
    pub from: Space,
    /// The space of one block.
    pub block: Space,
    /// The lines the source is read in.
    pub line: VectorTile,
}

impl ScaleBlocks {
    /// Block geometry for a scale tile spanning `space` with `load` over a source spanning `from`
    /// read in `line`s.
    ///
    /// Assumes `load` is stated along a single dimension and every dimension of `space` is present
    /// in `from`.
    fn from_tile_spaces(load: &VectorTile, space: Space, from: Space, line: VectorTile) -> Self {
        let (along, _) = load.as_stated().along_one_dimension("Tile::quantize_from");
        let block = block_subspace(&space, &from);
        Self {
            along,
            space,
            from,
            block,
            line,
        }
    }

    /// Lines of `self.line` that cover one block.
    ///
    /// Assumes `self.line`'s space divides `self.block`.
    fn line_count(&self) -> usize {
        self.block.tiles(&self.line.space())
    }
}

/// The scale of the `c`-th block of this tile's load of scales starting at `start`, calibrated
/// from every `team`-th line from the `member`-th (every line of a block scanned unrolled): the block read out of `read`, a source spanning `from` in `line`s, every value
/// at its scale's coordinates along the dimensions the scales span and every position along the
/// ones they omit.
#[cube]
fn calibrate_block<F: Float, LW: Size>(
    this: &Tile,
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    start: &Coords<u32>,
    c: u32,
    coarse: f32,
    member: u32,
    team: u32,
    #[comptime] from: &Space,
    #[comptime] line: VectorTile,
    #[comptime] value: QuantValue,
    #[comptime] two_levels: bool,
) -> f32 {
    let load = this.vector_tile();
    let packing = this.packing();
    let dtype = comptime!(packing.scale_dtype(this.element()));
    let space = comptime!(this.placement().space.clone());
    let blocks = comptime!(ScaleBlocks::from_tile_spaces(
        &load,
        space,
        from.clone(),
        line.clone(),
    ));
    let lines = comptime!(blocks.line_count());
    let most = if comptime!(lines <= UNROLLED_BLOCK_LINES) {
        block_largest_unrolled::<F, LW>(read, start, c, &blocks, lines)
    } else {
        block_largest_looped::<F, LW>(read, start, c, member, team, &blocks, lines)
    };
    f32::cast_from(block_scale::<F>(most, coarse, value, dtype, two_levels))
}

/// The largest magnitude of the `lines` lines of the `c`-th block, scanned unrolled
/// ([`block_line_at`] says where each lies).
#[cube]
fn block_largest_unrolled<F: Float, LW: Size>(
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    start: &Coords<u32>,
    c: u32,
    #[comptime] blocks: &ScaleBlocks,
    #[comptime] lines: usize,
) -> F {
    let mut most = F::new(0.0);
    #[unroll]
    for l in 0..lines {
        let at = block_line_at(start, c, comptime!(Some(l)), 0u32, blocks);
        most = max(
            most,
            line_largest::<F, LW>(read, &at, &blocks.from, blocks.line.clone()),
        );
    }
    most
}

/// [`block_largest_unrolled`] over every `team`-th line from the `member`-th, scanned
/// in a loop, each line's place unravelled at run time.
#[cube]
fn block_largest_looped<F: Float, LW: Size>(
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    start: &Coords<u32>,
    c: u32,
    member: u32,
    team: u32,
    #[comptime] blocks: &ScaleBlocks,
    #[comptime] lines: usize,
) -> F {
    let mut most = F::new(0.0);
    for turn in 0..(comptime!(lines as u32) - member).div_ceil(team) {
        let l = member + turn * team;
        let at = block_line_at(start, c, comptime!(None), l, blocks);
        most = max(
            most,
            line_largest::<F, LW>(read, &at, &blocks.from, blocks.line.clone()),
        );
    }
    most
}

/// The largest magnitude of the line at `at` of `read`, a source spanning `from` in `line`s.
#[cube]
fn line_largest<F: Float, LW: Size>(
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    at: &Coords<u32>,
    #[comptime] from: &Space,
    #[comptime] line: VectorTile,
) -> F {
    largest::<F, LW>(read.read(line.index(at, from)))
}

/// Push onto `at` the scale's coordinate along `dimension`, one the scales over `space` span,
/// read off `start`: `c` blocks past it along `along`, the dimension the blocks step along.
#[cube]
fn push_scale_coord(
    at: &mut Coords<u32>,
    start: &Coords<u32>,
    c: u32,
    #[comptime] space: &Space,
    #[comptime] dimension: Dimension,
    #[comptime] along: Dimension,
) {
    let coord = start.at(space.position(dimension));
    if dimension == along {
        at.push(coord + c);
    } else {
        at.push(coord);
    }
}

/// The lines of a block past which its scan is a loop rather than unrolled: a block of 32 values is
/// a few lines, but one scale a row makes the block the whole row, thousands of lines a shader
/// compiler does not take unrolled.
const UNROLLED_BLOCK_LINES: usize = 64;

/// Where the `l`-th line of the `c`-th of `blocks` of a load starting at `start` lies in their
/// source: at the scale's coordinates along the dimensions the scales span, the block's `c` along
/// the dimension the blocks step along, and at the line's own place along the ones they omit,
/// which the block spans. `fixed` is the line's number where it is known at expansion; otherwise
/// it is `l`, unravelled at run time over the order the block's lines are walked in.
#[cube]
fn block_line_at(
    start: &Coords<u32>,
    c: u32,
    #[comptime] fixed: Option<usize>,
    l: u32,
    #[comptime] blocks: &ScaleBlocks,
) -> Coords<u32> {
    let mut at = Coords::<u32>::new();
    #[unroll]
    for p in 0..blocks.from.rank() {
        let dimension = blocks.from.dimension_at(p);
        if blocks.space.contains(dimension) {
            push_scale_coord(&mut at, start, c, &blocks.space, dimension, blocks.along);
        } else {
            push_line_coord(
                &mut at,
                fixed,
                l,
                blocks.line.clone(),
                &blocks.block,
                dimension,
            );
        }
    }
    at
}

/// Push onto `at` the line's own place along `dimension`, one the block spans: the `fixed`-th
/// line's where it is known at expansion, otherwise the `l`-th's, unravelled at run time.
#[cube]
fn push_line_coord(
    at: &mut Coords<u32>,
    #[comptime] fixed: Option<usize>,
    l: u32,
    #[comptime] line: VectorTile,
    #[comptime] block: &Space,
    #[comptime] dimension: Dimension,
) {
    match fixed {
        Some(fixed) => {
            at.push(comptime!(line.as_stated().offset_in(fixed, block, dimension) as u32).runtime())
        }
        None => at.push(line_offset_in(l, line.clone(), block, dimension)),
    }
}

/// [`StatedVectorTile::offset_in`] of a line counted at run time: its number unravelled over the
/// order `block`'s lines are walked in, which is known at expansion.
///
/// [`StatedVectorTile::offset_in`]: crate::layout::storage::vector_tile::StatedVectorTile::offset_in
#[cube]
fn line_offset_in(
    l: u32,
    #[comptime] line: VectorTile,
    #[comptime] block: &Space,
    #[comptime] dimension: Dimension,
) -> u32 {
    let order = line.as_stated().order(block);
    let p = block.position(dimension);
    let mut rest = l;
    let mut loads = 0u32;
    #[unroll]
    for i in 0..order.len() {
        let (at, count, step) = comptime!(order[order.len() - 1 - i]);
        if at == p {
            loads += (rest % comptime!(count as u32)) * comptime!(step as u32);
        }
        rest /= comptime!(count as u32);
    }
    loads * comptime!(line.extent_along(dimension) as u32)
}

/// The largest magnitude of `line`.
#[cube(harness)]
fn largest<F: Float, N: Size>(line: Vector<F, N>) -> F {
    let mut most = F::new(0.0);
    #[unroll]
    for e in 0..N::value() {
        most = max(most, F::abs(line.extract(e)));
    }
    most
}

/// A block's scale, its largest magnitude `most`, as burn calibrates it for values written as
/// `value`: the block's range, twice its largest, over the format's, in the source's element,
/// rounded up to `dtype`, which never clips the block's largest. Spelled as burn's ops: a
/// device's fast division rounds `2a / (b - a)` and `a / ((b - a) / 2)` apart. Under a coarser
/// scale, `coarse`, where `two_levels`, the block's is taken relative to it, in `f32`.
#[cube(harness)]
fn block_scale<F: Float>(
    most: F,
    coarse: f32,
    #[comptime] value: QuantValue,
    #[comptime] dtype: ScaleDtype,
    #[comptime] two_levels: bool,
) -> F {
    let (low, high) = value.range();
    let wanted = most * F::new(2.0) / F::new(comptime!((high - low) as f64));
    if two_levels {
        round_up_to_dtype::<F>(F::cast_from(f32::cast_from(wanted) / coarse), dtype)
    } else {
        round_up_to_dtype::<F>(wanted, dtype)
    }
}

/// `line` over `scale`, its effective scale, on `value`'s grid: a float format clamped to its
/// range, an integer one rounded to the nearest integer and clamped. Divided in the source's
/// element, as burn divides, or in `f32` under a coarser scale (`two_levels`). An all-zero
/// block's scale is zero, which no value is over: its values are zero.
#[cube(harness)]
fn encoded<F: Float, N: Size>(
    line: Vector<F, N>,
    scale: f32,
    #[comptime] value: QuantValue,
    #[comptime] two_levels: bool,
) -> Vector<f32, N> {
    let (scaled, zero) = if two_levels {
        (
            Vector::<f32, N>::cast_from(line) / Vector::new(scale),
            scale == 0.0,
        )
    } else {
        scaled_in_source::<F, N>(line, scale)
    };
    let (low, high) = value.range();
    let on_grid = match value {
        QuantValue::E2M1 | QuantValue::E4M3 | QuantValue::E5M2 => {
            clamp(scaled, Vector::new(low), Vector::new(high))
        }
        _ => clamp(Vector::round(scaled), Vector::new(low), Vector::new(high)),
    };
    select(zero, Vector::new(0.0), on_grid)
}

/// [`encoded`]'s `line` over `scale` divided in the source's element, and whether the scale is
/// zero.
#[cube]
fn scaled_in_source<F: Float, N: Size>(line: Vector<F, N>, scale: f32) -> (Vector<f32, N>, bool) {
    let scale = F::cast_from(scale);
    (
        Vector::<f32, N>::cast_from(line / Vector::new(scale)),
        scale == F::new(0.0),
    )
}

/// Total stated `load` tiles needed to cover `space`.
///
/// Assumes `load` is stated and divides `space` along every dimension `load` spans.
fn load_count(load: &VectorTile, space: &Space) -> usize {
    load.as_stated().counts(space).iter().product()
}

/// The subspace of `from` outside `space`: the dimensions one scale block covers.
///
/// Assumes every dimension of `space` is present in `from`.
fn block_subspace(space: &Space, from: &Space) -> Space {
    from.subspace(&from.shape().difference(space.shape()).collect::<Vec<_>>())
}

/// Lines of `line` that cover one block of `from` outside `space`.
///
/// Assumes every dimension of `space` is present in `from`, and `line`'s space divides that
/// block subspace.
fn block_line_count(space: &Space, from: &Space, line: &VectorTile) -> usize {
    block_subspace(space, from).tiles(&line.space())
}

/// Whether calibration scans each block cooperatively across the plane rather than assigning one
/// block per unit: requires one scale per load, a plane-held scale tile with full-plane fill
/// participation, a device supporting `Plane::Ops` with `plane_size_max > 1`, and either a single
/// block or a block deeper than [`UNROLLED_BLOCK_LINES`].
fn uses_plane_cooperative(
    scales_per_load: usize,
    holder: ComputeScope,
    fill_units: (ComputeScope, Option<usize>, usize),
    blocks: usize,
    block_lines: usize,
    device: &DeviceProperties,
) -> bool {
    let (within, units, fillers) = fill_units;
    scales_per_load == 1
        && holder == ComputeScope::Plane
        && within == ComputeScope::Plane
        && units.is_none()
        && fillers == 0
        && device.features.plane.contains(Plane::Ops)
        && device.hardware.plane_size_max > 1
        && (blocks == 1 || block_lines > UNROLLED_BLOCK_LINES)
}

/// Whether each `load` of values spanning `values` is one block alone under its scale, the
/// scales spanning `scales` in `scale_load`s: then a load's own lines calibrate its scale.
///
/// Assumes every dimension of `scales` is present in `values`.
fn one_block_a_load(
    load: &VectorTile,
    values: &Space,
    scales: &Space,
    scale_load: &VectorTile,
) -> bool {
    let block = block_subspace(scales, values);
    scale_load.values() == 1
        && load.values() == block.cells()
        && load.extents().iter().all(|&(dimension, extent)| {
            block.contains(dimension) && block.extent(dimension) == extent
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn a_team_of_one_holds_each_unit_alone() {
        assert_eq!(
            team_place::harness::<TestRuntime>(5, 1, 32),
            TeamPlace {
                team_unit: 5,
                member: 0,
                team_count: 32,
            }
        );
    }

    #[test]
    fn a_team_of_four_places_a_unit_by_its_quotient_and_remainder() {
        assert_eq!(
            team_place::harness::<TestRuntime>(13, 4, 32),
            TeamPlace {
                team_unit: 3,
                member: 1,
                team_count: 8,
            }
        );
    }

    #[test]
    fn a_unit_calibrates_the_block_its_turn_reaches() {
        assert_eq!(
            calibrated_block::harness::<TestRuntime>(1, 4, 2, 10, 3, 4),
            CalibratedBlock {
                load: 4,
                in_load: 2,
                held: true,
            }
        );
    }

    #[test]
    fn the_first_unit_at_the_first_turn_calibrates_the_first_block() {
        assert_eq!(
            calibrated_block::harness::<TestRuntime>(0, 4, 0, 10, 1, 4),
            CalibratedBlock {
                load: 0,
                in_load: 0,
                held: true,
            }
        );
    }

    #[test]
    fn the_last_share_is_held() {
        assert_eq!(
            calibrated_block::harness::<TestRuntime>(2, 4, 1, 10, 1, 4),
            CalibratedBlock {
                load: 2,
                in_load: 1,
                held: true,
            }
        );
    }

    #[test]
    fn a_unit_past_the_shares_calibrates_the_first_block_unheld() {
        assert_eq!(
            calibrated_block::harness::<TestRuntime>(2, 4, 3, 10, 3, 4),
            CalibratedBlock {
                load: 0,
                in_load: 0,
                held: false,
            }
        );
    }

    #[test]
    fn a_unit_with_a_block_of_its_own_scans_it_alone() {
        assert_eq!(block_team::harness::<TestRuntime>(256, 256, 32), 1);
    }

    #[test]
    fn units_left_over_scan_a_block_together_within_a_plane() {
        assert_eq!(block_team::harness::<TestRuntime>(4, 256, 32), 32);
    }

    #[test]
    fn a_team_holds_only_the_units_left_over_per_block() {
        assert_eq!(block_team::harness::<TestRuntime>(24, 256, 32), 8);
    }

    #[test]
    fn a_team_divides_the_units_so_it_never_spans_two_planes() {
        assert_eq!(block_team::harness::<TestRuntime>(1, 96, 64), 32);
    }

    #[test]
    fn the_largest_magnitude_of_a_line_may_be_negative() {
        let most = largest::harness::<TestRuntime, f32, Const<4>>(&[1.0, -3.0, 2.0, 0.5]);
        assert_eq!(most, 3.0);
    }

    #[test]
    fn a_block_scale_maps_its_largest_onto_the_formats_range() {
        let scale = block_scale::harness::<TestRuntime, f32>(
            127.0,
            1.0,
            QuantValue::Q8S,
            ScaleDtype::F32,
            false,
        );
        assert_eq!(scale, 1.0);
    }

    #[test]
    fn a_block_scale_under_a_coarse_one_is_relative_to_it() {
        let scale = block_scale::harness::<TestRuntime, f32>(
            127.0,
            2.0,
            QuantValue::Q8S,
            ScaleDtype::F32,
            true,
        );
        assert_eq!(scale, 0.5);
    }

    #[test]
    fn an_integer_encoding_rounds_and_clamps() {
        let codes = encoded::harness::<TestRuntime, f32, Const<4>>(
            &[2.0, -5.2, 600.0, 0.8],
            2.0,
            QuantValue::Q8S,
            false,
        );
        assert_eq!(codes, vec![1.0, -3.0, 127.0, 0.0]);
    }

    #[test]
    fn a_float_encoding_clamps_without_rounding() {
        let codes = encoded::harness::<TestRuntime, f32, Const<2>>(
            &[3.0, 1000.0],
            2.0,
            QuantValue::E4M3,
            false,
        );
        assert_eq!(codes, vec![1.5, 448.0]);
    }

    #[test]
    fn an_encoding_under_a_coarse_scale_divides_in_f32() {
        let codes = encoded::harness::<TestRuntime, f32, Const<2>>(
            &[4.0, -4.0],
            4.0,
            QuantValue::Q8S,
            true,
        );
        assert_eq!(codes, vec![1.0, -1.0]);
    }

    #[test]
    fn a_zero_scale_encodes_zeros() {
        let codes = encoded::harness::<TestRuntime, f32, Const<2>>(
            &[0.0, 0.0],
            0.0,
            QuantValue::Q8S,
            false,
        );
        assert_eq!(codes, vec![0.0, 0.0]);
    }

    fn plane_device(plane_ops: bool, plane_size_max: u32) -> DeviceProperties {
        use cubecl::ir::features::Features;
        use cubecl::ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
        use cubecl::profile::TimingMethod;

        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: None,
            plane_size_min: plane_size_max,
            plane_size_max,
            max_bindings: 32,
            max_shared_memory_size: 65536,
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
        let mut device = DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            hardware,
            TimingMethod::Device,
            DeviceIdentity {
                name: "test".to_string(),
                fingerprint: "test".to_string(),
                physical: None,
            },
        );
        if plane_ops {
            device.features.plane.insert(Plane::Ops);
        }
        device
    }

    const FULL_PLANE: (ComputeScope, Option<usize>, usize) = (ComputeScope::Plane, None, 0);

    #[test]
    fn plane_cooperative_calibration_activates_for_single_block_on_plane_device() {
        let device = plane_device(true, 32);
        assert!(uses_plane_cooperative(
            1,
            ComputeScope::Plane,
            FULL_PLANE,
            1,
            4,
            &device
        ));
    }

    #[test]
    fn plane_cooperative_calibration_activates_for_deep_blocks_past_unroll_limit() {
        let device = plane_device(true, 32);
        assert!(uses_plane_cooperative(
            1,
            ComputeScope::Plane,
            FULL_PLANE,
            4,
            UNROLLED_BLOCK_LINES + 1,
            &device
        ));
    }

    #[test]
    fn plane_cooperative_calibration_skips_multi_block_unrollable_tiles() {
        let device = plane_device(true, 32);
        assert!(!uses_plane_cooperative(
            1,
            ComputeScope::Plane,
            FULL_PLANE,
            4,
            UNROLLED_BLOCK_LINES,
            &device
        ));
    }

    #[test]
    fn plane_cooperative_calibration_skips_packed_scale_loads() {
        let device = plane_device(true, 32);
        assert!(!uses_plane_cooperative(
            4,
            ComputeScope::Plane,
            FULL_PLANE,
            1,
            UNROLLED_BLOCK_LINES + 1,
            &device
        ));
    }

    #[test]
    fn plane_cooperative_calibration_skips_non_plane_holders() {
        let device = plane_device(true, 32);
        assert!(!uses_plane_cooperative(
            1,
            ComputeScope::Unit,
            FULL_PLANE,
            1,
            UNROLLED_BLOCK_LINES + 1,
            &device
        ));
        assert!(!uses_plane_cooperative(
            1,
            ComputeScope::Cube,
            FULL_PLANE,
            1,
            UNROLLED_BLOCK_LINES + 1,
            &device
        ));
    }

    #[test]
    fn plane_cooperative_calibration_skips_partial_plane_participation() {
        let device = plane_device(true, 32);
        assert!(!uses_plane_cooperative(
            1,
            ComputeScope::Plane,
            (ComputeScope::Unit, Some(1), 0),
            1,
            UNROLLED_BLOCK_LINES + 1,
            &device
        ));
        assert!(!uses_plane_cooperative(
            1,
            ComputeScope::Plane,
            (ComputeScope::Plane, Some(16), 0),
            1,
            UNROLLED_BLOCK_LINES + 1,
            &device
        ));
        assert!(!uses_plane_cooperative(
            1,
            ComputeScope::Plane,
            (ComputeScope::Plane, None, 1),
            1,
            UNROLLED_BLOCK_LINES + 1,
            &device
        ));
    }

    #[test]
    fn plane_cooperative_calibration_skips_devices_without_plane_ops() {
        let device = plane_device(false, 32);
        assert!(!uses_plane_cooperative(
            1,
            ComputeScope::Plane,
            FULL_PLANE,
            1,
            UNROLLED_BLOCK_LINES + 1,
            &device
        ));
    }

    #[test]
    fn plane_cooperative_calibration_skips_single_lane_planes() {
        let device = plane_device(true, 1);
        assert!(!uses_plane_cooperative(
            1,
            ComputeScope::Plane,
            FULL_PLANE,
            1,
            UNROLLED_BLOCK_LINES + 1,
            &device
        ));
    }

    #[test]
    fn block_line_count_counts_lines_covering_dimensions_outside_scales() {
        const ROW: Dimension = Dimension(0);
        const COL: Dimension = Dimension(1);
        let scales = Space::new(&[(ROW, 4)]);
        let source = Space::new(&[(ROW, 4), (COL, 128)]);
        let line = VectorTile::run(COL, 4);
        assert_eq!(block_line_count(&scales, &source, &line), 32);
    }

    #[test]
    fn load_count_counts_stated_loads_covering_a_space() {
        const ROW: Dimension = Dimension(0);
        const COL: Dimension = Dimension(1);
        let space = Space::new(&[(ROW, 4), (COL, 16)]);
        let load = VectorTile::run(COL, 4);
        assert_eq!(load_count(&load, &space), 16);
    }
}
