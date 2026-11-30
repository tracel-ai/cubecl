//! The encoding copy: a float tile written packed, under the block scales it computes
//! ([`Tile::quantize_from`]), the mirror of the decoding copy ([`Tile::dequantize_from`]).

use cubecl::prelude::*;
use cubecl::quant::scheme::{QuantValue, ScaleDtype};
use cubecl_std::quant::round::round_up_to_dtype;
use cubecl_std::tensor::layout::CoordsDyn;

use super::scaled::check_scaled_copy;
use crate::*;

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
    let loads = comptime!(load.counts(&space).iter().product::<usize>());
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
            let inner = comptime!(load.offset_along(offset, space.dimension_at(p)) as u32);
            let coord = start.at(p) + inner;
            at.push(coord);
            push_where_spanned(
                &mut to,
                coord,
                comptime!(from.contains(space.dimension_at(p))),
            );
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
    let blocks = comptime!((load.counts(&space).iter().product::<usize>() * n) as u32);
    // Lanes share a word's blocks where the plane is a word wide; a unit alone, or a plane
    // narrower than a word, takes a word at a time. The plane's width is the launch's, the
    // same for every unit, so the shuffles below are the whole plane's.
    let lanes = lanes_share_words(n, holder);
    let per = select(lanes, 1u32, comptime!(n as u32));
    let shares = blocks.runtime() / per;
    let (within, units, fillers) = fill.copied_units();
    let unit = DimensionDistribution::unit_within(within, fillers) as u32;
    let width = DimensionDistribution::units_within(within, units, fillers) as u32;
    for turn in 0..shares.div_ceil(width) {
        let at = turn * width + unit;
        let held = at < shares;
        // A unit past the scales calibrates the first blocks again, and writes nothing.
        let at = select(held, at, 0u32);
        let block = at * per;
        let start = load.start(block / comptime!(n as u32), &space);
        let c = block % comptime!(n as u32);
        let mut scales = Vector::<f32, N>::empty();
        calibrate_word::<F, N, LW>(
            &mut scales,
            &*this,
            &read,
            &start,
            c,
            per,
            coarse,
            &from,
            line.clone(),
            value,
            two_levels,
        );
        share_across_lanes::<N>(&mut scales, c, lanes);
        if held && c == 0 {
            this.write_scales::<N>(&start, scales);
        }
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
/// block of this tile's load of scales starting at `start` ([`calibrate_block`]).
#[cube]
#[allow(clippy::too_many_arguments)]
fn calibrate_word<F: Float, N: Size, LW: Size>(
    scales: &mut Vector<f32, N>,
    this: &Tile,
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    start: &Coords<u32>,
    c: u32,
    per: u32,
    coarse: f32,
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

/// The scale of the `c`-th block of this tile's load of scales starting at `start`,
/// calibrated: the block read out of `read`, a source spanning `from` in `line`s, every value
/// at its scale's coordinates along the dimensions the scales span and every position along the
/// ones they omit.
#[cube]
#[allow(clippy::too_many_arguments)]
fn calibrate_block<F: Float, LW: Size>(
    this: &Tile,
    read: &Masked<'_, Vector<F, LW>, CoordsDyn>,
    start: &Coords<u32>,
    c: u32,
    coarse: f32,
    #[comptime] from: &Space,
    #[comptime] line: VectorTile,
    #[comptime] value: QuantValue,
    #[comptime] two_levels: bool,
) -> f32 {
    let load = this.vector_tile();
    let packing = this.packing();
    let dtype = comptime!(packing.scale_dtype(this.element()));
    let space = comptime!(this.placement().space.clone());
    let (along, _) = comptime!(load.along_one_dimension("Tile::quantize_from"));
    let block = from.subspace(&from.difference(&space));
    let lines = block.tiles(&line.space());
    let mut most = F::new(0.0);
    #[unroll]
    for l in 0..lines {
        let mut at = Coords::<u32>::new();
        #[unroll]
        for p in 0..from.rank() {
            let dimension = from.dimension_at(p);
            if space.contains(dimension) {
                push_scale_coord(&mut at, start, c, &space, dimension, along);
            } else {
                at.push(comptime!(line.offset_in(l, &block, dimension) as u32).runtime());
            }
        }
        most = max(most, largest::<F, LW>(read.read(line.index(&at, from))));
    }
    f32::cast_from(block_scale::<F>(most, coarse, value, dtype, two_levels))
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

/// The largest magnitude of `line`.
#[cube]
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
#[cube]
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
#[cube]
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

/// Whether each `load` of values spanning `values` is one block alone under its scale, the
/// scales spanning `scales` in `scale_load`s: then a load's own lines calibrate its scale.
fn one_block_a_load(
    load: &VectorTile,
    values: &Space,
    scales: &Space,
    scale_load: &VectorTile,
) -> bool {
    let block = values.subspace(&values.difference(scales));
    scale_load.values() == 1
        && load.values() == block.cells()
        && load.extents().iter().all(|&(dimension, extent)| {
            block.contains(dimension) && block.extent(dimension) == extent
        })
}
