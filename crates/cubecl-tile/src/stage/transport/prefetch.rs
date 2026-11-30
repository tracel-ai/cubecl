//! The straight transport split around a contraction: lines fetched into registers before it,
//! stored into the stage after.

use cubecl::prelude::*;

use super::base::store_line;
use super::padded::read_stage_line;
use super::straight::fill_extent;
use crate::*;

/// Most 32-bit registers of both operands' stages one unit may hold beside an accumulator: a
/// quarter of the 256 a unit addresses on the GPUs this was measured on, the 128 halves a stage
/// was first held at.
pub const MOST_FETCHED_REGISTERS: usize = 64;

/// The turns one unit takes over this stage's lines, unless its shape is not static or its
/// fill does not state the units it deals them to.
#[cube]
#[allow(dead_code)] // Reached through its expand, from `turns` and `fetched_scalars`.
fn known_turns(this: &Memory) -> comptime_type!(Option<usize>) {
    let stage_lines = this.stage_lines().constant();
    let fill = comptime!(this.access().copy.clone());
    comptime!(stage_lines.and_then(|lines| fill.copy_turns(lines as usize)))
}

/// The turns one unit takes over this stage's lines; known wherever
/// [`fetches_straight`](Memory::fetches_straight) holds.
#[cube]
#[allow(dead_code)] // Reached through its expand, from `fetch_straight` and `store_fetched`.
fn turns(this: &Memory) -> comptime_type!(usize) {
    let turns = known_turns(this);
    comptime!(turns.expect("Memory: a stage fetched into registers should have a known share"))
}

#[cube]
#[allow(dead_code)] // Reached through its expand, from `Stages::prefetches_in_registers`.
pub fn fetched_scalars(this: &Memory) -> comptime_type!(Option<usize>) {
    let turns = known_turns(this);
    comptime!(turns.map(|turns| turns * this.store().vector_size()))
}

#[cube]
#[allow(dead_code)] // Reached through its expand, from `Tile::fetches_straight_from`.
pub fn fetches_straight(this: &Memory, src: &Memory) -> comptime_type!(bool) {
    let turns = known_turns(this);
    comptime!(
        turns.is_some()
            && this.layout().order == StageOrder::AsSource
            && this.store().packing().as_stored()
            && src.store().packing().as_stored()
            && this.access().whole
            && !this.access().overhang.masks()
            && this.access().write == Write::Replace
            && this.store().vector_size() == src.store().vector_size()
            && this.projection().is_direct()
            && src.projection().is_direct()
    )
}

#[cube]
pub fn stage_lines(this: &Memory) -> usize {
    let shape = this.layout().physical_shape.clone();
    let plen = shape.len().comptime();
    shape
        .product(comptime!((0..plen).collect::<Vec<_>>()))
        .cast::<usize>()
}

#[cube]
#[allow(dead_code)] // Reached through its expand, from `Stages::prefetched`.
pub fn fetch_straight<T: Numeric, W: Size>(
    this: &Memory,
    src: &Memory,
    #[comptime] space: &Space,
    fetched: &mut Array<Vector<T, W>>,
) {
    // Only past `fetches_straight`: the schedule fetches no other stage into registers.
    let straight = this.fetches_straight(src);
    comptime!(assert!(
        straight,
        "Memory::fetch_straight: only a plain, direct, whole stage of a known share, filled \
         at its source's width, should be fetched into registers"
    ));
    let w = comptime!(this.store().vector_size());
    let fetched_width = W::value();
    comptime!(assert_eq!(
        fetched_width, w,
        "Memory::fetch_straight: registers of one width fetch a stage of another"
    ));
    let check = comptime!(src.access().overhang.masks());
    comptime!(fill_extent(space, w, w, check));
    let layout = this.layout().clone();
    let turns = turns(this);
    let lines = Walk::copy(&comptime!(this.access().copy.clone()), this.stage_lines());
    let s = src.edged(
        src.window_view_storage::<T, W>(comptime!(Guard::Checked)),
        check,
    );
    // Each turn's line is held in a register of its own, so every turn is written out.
    #[unroll]
    for t in 0..turns {
        if lines.takes_turn(t) {
            fetched[t] = read_stage_line::<T, W, W>(
                &s,
                &layout.line_coords(lines.copied_line(t)),
                comptime!(None),
            );
        }
    }
}

#[cube]
#[allow(dead_code)] // Reached through its expand, from `Stages::prefetched`.
pub fn store_fetched<T: Numeric, W: Size>(this: &mut Memory, fetched: &Array<Vector<T, W>>) {
    let turns = turns(&*this);
    let lines = Walk::copy(&comptime!(this.access().copy.clone()), this.stage_lines());
    let layout = this.layout().clone();
    let d = this.lines_storage_mut::<T, W>();
    #[unroll]
    for t in 0..turns {
        if lines.takes_turn(t) {
            store_line::<T, W>(d, &layout, lines.copied_line(t), fetched[t]);
        }
    }
}
