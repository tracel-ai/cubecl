//! The straight transport split around a contraction: lines fetched into registers before it,
//! stored into the stage after.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::memory::base::Guard;
use cubecl::prelude::*;

use super::base::store_line;
use super::padded::read_stage_line;
use super::straight::fill_extent;
use crate::layout::row_arrangement::stage_order::StageOrder;
use crate::operand::storage::Write;
use crate::space::base::Space;
use crate::space::walk::base::Walk;
use crate::tile::kind::memory::base::Memory;

/// Share of a unit's addressable 32-bit registers available for stage-fill prefetching beside
/// accumulators and address state (one quarter).
const FETCH_REGISTER_SHARE_DIVISOR: usize = 4;

/// Maximum 32-bit registers one unit may hold for stage-fill prefetching in `scope`, derived as
/// one quarter of `HardwareProperties::unit_register_count`. Returns `0` when the scope names no
/// device or the device states no register count.
pub fn register_budget_of(scope: &Scope) -> usize {
    scope
        .state()
        .device_properties
        .as_ref()
        .and_then(|device| device.hardware.unit_register_count())
        .map_or(0, |count| count.div_ceil(FETCH_REGISTER_SHARE_DIVISOR))
}

/// [`register_budget_of`] read off the device the kernel expands for.
#[cube]
pub fn register_budget() -> comptime_type!(usize) {
    intrinsic!(|scope| register_budget_of(scope))
}

/// 32-bit registers a unit holds of a fill copying its source's lines as they lie: `turns`
/// loads of `width` values of `bits` bits each.
pub(crate) fn straight_registers(turns: usize, width: usize, bits: usize) -> usize {
    (turns * width * bits).div_ceil(u32::BITS as usize)
}

/// 32-bit registers a unit holds of a fill decoding a packed source: each of `turns` loads of
/// `width` values of `bits` bits as the words it is stored in, and the word of the block scale
/// each of the lines of `line` values it lands is decoded under.
pub(crate) fn decoded_registers(turns: usize, width: usize, bits: usize, line: usize) -> usize {
    turns * ((width * bits).div_ceil(u32::BITS as usize) + width / line)
}

/// Whether `registers` 32-bit registers a unit, counting the lines it fetches and not the
/// addresses it keeps, fit within `budget`.
pub fn fits_registers(registers: usize, budget: usize) -> bool {
    budget > 0 && registers <= budget
}

/// The turns one unit takes over this stage's lines, unless its shape is not static or its
/// fill does not state the units it deals them to.
#[cube]
fn known_turns(this: &Memory) -> comptime_type!(Option<usize>) {
    let stage_lines = this.stage_lines().constant();
    let fill = comptime!(this.access().copy.clone());
    comptime!(stage_lines.and_then(|lines| fill.copy_turns(lines as usize)))
}

/// The turns one unit takes over this stage's lines; known wherever
/// [`fetches_straight`](Memory::fetches_straight) holds.
#[cube]
fn turns(this: &Memory) -> comptime_type!(usize) {
    let turns = known_turns(this);
    comptime!(turns.expect("Memory: a stage fetched into registers should have a known share"))
}

#[cube]
pub fn fetched_scalars(this: &Memory) -> comptime_type!(Option<usize>) {
    let turns = known_turns(this);
    comptime!(turns.map(|turns| turns * this.store().vector_size()))
}

#[cube]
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A straight fill holds its loads whole; a decoding fill holds their words and a scale word
    /// per landed line.
    #[test]
    fn a_fill_holds_its_loads_in_registers() {
        assert_eq!(straight_registers(2, 8, 16), 8);
        assert_eq!(decoded_registers(2, 8, 4, 4), 2 * (1 + 2));
    }

    /// A fill is held up to its register budget and refused past it.
    #[test]
    fn a_fill_fits_up_to_its_budget() {
        assert!(fits_registers(64, 64));
        assert!(!fits_registers(65, 64));
    }

    /// A zero budget never batches loads in registers.
    #[test]
    fn zero_budget_refuses_prefetch() {
        assert!(!fits_registers(0, 0));
    }

    /// Missing device properties or an unstated register count both yield a zero budget.
    #[test]
    fn unstated_device_registers_yield_zero_budget() {
        use std::sync::Arc;
        let scope = crate::test_scope::test_scope();
        assert_eq!(register_budget_of(&scope), 0);

        scope.state_mut().device_properties = Some(Arc::new(crate::test_scope::bare_device()));
        assert_eq!(register_budget_of(&scope), 0);
    }

    /// The prefetch register budget is a quarter of the device's unit register count, rounded up.
    #[test]
    fn register_budget_is_a_quarter_of_unit_registers() {
        use std::sync::Arc;
        let scope = crate::test_scope::test_scope();

        let mut rounded = crate::test_scope::bare_device();
        rounded.hardware.max_unit_register_count = Some(255);
        scope.state_mut().device_properties = Some(Arc::new(rounded));
        assert_eq!(register_budget_of(&scope), 64);

        let mut exact = crate::test_scope::bare_device();
        exact.hardware.max_unit_register_count = Some(128);
        scope.state_mut().device_properties = Some(Arc::new(exact));
        assert_eq!(register_budget_of(&scope), 32);
    }
}
