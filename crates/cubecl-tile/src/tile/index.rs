//! A table of `u32` entries an operand carries ([`TileTensorLaunch::indexed`]), read where its
//! window is cut: each row's expert, each tile's group, each group's run of rows.
//!
//! The table's axes are its key dimensions, in order: it holds one entry per tile of the first
//! level of the nest that cuts them, the same entry a kernel would read off `region.coord(key)`
//! itself. The tile reads that entry once, in [`Tile::at`], at the step that cuts the keys, and
//! places its window with it ([`Indexing`]); its reads never touch the table again. Where no level
//! cuts the keys they are one tile, so the table's first entry is the one, read as the tile is
//! served. The scales it carries move with it wherever they span the dimension the entry places, so
//! a routed operand may be quantized.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::memory::base::Overhang;
use cubecl::prelude::*;

use crate::operand::boundary::Boundary;
use crate::operand::decline::Decline;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::partition::level::Level;
use crate::space::step::Step;
use crate::spec::indexing::{Indexing, placed_axis};
use crate::stage::pipeline::payload::base::StageOperand;
use crate::tile::base::{Tile, TileExpand};
use crate::tile::kind::base::{TileKind, TileKindExpand};
use crate::tile::kind::memory::base::Memory;
use crate::tile::placement::Placement;

/// A table as a tile reads it: its entries, its stride along each key, and whether its entry is
/// placed yet. Held by the values' [`Memory`], beside the window it places.
// Read through its expand alone: `Tile::indexed_at` is written at expand time.
#[allow(dead_code)]
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct IndexTable {
    /// The table's entries, read by position.
    entries: Box<[u32]>,
    /// The table's stride along each key, in entries, read by the key's position.
    strides: Coords<u32>,
    #[cube(comptime)]
    indexing: Indexing,
    /// The table's axes, in order: read by position and searched for a cut key.
    #[cube(comptime)]
    keys: Vec<Dimension>,
    /// Whether the entry is read and the window placed: a placed table is never read again.
    #[cube(comptime)]
    placed: bool,
    /// Whether the entry read names a coordinate of the dimension, or a run of at least one; `true`
    /// until it is read. A walk within a tile whose entry is out of range takes no step.
    in_range: bool,
}

#[cube]
impl IndexTable {
    /// `table`, its axes the `keys`, placing as `indexing` says.
    #[allow(dead_code)] // Reached through its expand, from `TileTensor::tile`.
    pub fn new(
        table: &Tensor<u32>,
        #[comptime] keys: Vec<Dimension>,
        #[comptime] indexing: Indexing,
    ) -> IndexTable {
        let mut strides = Coords::<u32>::new();
        #[unroll]
        for i in 0..keys.len() {
            strides.push(table.stride(i) as u32);
        }
        IndexTable {
            entries: unsafe { table.as_slice().as_boxed_unchecked() },
            strides,
            indexing,
            keys,
            placed: comptime!(false),
            in_range: true,
        }
    }

    /// The run whose end is the entry at `at`, `(start, end)`: its start the entry before it
    /// along the one key, or `0` for the first.
    #[allow(dead_code)] // Reached through its expand, from `Tile::indexed_at`.
    pub fn run_ending_at(&self, at: u32) -> (u32, u32) {
        let run = run_entries(at, self.strides.at(0usize), self.entries.len() as u32);
        let start = self.entries[run.start.cast::<usize>()];
        (
            select(at == 0u32, 0u32, start),
            self.entries[run.end.cast::<usize>()],
        )
    }

    /// Where the entry of `step`'s tile of the keys lies in the table.
    #[allow(dead_code)] // Reached through its expand, from `Tile::indexed_at`.
    pub fn position(&self, step: &Step) -> u32 {
        entry_position(step, comptime!(self.keys.as_slice()), &self.strides)
    }

    /// The entry at `at`, or the table's last past it: the table is device data a launch sized,
    /// and a read past it would land outside the buffer.
    #[allow(dead_code)] // Reached through its expand, from `Tile::indexed_at`.
    pub fn entry_at(&self, at: u32) -> u32 {
        self.entries[clamped_position(at, self.entries.len() as u32).cast::<usize>()]
    }

    /// This table with its entry read and placed, `in_range` saying whether the entry named a
    /// coordinate of the dimension, or a run of at least one.
    #[allow(dead_code)] // Reached through its expand, from `Tile::indexed_at`.
    pub fn read_in_range(&self, in_range: bool) -> IndexTable {
        IndexTable {
            entries: self.entries.clone(),
            strides: self.strides.clone(),
            indexing: comptime!(self.indexing.clone()),
            keys: comptime!(self.keys.clone()),
            placed: comptime!(true),
            in_range,
        }
    }
}

/// Whether the run `[from, until)` holds a position.
#[cube]
fn nonempty(from: u32, until: u32) -> bool {
    from < until
}

/// Where the first entry lies: the one a table no level's keys cut is read at.
#[cube]
fn first_entry() -> u32 {
    0u32
}

/// `at` among `len` positions, or the last of them past their end: where a read of a table entry
/// or a coordinate past what holds it lands. Zero positions read the first.
#[cube(harness)]
fn clamped_position(at: u32, len: u32) -> u32 {
    at.min_with(len.max_with(1u32).minus(1u32))
}

/// Where a table reads the entries bounding the run whose end is the entry at a position.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq)]
#[cube(harness)]
pub struct RunEntries {
    /// The entry one `stride` before the end, where the run starts: the first entry for a run
    /// at the first position, whose start is no entry at all.
    pub start: u32,
    /// The entry where the run ends.
    pub end: u32,
}

/// The entries bounding the run whose end is the entry at `at` of a table of `entries` entries,
/// `stride` apart along its one key.
#[cube(harness)]
fn run_entries(at: u32, stride: u32, entries: u32) -> RunEntries {
    RunEntries {
        start: clamped_position(at.max_with(stride).minus(stride), entries),
        end: clamped_position(at, entries),
    }
}

/// Where the entry of `step`'s tile of `keys` lies in a table `strides` apart along each of them.
#[cube]
#[allow(clippy::needless_range_loop)] // `#[unroll]` requires a range loop.
fn entry_position(step: &Step, #[comptime] keys: &[Dimension], strides: &Coords<u32>) -> u32 {
    let mut at = 0u32;
    #[unroll]
    for i in 0..keys.len() {
        let key = comptime!(keys[i]);
        at = at.plus(step.coord(key).cast::<u32>().times(strides.at(i)));
    }
    at
}

/// [`Tile::indexed_at`].
#[cube]
pub fn indexed_at(this: Tile, step: &Step) -> Tile {
    intrinsic!(|scope| {
        let Some(table) = held_table(&this) else {
            return this;
        };
        let cuts = |key: &Dimension| step.level.count(*key).is_some();
        if table.placed || !table.keys.iter().any(cuts) {
            return this;
        }
        assert!(
            table.keys.iter().all(cuts),
            "{}",
            Decline::IndexKeysCutApart(table.keys.clone())
        );
        let at = table.__expand_position_method(scope, step);
        read_index::expand(scope, this, at)
    })
}

/// [`Tile::indexed_whole`].
#[cube]
pub fn indexed_whole(this: Tile) -> Tile {
    read_index(this, first_entry())
}

/// The table `this` holds, where it is a memory window that holds one.
fn held_table(this: &TileExpand) -> Option<&IndexTableExpand> {
    let TileKindExpand::Memory(memory) = this.kind() else {
        return None;
    };
    match memory.index() {
        ComptimeOptionExpand::Some(table) => Some(table),
        ComptimeOptionExpand::None => None,
    }
}

/// This tile placed by the entry at `at` of the table it holds, which is then read.
#[cube]
fn read_index(this: Tile, at: u32) -> Tile {
    intrinsic!(|scope| {
        let Some(table) = held_table(&this) else {
            unreachable!("only a tile holding a table reads it")
        };
        let table = table.clone();
        let (placed, in_range) = match table.indexing {
            Indexing::Coordinate(dimension) => placed_at_entry(&this, scope, &table, at, dimension),
            Indexing::Run(dimension) => placed_within_run(&this, scope, &table, at, dimension),
        };
        let read = table.__expand_read_in_range_method(scope, in_range);
        placed.__expand_with_index_method(scope, read)
    })
}

/// This tile placed at the coordinate the entry at `at` names along `dimension`, and whether it
/// names one of the dimension.
fn placed_at_entry(
    this: &TileExpand,
    scope: &Scope,
    table: &IndexTableExpand,
    at: NativeExpand<u32>,
    dimension: Dimension,
) -> (TileExpand, NativeExpand<bool>) {
    let entry = table.__expand_entry_at_method(scope, at);
    let in_range = names_coordinate::expand(scope, this, dimension, entry);
    let entry = clamped::expand(scope, this, dimension, entry);
    (
        this.__expand_placed_at_method(scope, dimension, entry),
        in_range,
    )
}

/// This tile placed within the run whose end is the entry at `at` along `dimension`, and whether
/// the run holds a position.
fn placed_within_run(
    this: &TileExpand,
    scope: &Scope,
    table: &IndexTableExpand,
    at: NativeExpand<u32>,
    dimension: Dimension,
) -> (TileExpand, NativeExpand<bool>) {
    let (start, end) = table.__expand_run_ending_at_method(scope, at);
    (
        this.__expand_run_within_method(scope, dimension, start, end),
        nonempty::expand(scope, start, end),
    )
}

/// [`Tile::with_index`].
#[cube]
pub fn with_index(this: Tile, table: IndexTable) -> Tile {
    intrinsic!(|_| {
        let mut this = this;
        match this.kind_mut() {
            TileKindExpand::Memory(memory) => memory.set_index(ComptimeOptionExpand::Some(table)),
            _ => panic!("{}", Decline::IndexOfAStatedLayout),
        }
        this
    })
}

/// Whether `coord`, an entry naming a coordinate along `dimension`, lies within the dimension.
#[cube]
fn names_coordinate(this: &Tile, #[comptime] dimension: Dimension, coord: u32) -> bool {
    let memory = this.mem("indexed_at");
    let p = comptime!(placed_axis(&memory.projection(), dimension).unwrap());
    coord < memory.window().bound.at(p)
}

/// `coord`, an entry naming a coordinate along `dimension`, clamped to the dimension unless the
/// operand reads zero past it.
#[cube]
fn clamped(this: &Tile, #[comptime] dimension: Dimension, coord: u32) -> u32 {
    let memory = this.mem("indexed_at");
    let p = comptime!(placed_axis(&memory.projection(), dimension).unwrap());
    let zero = comptime!(
        memory
            .window()
            .boundaries
            .get(p)
            .copied()
            .flatten()
            .is_some_and(Boundary::masks)
    );
    if zero {
        coord
    } else {
        clamped_position(coord, memory.window().bound.at(p))
    }
}

#[cube]
pub fn placed_at(this: &Tile, #[comptime] dimension: Dimension, coord: u32) -> Tile {
    Tile::from_parts(
        TileKind::new_Memory(this.mem("placed_at").placed_at(dimension, coord)),
        this.carried_scales().placed_at(dimension, coord),
        comptime!(Placement::new(
            Level::every(&[(dimension, 1)]).child(&this.placement().space),
            this.placement().depth,
            this.placement().levels.clone()
        )),
        comptime!(this.element()),
    )
}

#[cube]
pub fn run_within(this: &Tile, #[comptime] dimension: Dimension, from: u32, until: u32) -> Tile {
    let until = until.max_with(from);
    Tile::from_parts(
        TileKind::new_Memory(this.mem("run_within").within(
            dimension,
            from.cast::<usize>(),
            until.cast::<usize>(),
        )),
        this.carried_scales().run_within(dimension, from, until),
        comptime!(this.placement().clone()),
        comptime!(this.element()),
    )
}

impl crate::space::WalkBounded for Tile {}

impl crate::space::WalkBoundedExpand for TileExpand {
    fn run_dimension(&self) -> Option<Dimension> {
        run_dimension(self)
    }

    fn runtime_extent(&self, scope: &Scope, dimension: Dimension) -> NativeExpand<usize> {
        self.clone()
            .__expand_runtime_extent_method(scope, dimension)
    }

    fn entry_in_range(&self) -> Option<NativeExpand<bool>> {
        read_entry_in_range(self)
    }
}

/// Whether the entry this tile's table placed it with names something, where it holds a
/// table it has read.
fn read_entry_in_range(this: &TileExpand) -> Option<NativeExpand<bool>> {
    held_table(this)
        .filter(|table| table.placed)
        .map(|table| table.in_range)
}

pub fn run_dimension(this: &TileExpand) -> Option<Dimension> {
    held_table(this)
        .filter(|table| table.placed)
        .and_then(|table| table.indexing.run_dimension())
}

/// [`Tile::inside_run`].
#[cube]
pub fn inside_run(this: &Tile) -> Tile {
    intrinsic!(|_| {
        let mut tile = this.clone();
        if let TileKindExpand::Memory(memory) = tile.kind_mut()
            && memory.access().overhang == Overhang::Run
        {
            memory.access_mut().overhang = Overhang::Fits;
        }
        tile
    })
}

#[cube]
pub fn walked_bound(this: &Memory, #[comptime] p: usize) -> u32 {
    let bound = this.window().bound.at(p);
    let runs = this.runs_along(p);
    if comptime!(runs) {
        bound.minus(this.window().origin.at(p).cast::<u32>())
    } else {
        bound
    }
}

/// [`Memory::runs_along`].
#[cube]
pub fn runs_along(this: &Memory, #[comptime] p: usize) -> comptime_type!(bool) {
    intrinsic!(|_| match &this.index() {
        ComptimeOptionExpand::Some(table) => {
            table.placed
                && matches!(table.indexing, Indexing::Run(dimension)
                    if placed_axis(this.projection(), dimension) == Some(p))
        }
        ComptimeOptionExpand::None => false,
    })
}

/// [`Tile::stage_operand`].
#[cube]
pub fn stage_operand(this: &Tile) -> comptime_type!(StageOperand) {
    intrinsic!(|scope| StageOperand {
        delivery: this.clone().__expand_delivery_method(scope),
        space: this.placement().space.clone(),
        keys: this.pending_keys(),
    })
}

pub fn pending_keys(this: &TileExpand) -> Vec<Dimension> {
    held_table(this)
        .filter(|table| !table.placed)
        .map(|table| table.keys.clone())
        .unwrap_or_default()
}

/// [`Tile::shaped_for`].
#[cube]
pub fn shaped_for(this: &Tile, #[comptime] level: Level) -> Tile {
    intrinsic!(|_| match coordinate_placed_where_cut(this, &level) {
        Some(dimension) => one_wide(this, dimension),
        None => this.clone(),
    })
}

/// The dimension the table `this` holds places a coordinate along, where `level` cuts the keys of
/// that table and it is not read yet.
fn coordinate_placed_where_cut(this: &TileExpand, level: &Level) -> Option<Dimension> {
    let table = held_table(this)?;
    let Indexing::Coordinate(dimension) = table.indexing else {
        return None;
    };
    let cut = table.keys.iter().any(|key| level.count(*key).is_some());
    (!table.placed && cut).then_some(dimension)
}

/// This tile's place, and its spanning scales', one wide along `dimension`; its window unmoved.
fn one_wide(this: &TileExpand, dimension: Dimension) -> TileExpand {
    let mut shaped = this.clone();
    if shaped.placement().space.contains(dimension) {
        shaped.placement_mut().space =
            Level::every(&[(dimension, 1)]).child(&shaped.placement().space);
    }
    *shaped.carried_scales_mut() = this
        .carried_scales()
        .spanning(dimension, &|scale| one_wide(scale, dimension));
    shaped
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn a_position_among_the_positions_is_kept() {
        assert_eq!(clamped_position::harness::<TestRuntime>(0, 5), 0);
        assert_eq!(clamped_position::harness::<TestRuntime>(4, 5), 4);
    }

    #[test]
    fn a_position_past_the_positions_lands_on_the_last() {
        assert_eq!(clamped_position::harness::<TestRuntime>(5, 5), 4);
        assert_eq!(clamped_position::harness::<TestRuntime>(9, 5), 4);
    }

    #[test]
    fn no_positions_land_on_the_first() {
        assert_eq!(clamped_position::harness::<TestRuntime>(3, 0), 0);
    }

    #[test]
    fn a_run_starts_at_the_entry_one_stride_before_its_end() {
        let run = run_entries::harness::<TestRuntime>(6, 3, 9);
        assert_eq!(run, RunEntries { start: 3, end: 6 });
    }

    /// The first run has no entry before it; it reads the first entry, which the table then
    /// ignores for a start of zero.
    #[test]
    fn the_first_run_starts_at_the_first_entry() {
        let run = run_entries::harness::<TestRuntime>(0, 3, 9);
        assert_eq!(run, RunEntries { start: 0, end: 0 });
    }

    #[test]
    fn a_run_past_the_table_reads_its_last_entry() {
        let run = run_entries::harness::<TestRuntime>(12, 3, 9);
        assert_eq!(run, RunEntries { start: 8, end: 8 });
    }
}
