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

use cubecl::prelude::*;

use crate::stage::pipeline::payload::base::StageOperand;
use crate::*;

/// What an operand's table entry places. The table's own axes are its keys
/// ([`TileTensorLaunch::indexed`]).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Indexing {
    /// The entry is the operand's coordinate along `dimension`, which no level may cut: each row's
    /// expert, keyed by the row; each tile's group, keyed by the row dimension a level cuts in
    /// tiles. The dimension is one wide below it, so a contraction sees one slab. An entry past the
    /// dimension names nothing: the tile holds nothing to walk ([`Region::walk_within`]), and a
    /// read of it outside a walk reads the last coordinate, unless the operand checks the dimension
    /// with [`Boundary::Zero`], where it reads zero.
    Coordinate(Dimension),
    /// The entry is where the operand's run along `dimension` ends, and the one before it along the
    /// key where it starts (`0` for the first): each group's rows packed end to end, the table
    /// their cumulative ends. The operand reads zero past the run, and a walk over its window along
    /// `dimension` steps the run alone where the dimension is dynamic. A run that ends before it
    /// starts is empty, and holds nothing to walk. No level at or above the key's may cut
    /// `dimension`.
    Run(Dimension),
}

impl Indexing {
    /// The dimension the entry places.
    pub fn dimension(&self) -> Dimension {
        match self {
            Indexing::Coordinate(dimension) | Indexing::Run(dimension) => *dimension,
        }
    }
}

impl Indexing {
    /// What an operand of `values` owes an index keyed by `keys`, checked as the table is bound.
    ///
    /// # Errors
    ///
    /// The [`Decline`] naming the first rule the statement breaks.
    pub(crate) fn validate(
        &self,
        values: &TileSpec,
        width: usize,
        keys: &[Dimension],
    ) -> Result<(), Decline> {
        let dimension = self.dimension();
        if !values.dimensions().contains(&dimension) {
            return Err(Decline::IndexOfADimensionNotSpanned(dimension));
        }
        if keys.is_empty() || keys.contains(&dimension) {
            return Err(Decline::IndexKeyedByItsDimension(dimension));
        }
        if matches!(self, Indexing::Run(_)) && keys.len() != 1 {
            return Err(Decline::RunKeyedByMany(keys.len()));
        }
        self.places(values, width)
    }

    /// What an operand bound `width` values a line owes where an entry moves its window, the
    /// values' or a scale's spanning the placed dimension: a buffer that is not paged, one axis of
    /// which is the dimension alone, read one value a line where that axis is the innermost, since
    /// an entry is an element and a line would straddle two. A coordinate moves that one axis by its
    /// stride, so the buffer may be storage-tiled along its other axes, as a stack of matrices
    /// stored in tiles is, slab by slab; no stored tile may span the dimension. A run is placed over
    /// a buffer's labelled axes alone, as [`Tile::within`] places, never a storage-tiled one.
    ///
    /// # Errors
    ///
    /// The [`Decline`] naming the first rule `spec` breaks.
    pub(crate) fn places(&self, spec: &TileSpec, width: usize) -> Result<(), Decline> {
        let projection = &spec.projection();
        if spec.paging().is_some() || self.meets_stated_layout(spec) {
            return Err(Decline::IndexOfAStatedLayout);
        }
        let Some(axis) = placed_axis(projection, self.dimension()) else {
            return Err(Decline::IndexOfAStatedLayout);
        };
        if axis + 1 == projection.physical_rank() && (width > 1 || !spec.packing().as_stored()) {
            Err(Decline::IndexAlongALine(self.dimension()))
        } else {
            Ok(())
        }
    }

    /// Where in `levels` the table is read: the first level that cuts a key, which must cut them
    /// all, and below which (for a run, at or above which) no level cuts the placed dimension;
    /// `None` where no level cuts the keys, which are then one tile, read as the tile is served.
    ///
    /// # Errors
    ///
    /// The [`Decline`] naming the first rule the nest breaks.
    pub(crate) fn read_at(
        &self,
        keys: &[Dimension],
        levels: &[Level],
    ) -> Result<Option<usize>, Decline> {
        let cuts = |level: &Level, dimension: Dimension| level.count(dimension).is_some();
        let at = levels
            .iter()
            .position(|level| keys.iter().any(|&key| cuts(level, key)));
        if let Some(at) = at
            && !keys.iter().all(|&key| cuts(&levels[at], key))
        {
            return Err(Decline::IndexKeysCutApart(keys.to_vec()));
        }
        let dimension = self.dimension();
        if self.placed_by_a_level(levels, at) {
            Err(Decline::IndexedDimensionCut(dimension))
        } else {
            Ok(at)
        }
    }
}

impl Indexing {
    /// Whether `spec` states a layout of its own along what this places: a stored tile spanning
    /// the placed dimension for a coordinate; for a run, any storage tiling or gather.
    fn meets_stated_layout(&self, spec: &TileSpec) -> bool {
        let projection = &spec.projection();
        match self {
            Indexing::Coordinate(dimension) => {
                spec.stored_tiles().iter().any(|&(d, _)| d == *dimension)
            }
            Indexing::Run(_) => {
                projection.is_tiled() || !spec.stored_tiles().is_empty() || !projection.is_direct()
            }
        }
    }

    /// The dimension a run places, none for a coordinate.
    fn run_dimension(&self) -> Option<Dimension> {
        match self {
            Indexing::Run(dimension) => Some(*dimension),
            Indexing::Coordinate(_) => None,
        }
    }

    /// Whether a level of `levels` cuts the placed dimension: any for a coordinate, for a run one
    /// at or above `at`, the level the table is read at.
    fn placed_by_a_level(&self, levels: &[Level], at: Option<usize>) -> bool {
        let dimension = self.dimension();
        let cuts = |level: &Level| level.count(dimension).is_some();
        match (self, at) {
            (Indexing::Coordinate(_), _) => levels.iter().any(cuts),
            (Indexing::Run(_), Some(at)) => levels[..=at].iter().any(cuts),
            (Indexing::Run(_), None) => false,
        }
    }
}

/// The buffer axis that is `dimension` alone, which an entry moves the window along.
pub fn placed_axis(projection: &Projection, dimension: Dimension) -> Option<usize> {
    Witness::new(projection, dimension).map(|witness| witness.axis())
}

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

/// [`Region::walk_within`].
#[cube]
pub fn walk_within(this: &Region, tile: &Tile) -> Walk {
    intrinsic!(|scope| {
        let child = this.__expand_child_method(scope);
        let box_space = SpaceExpand::comptime(&child);
        let run = tile
            .run_dimension()
            .filter(|&dimension| box_space.contains(dimension) && box_space.is_dynamic(dimension));
        let sized = match run {
            Some(dimension) => with_extent::expand(
                scope,
                &child,
                box_space.position(dimension),
                tile.clone()
                    .__expand_runtime_extent_method(scope, dimension),
            ),
            None => child,
        };
        let level = this.path().next();
        let mut walk = Walk::__expand_of(scope, &sized, level.clone(), this.clone());
        *walk.run_mut() = run.filter(|&dimension| {
            level.dimensions().eq([dimension]) && !level.is_reversed(dimension)
        });
        // A walk stepping the run itself is as long as the run, empty for an empty one.
        match (read_entry_in_range(tile), walk.run()) {
            (Some(in_range), None) => over_what_is_held::expand(scope, walk, in_range),
            _ => walk,
        }
    })
}

/// `walk`, a fresh one, over all its regions, or none where the tile walked holds nothing.
#[cube]
fn over_what_is_held(walk: Walk, in_range: bool) -> Walk {
    let steps = select(in_range, walk.total(), 0usize);
    walk.range(0usize, steps)
}

/// `space` with the runtime size of its dynamic dimension at `p` set to `extent`.
#[cube]
fn with_extent(space: &Space, #[comptime] p: usize, extent: usize) -> Space {
    let mut sizes = Sequence::<usize>::new();
    #[unroll]
    for i in 0..comptime!(space.rank()) {
        if i == p {
            sizes.push(extent);
        } else {
            sizes.push(space.runtime_extent_at(i));
        }
    }
    Space::with_sizes(&comptime!(space.clone()), sizes)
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

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const EXPERT: Dimension = Dimension(3);

    fn rows_per_tile(tile: usize) -> Level {
        Level::every(&[(M, tile)])
    }

    #[test]
    fn a_table_is_read_at_the_first_level_cutting_its_keys() {
        let levels = [Level::every(&[(N, 4)]), rows_per_tile(2), rows_per_tile(1)];
        let read = Indexing::Coordinate(EXPERT).read_at(&[M], &levels);
        assert_eq!(read, Ok(Some(1)));
    }

    /// No level cuts the keys, so they are one tile: the table's first entry is the one, read as
    /// the tile is served, as a grouped product of a single group reads its one run.
    #[test]
    fn a_table_no_level_cuts_is_read_as_the_tile_is_served() {
        let levels = [Level::every(&[(N, 4)])];
        let read = Indexing::Coordinate(EXPERT).read_at(&[M], &levels);
        assert_eq!(read, Ok(None));
        let walked = [Level::every(&[(K, 4)])];
        assert_eq!(Indexing::Run(K).read_at(&[M], &walked), Ok(None));
    }

    #[test]
    fn keys_cut_at_two_levels_are_refused() {
        let levels = [rows_per_tile(1), Level::every(&[(N, 1)])];
        let read = Indexing::Coordinate(EXPERT).read_at(&[M, N], &levels);
        assert_eq!(read, Err(Decline::IndexKeysCutApart(vec![M, N])));
    }

    #[test]
    fn a_coordinate_a_level_cuts_is_refused() {
        let levels = [rows_per_tile(1), Level::every(&[(EXPERT, 1)])];
        let read = Indexing::Coordinate(EXPERT).read_at(&[M], &levels);
        assert_eq!(read, Err(Decline::IndexedDimensionCut(EXPERT)));
    }

    /// A run is placed whole: a level cutting its dimension at or above the key's would have cut a
    /// window the run has not placed yet.
    #[test]
    fn a_run_cut_before_it_is_placed_is_refused() {
        let above = [rows_per_tile(2), Level::every(&[(EXPERT, 1)])];
        assert_eq!(
            Indexing::Run(M).read_at(&[EXPERT], &above),
            Err(Decline::IndexedDimensionCut(M))
        );
    }

    /// Below the key's level, the run is what a level cutting its dimension walks.
    #[test]
    fn a_run_cut_after_it_is_placed_is_read() {
        let below = [Level::every(&[(EXPERT, 1)]), rows_per_tile(2)];
        assert_eq!(Indexing::Run(M).read_at(&[EXPERT], &below), Ok(Some(0)));
    }

    #[test]
    fn a_coordinate_keyed_by_itself_is_refused() {
        let spec = TileSpec::direct(&[EXPERT, K, N]);
        let refused = Indexing::Coordinate(EXPERT).validate(&spec, 1, &[EXPERT]);
        assert_eq!(refused, Err(Decline::IndexKeyedByItsDimension(EXPERT)));
        let unkeyed = Indexing::Coordinate(EXPERT).validate(&spec, 1, &[]);
        assert_eq!(unkeyed, Err(Decline::IndexKeyedByItsDimension(EXPERT)));
    }

    #[test]
    fn a_paged_operand_is_refused() {
        let mut spec = TileSpec::direct(&[EXPERT, K, N]);
        *spec.paging_mut() = Some(Paging {
            sequence: EXPERT,
            position: K,
            page_position_count: 4,
        });
        let refused = Indexing::Coordinate(EXPERT).validate(&spec, 1, &[M]);
        assert_eq!(refused, Err(Decline::IndexOfAStatedLayout));
    }

    /// The innermost axis may be placed where the operand reads it one value a line: a run along
    /// the rows of a transposed operand.
    #[test]
    fn the_innermost_axis_is_placed_one_value_a_line() {
        let spec = TileSpec::direct(&[N, K]);
        assert_eq!(Indexing::Run(K).validate(&spec, 1, &[M]), Ok(()));
    }

    /// Read in wider lines, a line along the innermost axis would straddle two entries.
    #[test]
    fn the_innermost_axis_read_in_wide_lines_is_refused() {
        let spec = TileSpec::direct(&[N, K]);
        assert_eq!(
            Indexing::Run(K).validate(&spec, 4, &[M]),
            Err(Decline::IndexAlongALine(K))
        );
    }

    /// Packed, a word along the innermost axis would straddle two entries.
    #[test]
    fn the_innermost_axis_of_a_packed_operand_is_refused() {
        let packed =
            TileSpec::direct(&[N, K]).packed(Field::from(cubecl::quant::scheme::QuantValue::Q8S));
        assert_eq!(
            Indexing::Run(K).validate(&packed, 1, &[M]),
            Err(Decline::IndexAlongALine(K))
        );
    }

    /// A stack of matrices stored in tiles, each slab one axis of its own the tiling leaves whole.
    fn tiled_stack(pieces: &[(Dimension, usize)]) -> TileSpec {
        TileSpec::new(Projection::tiled(&[EXPERT, N, K], pieces))
    }

    /// Slabs the tiling leaves whole, each stored tile within one slab.
    fn whole_slabs() -> TileSpec {
        let mut slabs = tiled_stack(&[(EXPERT, 0), (N, 0), (K, 0), (N, 1), (K, 1)]);
        *slabs.stored_tiles_mut() = vec![(K, 8), (N, 8)];
        slabs
    }

    /// A coordinate moves a slab's axis by its stride, so it places one slab.
    #[test]
    fn a_coordinate_places_a_dim_the_storage_tiling_leaves_whole() {
        assert_eq!(
            Indexing::Coordinate(EXPERT).validate(&whole_slabs(), 1, &[M]),
            Ok(())
        );
    }

    #[test]
    fn a_run_over_a_tiled_buffer_is_refused() {
        assert_eq!(
            Indexing::Run(EXPERT).validate(&whole_slabs(), 1, &[M]),
            Err(Decline::IndexOfAStatedLayout)
        );
    }

    #[test]
    fn a_coordinate_the_storage_tiling_splits_is_refused() {
        let split = tiled_stack(&[(EXPERT, 0), (N, 0), (K, 0), (EXPERT, 1), (N, 1), (K, 1)]);
        assert_eq!(
            Indexing::Coordinate(EXPERT).validate(&split, 1, &[M]),
            Err(Decline::IndexOfAStatedLayout)
        );
    }

    #[test]
    fn a_coordinate_a_stored_tile_spans_is_refused() {
        let mut spanned = tiled_stack(&[(EXPERT, 0), (N, 0), (K, 0), (N, 1), (K, 1)]);
        *spanned.stored_tiles_mut() = vec![(EXPERT, 2)];
        assert_eq!(
            Indexing::Coordinate(EXPERT).validate(&spanned, 1, &[M]),
            Err(Decline::IndexOfAStatedLayout)
        );
    }

    /// A packed weight blocks its columns over two dimensions, so its projection is not direct; the
    /// expert is still one axis of its own, which is all a coordinate moves.
    #[test]
    fn a_coordinate_places_a_whole_axis_of_a_gathered_operand_and_a_run_does_not() {
        let block = Dimension(4);
        let spec = TileSpec::new(Projection::new(
            &[EXPERT, K, N, block],
            &[
                PhysicalAxisMap::of(EXPERT),
                PhysicalAxisMap::of(K),
                PhysicalAxisMap::disjoint(&[(N, 4), (block, 1)]),
            ],
        ));
        assert_eq!(
            Indexing::Coordinate(EXPERT).validate(&spec, 1, &[M]),
            Ok(())
        );
        assert_eq!(
            Indexing::Run(EXPERT).validate(&spec, 1, &[M]),
            Err(Decline::IndexOfAStatedLayout)
        );
    }
}
