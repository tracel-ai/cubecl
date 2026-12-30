//! A table the stored values index ([`Tile::lookup`](crate::Tile::lookup)), read back as
//! `table[index]` widened to `f32`.

use crate::tile::kind::memory::base::Guard;
use std::sync::Arc;

use cubecl::{ir::Scope, prelude::*};

use cubecl_std::tensor::layout::CoordsDyn;

use crate::stage::base::StageStorage;
use crate::tile::base::{Tile, TileExpand};

/// A table as the values read it.
trait CodebookRead {
    /// The table's entry at `index`, widened to `f32`.
    fn entry(&self, scope: &Scope, index: NativeExpand<u32>) -> NativeExpand<f32>;

    /// The table copied into shared memory, where every unit of the cube can read it.
    fn staged(&self, scope: &Scope) -> TileExpand;
}

impl CodebookRead for TileExpand {
    fn entry(&self, scope: &Scope, index: NativeExpand<u32>) -> NativeExpand<f32> {
        table_entry::expand(scope, self, index)
    }

    fn staged(&self, scope: &Scope) -> TileExpand {
        staged_table::expand(scope, self)
    }
}

/// `table` widened to `f32` in shared memory, filled by the cube, whose every unit waits for it.
#[cube]
fn staged_table(table: &Tile) -> Tile {
    let space = comptime!(table.placement().space.clone());
    let mut staged = Tile::shared::<f32>(space, comptime!(StageStorage::STRIDED));
    staged.copy_from(table);
    sync_cube();
    staged
}

/// `table[index]`, the table read as the one-dimension tile it is.
///
/// Read untested: an index is a field as wide as the one the table was bound for, and a table
/// holds an entry for every value such a field takes ([`TileTensorLaunch::codebook`] refuses a
/// shorter one), so no index reads past it.
#[cube]
fn table_entry(table: &Tile, index: u32) -> f32 {
    let define!(Served) = table.read_element();
    let entries = table.nd_packed::<Served, Const<1>>(comptime!(Guard::Proved));
    let mut at = CoordsDyn::new();
    at.push(index);
    f32::cast_from(entries.read(at).extract(0usize))
}

/// Each of `indices` replaced by its entry in `codebook`.
#[cube]
fn look_up<I: Numeric, T: Numeric, V: Size>(
    codebook: &Codebook,
    indices: Vector<I, V>,
) -> Vector<T, V> {
    let mut entries = Vector::<T, V>::empty();
    #[unroll]
    for j in 0..V::value() {
        let index = u32::cast_from(indices.extract(j));
        entries.insert(j, T::cast_from(codebook.entry(index)));
    }
    entries
}

/// The table these values index, if any. Empty is values that are numbers.
#[derive(Clone)]
pub struct Codebook;

#[derive(Clone, Default)]
pub struct CodebookExpand {
    table: Option<Arc<dyn CodebookRead>>,
}

#[cube]
impl Codebook {
    /// No table: what every operand carries until [`Tile::lookup`](crate::Tile::lookup).
    pub fn none() -> Codebook {
        intrinsic!(|_| CodebookExpand::default())
    }

    /// The entry the stored `index` names.
    pub fn entry(&self, index: u32) -> f32 {
        intrinsic!(|scope| self
            .table
            .as_ref()
            .expect("Codebook::entry: these values index no table")
            .entry(scope, index))
    }

    /// Every value of `indices` replaced by its entry; unchanged when there is no table.
    pub fn entries<T: Numeric, V: Size>(&self, indices: Vector<T, V>) -> Vector<T, V> {
        if comptime!(self.present()) {
            look_up::<T, T, V>(self, indices)
        } else {
            indices
        }
    }

    /// The entry each of `indices` names, in the table these values index.
    pub fn entries_of<V: Size>(&self, indices: Vector<u32, V>) -> Vector<f32, V> {
        look_up::<u32, f32, V>(self, indices)
    }

    /// This table in shared memory, filled by the cube, whose every unit waits for it.
    pub fn staged(&self) -> Codebook {
        intrinsic!(|scope| {
            let table = self
                .table
                .as_ref()
                .expect("Codebook::staged: these values should index a table");
            CodebookExpand::of(&table.staged(scope))
        })
    }

    /// Whether these values index a table at all.
    pub fn present(&self) -> comptime_type!(bool) {
        intrinsic!(|_| self.present())
    }
}

impl CodebookExpand {
    /// A codebook reading `table`.
    // Expand-time data, held by one thread: `Arc` as the erased tensors hold theirs.
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn of(table: &TileExpand) -> Self {
        CodebookExpand {
            table: Some(Arc::new(table.clone())),
        }
    }

    /// Whether these values index a table at all.
    pub fn present(&self) -> bool {
        self.table.is_some()
    }
}

impl CubeType for Codebook {
    type ExpandType = CodebookExpand;
}
impl IntoExpand for CodebookExpand {
    type Expand = Self;
    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}
impl ExpandTypeClone for CodebookExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}
impl PlaceExpand for CodebookExpand {
    fn create_mut_place(self, _: &Scope) -> Self {
        self
    }
    fn read_place(self, _: &Scope) -> Self {
        self
    }
}
impl CubeDebug for CodebookExpand {}
impl AsRefExpand for CodebookExpand {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}
impl AsMutExpand for CodebookExpand {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}
