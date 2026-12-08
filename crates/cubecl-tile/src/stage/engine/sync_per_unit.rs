//! [`CopyEngine::Units`]: every unit loads its own lines and stores them into the stage, so
//! they have landed when the fill returns, and a line can be decoded, padded, scanned or summed on
//! its way. The units walk the stage in its own order: their reads go through the cache, which
//! gathers a warp's lines from several rows back into whole transactions, and their writes stay
//! free of bank conflicts.

use cubecl::prelude::*;

use cubecl_std::tensor::layout::CoordsDyn;

use crate::stage::transport::base::store_line;
use crate::stage::transport::padded::read_stage_line;
use crate::*;

/// Every route the units' own loads and stores serve: out of global or shared memory into a stage,
/// a unit's lines or a fragment.
const UNIT_ROUTES: [(MemoryKind, MemoryKind); 8] = [
    (MemoryKind::Global, MemoryKind::Shared),
    (MemoryKind::Global, MemoryKind::Registers),
    (MemoryKind::Global, MemoryKind::OperandFragment),
    (MemoryKind::Global, MemoryKind::AccumulatorFragment),
    (MemoryKind::Shared, MemoryKind::Shared),
    (MemoryKind::Shared, MemoryKind::Registers),
    (MemoryKind::Shared, MemoryKind::OperandFragment),
    (MemoryKind::Shared, MemoryKind::AccumulatorFragment),
];

/// What the units' own loads and stores state.
pub const SYNC_PER_UNIT: Engine = Engine {
    routes: &UNIT_ROUTES,
    issuer: Issuer::Unit,
    route: Route::Registers,
    present: |_| true,
    moves_element: |_, _| true,
    line_bytes: None,
    reads_in_order: false,
    keeps_line_width: false,
    reads_tensor_map: false,
    box_edge: None,
    stage_alignment: 0,
};

/// Write the stage's `total` lines into `d`, dealt to the units `fill` names ([`Walk::copy`]):
/// each the source's line at the coordinates the stage holds it at, assembled out of narrower
/// cells where the stage is padded ([`Padding`]).
#[cube]
pub fn sync_lines<I2: Numeric, WP2: Size, SW: Size>(
    d: &mut [Vector<I2, WP2>],
    s: &Masked<'_, Vector<I2, SW>, CoordsDyn>,
    layout: &BufferLayout,
    total: usize,
    #[comptime] fill: Level,
    #[comptime] padding: Option<Padding>,
) {
    for line in Walk::copy(&fill, total) {
        let i = line.copied_line();
        let value = read_stage_line::<I2, WP2, SW>(s, &layout.line_coords(i), comptime!(padding));
        store_line::<I2, WP2>(d, layout, i, value);
    }
}
