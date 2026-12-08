//! The straight transport: the destination filled whole lines at a time, in its own physical order,
//! or in the source's where an engine moves them.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::memory::base::Guard;
use crate::tile::kind::memory::stage::stage_compaction;
use cubecl::prelude::*;
use cubecl_std::tensor::layout::CoordsDyn;

use super::padded::widened_shape;
use crate::layout::compaction::base::Compaction;
use crate::layout::compaction::step::CompactionStep;
use crate::layout::projection::axis_map::Composition;
use crate::layout::projection::base::Projection;
use crate::layout::projection::buffer_layout::BufferLayout;
use crate::layout::projection::runtime_map::RuntimeMap;
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::extent::Extent;
use crate::space::partition::level::Level;
use crate::stage::engine::base::move_lines;
use crate::stage::engine::sync_per_unit::sync_lines;
use crate::stage::transport::padded::Padding;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::view::masked::Masked;

#[cube]
pub fn fill_straight<I2: Numeric, WP2: Size>(
    this: &mut Memory,
    src: &Memory,
    #[comptime] space: &Space,
) {
    carry_source_map(this, src);
    let check = comptime!(src.access().overhang.masks());
    let sw = comptime!(src.store().vector_size());
    let w = comptime!(this.store().vector_size());
    // A direct stage with no source window holds its logical box, whatever the source gathers.
    let dense = comptime!(this.projection().is_direct() && this.source_window().is_none());
    let compaction = comptime!(compaction_unless_dense(
        dense,
        &src.projection(),
        &this.projection(),
        w,
        space
    ));
    comptime!(assert!(
        !dense
            || src.projection().is_direct()
            || src.projection().composition() == Composition::Disjoint
            || (sw == w && !src.projection().is_rational()),
        "Memory::fill_straight: a dense stage reads its gathered source through the source's \
         map, which a padded or rational fill does not"
    ));
    // Empty when the window has no holes to skip.
    let steps = comptime!(
        compaction
            .as_ref()
            .filter(|c| !c.is_dense())
            .map(|c| c.steps().to_vec())
            .unwrap_or_default()
    );
    let shape = this.layout().physical_shape.clone();
    let plen = shape.len().comptime();
    let total = this.stage_lines();
    let layout = this.layout().clone();
    let extent = comptime!(fill_extent(space, sw, w, check));
    let src_rank = comptime!(src.projection().physical_rank());
    let padding = comptime!(padding_where_narrower(sw, w, extent, src_rank, plen));
    let fill = comptime!(this.access().copy.clone());
    let total_c = total.constant();
    // A gathered destination's line count must equal the compacted window's.
    let cells = comptime!(compaction.as_ref().map(|c| c.cells_in_lines_of(w)));
    comptime!(assert!(
        cells.is_none_or(|n| total_c.is_some_and(|t| t as usize == n)),
        "Memory::fill_straight: a gathered source fills a destination of {total_c:?} lines, \
         but its compacted window is {cells:?}"
    ));
    // A partition no compaction stands in for, several of whose dimensions share one of its
    // physical axes, is a source of fewer physical axes than the stage's logical ones:
    // the stage's coordinates name its dimensions, not the source's physical ones.
    let through_projection = comptime!(
        compaction.is_none()
            && !src.projection().is_direct()
            && !src.projection().is_rational()
            && (src_rank != plen || src.projection().composition() != Composition::Disjoint)
    );
    let d = this.lines_storage_mut::<I2, WP2>();
    match padding {
        None => fill_whole_lines::<I2, WP2>(
            d,
            src,
            space,
            &shape,
            &layout,
            total,
            steps,
            through_projection,
            check,
            fill,
        ),
        Some(_) => fill_padded_lines::<I2, WP2>(
            d, src, &shape, &layout, total, steps, plen, w, check, fill, padding,
        ),
    }
}

/// The compacted window a stage filled from `src` holds, none where the stage is `dense`.
fn compaction_unless_dense(
    dense: bool,
    src: &Projection,
    dst: &Projection,
    w: usize,
    space: &Space,
) -> Option<Compaction> {
    if dense {
        None
    } else {
        stage_compaction(src, dst, w, space)
    }
}

/// How a stage of `w`-wide lines widens a source of `sw`-wide ones, none where they match.
fn padding_where_narrower(
    sw: usize,
    w: usize,
    extent: Option<usize>,
    src_rank: usize,
    plen: usize,
) -> Option<Padding> {
    if sw == w {
        None
    } else {
        Some(padding(w, extent, src_rank, plen))
    }
}

/// The padding of a stage of `w`-wide lines over a rank-`plen` box, filled from a
/// rank-`src_rank` source.
fn padding(w: usize, extent: Option<usize>, src_rank: usize, plen: usize) -> Padding {
    // `source_component` only addresses the source when both boxes share a rank.
    assert!(
        src_rank == plen,
        "Memory::fill_straight: a padded stage is a rank-{plen} box filled from a \
         rank-{src_rank} source, so a destination coordinate does not address it"
    );
    Padding {
        width: w,
        extent,
        rank: src_rank,
    }
}

/// A gathered stage carries the source window's map in its own registers.
#[cube]
fn carry_source_map(this: &mut Memory, src: &Memory) {
    if comptime!(this.projection().is_rational() || this.projection().has_dynamic_scales()) {
        store_map_from(this.map_mut(), src.map());
    }
}

/// [`fill_straight`](Memory::fill_straight) where the stage's lines are as wide as the source's.
#[cube]
fn fill_whole_lines<I2: Numeric, WP2: Size>(
    d: &mut [Vector<I2, WP2>],
    src: &Memory,
    #[comptime] space: &Space,
    shape: &Coords<u32>,
    layout: &BufferLayout,
    total: usize,
    #[comptime] steps: Vec<usize>,
    #[comptime] through_projection: bool,
    #[comptime] check: bool,
    #[comptime] fill: Level,
) {
    let s = whole_line_source::<I2, WP2>(src, space, shape, steps, through_projection, check);
    // Only an equal-width fill moves each line whole, which is what an engine moving memory
    // to memory does ([`TransportKind::new`] refuses it any other).
    move_lines::<I2, WP2>(d, &s, layout, total, comptime!(src.access().delivery), fill);
}

/// [`fill_straight`](Memory::fill_straight) where each stage line is wider than the source's.
#[cube]
fn fill_padded_lines<I2: Numeric, WP2: Size>(
    d: &mut [Vector<I2, WP2>],
    src: &Memory,
    shape: &Coords<u32>,
    layout: &BufferLayout,
    total: usize,
    #[comptime] steps: Vec<usize>,
    #[comptime] plen: usize,
    #[comptime] w: usize,
    #[comptime] check: bool,
    #[comptime] fill: Level,
    #[comptime] padding: Option<Padding>,
) {
    let s = padded_source::<I2>(src, shape, plen, w, steps, check);
    // A padded stage assembles each line out of narrower ones, through the registers.
    sync_lines::<I2, WP2, Const<1>>(d, &s, layout, total, fill, padding);
}

/// The source of a fill moving whole lines: read at the stage's logical coordinates through the
/// source's own projection where `through_projection`, else at its physical ones, compacted by
/// `steps`.
#[cube]
fn whole_line_source<'a, I2: Numeric, WP2: Size>(
    src: &'a Memory,
    #[comptime] space: &Space,
    shape: &Coords<u32>,
    #[comptime] steps: Vec<usize>,
    #[comptime] through_projection: bool,
    #[comptime] check: bool,
) -> Masked<'a, Vector<I2, WP2>, CoordsDyn> {
    if through_projection {
        src.edged(
            src.window_view_storage::<I2, WP2>(comptime!(Guard::Checked))
                .view(src.dimension_projection(space)),
            check,
        )
    } else {
        compacted_source::<I2, WP2>(src, shape, steps, check)
    }
}

/// The source at its physical coordinates, its window compacted by `steps` where they skip
/// holes.
#[cube]
fn compacted_source<'a, I2: Numeric, W: Size>(
    src: &'a Memory,
    shape: &Coords<u32>,
    #[comptime] steps: Vec<usize>,
    #[comptime] check: bool,
) -> Masked<'a, Vector<I2, W>, CoordsDyn> {
    if steps.is_empty() {
        plain_source::<I2, W>(src, check)
    } else {
        src.edged(
            src.window_view_storage::<I2, W>(comptime!(Guard::Checked))
                .view(CompactionStep::new(shape.clone(), comptime!(steps))),
            check,
        )
    }
}

/// The scalar source of a padded fill, its window compacted by `steps` where they skip holes,
/// the stage's `plen`-rank shape widened `w` times along its innermost axis.
#[cube]
fn padded_source<'a, I2: Numeric>(
    src: &'a Memory,
    shape: &Coords<u32>,
    #[comptime] plen: usize,
    #[comptime] w: usize,
    #[comptime] steps: Vec<usize>,
    #[comptime] check: bool,
) -> Masked<'a, Vector<I2, Const<1>>, CoordsDyn> {
    if steps.is_empty() {
        plain_source::<I2, Const<1>>(src, check)
    } else {
        src.edged(
            src.window_view_storage::<I2, Const<1>>(comptime!(Guard::Checked))
                .view(CompactionStep::new(
                    widened_shape(shape, comptime!(plen), comptime!(w)),
                    comptime!(steps),
                )),
            check,
        )
    }
}

/// The source's window at its physical coordinates, as it lies.
#[cube]
fn plain_source<'a, I2: Numeric, W: Size>(
    src: &'a Memory,
    #[comptime] check: bool,
) -> Masked<'a, Vector<I2, W>, CoordsDyn> {
    src.edged(
        src.window_view_storage::<I2, W>(comptime!(Guard::Checked)),
        check,
    )
}

/// The innermost extent of `space` in cells, checked against both widths; `None` when `Dynamic`.
/// The extent must be a whole number of `sw`-wide source lines.
pub fn fill_extent(space: &Space, sw: usize, w: usize, check: bool) -> Option<usize> {
    match space
        .shape()
        .extent_raw(space.dimension_at(space.rank() - 1))
    {
        Extent::Static(e) => static_fill_extent(e, sw),
        Extent::Dynamic => dynamic_fill_extent(sw, w, check),
    }
}

/// [`fill_extent`] of a static innermost extent `e`.
fn static_fill_extent(e: usize, sw: usize) -> Option<usize> {
    assert!(
        e.is_multiple_of(sw),
        "Memory: the innermost extent {e} is not a whole number of the source's \
         {sw}-wide lines, so the stage holds cells the source cannot hand it"
    );
    Some(e)
}

/// [`fill_extent`] of a dynamic innermost extent.
fn dynamic_fill_extent(sw: usize, w: usize, check: bool) -> Option<usize> {
    assert!(
        sw == w || check,
        "Memory: a padded stage over a Dynamic innermost extent cannot know at comptime \
         which units are padding, so its source must be bounds-checked for them to read \
         as zero"
    );
    None
}

/// Stores a source window's complete runtime addressing state in `slot`.
#[cube]
fn store_map_from(slot: &mut RuntimeMap, src: &RuntimeMap) {
    slot.coefficients.store_from(&src.coefficients);
    slot.residues.store_from(&src.residues);
    slot.digit_starts.store_from(&src.digit_starts);
    slot.digit_radices.store_from(&src.digit_radices);
}
