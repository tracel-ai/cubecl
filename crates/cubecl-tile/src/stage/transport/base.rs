//! Choosing the transport that moves one memory tile's cells into another's, and the copy.
//! Cooperative fills assume every unit their destination's level names ([`Level::copied_by`])
//! runs them: the
//! cube's, or the plane's that owns the stage.

use crate::tile::kind::memory::base::Access;
use cubecl::prelude::*;

use super::straight::fill_extent;
use crate::layout::projection::axis_map::Composition;
use crate::layout::projection::buffer_layout::BufferLayout;
use crate::layout::row_arrangement::stage_order::StageOrder;
use crate::operand::copy_engine::{CopyEngine, Route};
use crate::operand::packing::Packing;
use crate::operand::storage::Write;
use crate::space::base::Space;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::window::{SourceWindow, Window};

/// The line of `d` the stage line `i` of `layout` lies at, written with `value`: the one write
/// every unit's fill makes of a stage line.
#[cube]
pub fn store_line<T: Numeric, W: Size>(
    d: &mut [Vector<T, W>],
    layout: &BufferLayout,
    i: usize,
    value: Vector<T, W>,
) {
    d[layout.line_offset(i)] = value;
}

/// One side of a fill, as far as choosing a transport goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StoreForm {
    /// How the values sit in the buffer.
    pub packing: Packing,
    /// The values one physical line holds.
    pub vector_size: usize,
    /// Whether the coordinates gather.
    pub gathered: bool,
    /// Whether the gather lands two cells on one, so a write through it aliases.
    pub overlaps: bool,
    /// Whether a read past the logical bound masks to zero.
    pub masks: bool,
    /// Whether the store has an address (a buffer, not an erased call).
    pub addressed: bool,
    /// Who moves the store's lines when it is the source of a fill ([`Access::delivery`]).
    pub delivery: CopyEngine,
    /// The order a stage lays its axes down in; the source's for every other store.
    pub order: StageOrder,
}

/// Which transport moves a memory tile's cells into another memory tile's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TransportKind {
    /// The packed words verbatim.
    Packed,
    /// Every line in the destination's physical order, or the source's where an engine moves them;
    /// only from an addressed source to a whole, unmasked, addressed destination that replaces.
    Straight,
    /// Blocks of source lines along the run of a destination laid along one
    /// ([`StageOrder::AlongRun`]), each transposed in registers and stored a line of the run a
    /// column; only for a whole, unmasked, addressed destination that replaces, one value a line,
    /// filled from a plain or unscaled non-index packed source that is direct and addressed.
    Transposed,
    /// Source and destination each read as a flat run of its own window.
    Scanned(Scan),
}

/// What a [`Scanned`](TransportKind::Scanned) transport reads out of the source per line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scan {
    /// The source's served element, line for line.
    Element,
    /// `u32` words, unpacked as they are read.
    Words,
}

impl TransportKind {
    /// The transport `src` reaches `dst` by; panics on a pairing with no transport, or an engine
    /// moving memory to memory on one that does not move each line whole
    /// ([`refusal_past_registers`](TransportKind::refusal_past_registers)).
    pub fn new(dst: StoreForm, src: StoreForm, access: &Access, space: &Space) -> Self {
        let kind = Self::choose(dst, src, access, space);
        if let Some(why) = kind.refusal_past_registers(dst, src) {
            panic!("TransportKind: {why}");
        }
        kind
    }
}

impl TransportKind {
    /// Why an engine moving memory to memory cannot move `src`'s lines into `dst` by this
    /// transport, `None` where it can or where no such engine moves them. Such an engine, as the
    /// copy engine, moves a source line's bytes to one destination line, by address, without a
    /// unit touching them: only a transport whose every line is such a move takes one. A scan may
    /// sum into or window its destination, and a padded stage assembles each line out of several
    /// source cells.
    fn refusal_past_registers(self, dst: StoreForm, src: StoreForm) -> Option<String> {
        if src.delivery.route() != Route::MemoryToMemory {
            return None;
        }
        match self {
            TransportKind::Transposed => Some(
                "a copy moved memory to memory moves whole source lines, and this stage lays each \
                 one's values apart along its run"
                    .to_string(),
            ),
            TransportKind::Scanned(_) => Some(
                "a copy moved memory to memory fills a whole, unmasked stage that replaces, and \
                 this destination is windowed, masked, summing or a sink"
                    .to_string(),
            ),
            TransportKind::Packed | TransportKind::Straight => line_move_refusal(dst, src),
        }
    }

    /// The transport the two forms and the destination's access leave, before any claim a
    /// delivery adds.
    fn choose(dst: StoreForm, src: StoreForm, access: &Access, space: &Space) -> Self {
        let kind = Self::claimed(dst, src, access, space);
        kind.assert_fills(dst, src, access);
        kind
    }

    /// The transport the two forms and the destination's access claim, before checking it can
    /// fill the destination ([`assert_fills`](TransportKind::assert_fills)).
    fn claimed(dst: StoreForm, src: StoreForm, access: &Access, space: &Space) -> Self {
        if !dst.packing.as_stored() {
            return TransportKind::Packed;
        }
        if dst.order != StageOrder::AsSource {
            return TransportKind::Transposed;
        }
        if access.whole
            && !access.overhang.masks()
            && src.packing.as_stored()
            && access.write == Write::Replace
            && dst.addressed
            && src.addressed
        {
            return TransportKind::Straight;
        }
        TransportKind::Scanned(Scan::new(dst, src, space))
    }

    /// Refuses a transport that cannot fill `dst` from `src` under `access`.
    fn assert_fills(self, dst: StoreForm, src: StoreForm, access: &Access) {
        match self {
            TransportKind::Packed => assert!(
                access.whole
                    && !access.overhang.masks()
                    && src.packing == dst.packing
                    && dst.vector_size == src.vector_size,
                "TransportKind: a packed stage is a fresh whole buffer filled from the window it \
                 was shaped over, at the same packing and width"
            ),
            TransportKind::Transposed => assert!(
                access.whole
                    && !access.overhang.masks()
                    && access.write == Write::Replace
                    && dst.packing == Packing::Plain
                    && !dst.gathered
                    && (src.packing == Packing::Plain || src.packing.is_transposable_packed())
                    && dst.vector_size == 1
                    && !src.gathered
                    && dst.addressed
                    && src.addressed,
                "TransportKind: a stage laid along a run is a plain, direct, whole buffer one \
                 value a line that replaces, filled from a plain or unscaled non-index packed \
                 source"
            ),
            // A padded stage assembles each destination line from scalar source cells.
            TransportKind::Straight => assert!(
                dst.vector_size == src.vector_size || src.vector_size == 1,
                "TransportKind: a padded stage is filled from a plain scalar operand, but its \
                 source serves {}-wide lines",
                src.vector_size
            ),
            TransportKind::Scanned(_) => {}
        }
    }
}

/// Why an engine moving memory to memory cannot move `src`'s whole lines into `dst` one for one,
/// `None` where it can.
fn line_move_refusal(dst: StoreForm, src: StoreForm) -> Option<String> {
    if dst.vector_size != src.vector_size {
        return Some(format!(
            "a copy moved memory to memory moves whole source lines, but this stage is served \
             in {}-wide lines out of {}-wide ones",
            dst.vector_size, src.vector_size
        ));
    }
    if !src.addressed {
        return Some(
            "a copy moved memory to memory reads its source by address, and this one is an \
             erased call"
                .to_string(),
        );
    }
    None
}

/// Cooperative cyclic copy of `src` into `dest`, whole lines at `dest`'s width.
/// The caller must `sync_cube`, or `sync_plane` for a stage a plane owns, between this fill and
/// its readers.
#[cube]
pub fn fill_from<T: Numeric>(dest: &mut Memory, src: &Memory, #[comptime] space: &Space) {
    let size!(W) = comptime!(dest.store().vector_size());
    // A gathered stage records where it read from: nothing in the staged window says which taps
    // took the boundary value.
    #[comptime]
    match dest.source_window_mut() {
        ComptimeOption::Some(source) => record_source_window(source, src.window()),
        ComptimeOption::None => {}
    }
    let addressed = dest.store().addressed();
    let src_addressed = src.store().addressed();
    let transport = comptime!(TransportKind::new(
        StoreForm {
            packing: dest.store().packing(),
            vector_size: dest.store().vector_size(),
            gathered: !dest.projection().is_direct(),
            overlaps: dest.projection().composition() != Composition::Disjoint,
            masks: dest.access().overhang.masks(),
            addressed,
            delivery: dest.access().delivery,
            order: dest.layout().order,
        },
        StoreForm {
            packing: src.store().packing(),
            vector_size: src.store().vector_size(),
            gathered: !src.projection().is_direct(),
            overlaps: src.projection().composition() != Composition::Disjoint,
            masks: src.access().overhang.masks(),
            addressed: src_addressed,
            delivery: src.access().delivery,
            order: src.layout().order,
        },
        &dest.access(),
        space
    ));
    match transport {
        TransportKind::Packed => fill_packed_words(dest, src, space),
        TransportKind::Straight => dest.fill_straight::<T, W>(src, space),
        TransportKind::Transposed => fill_transposed_at_source_width::<T>(dest, src, space),
        TransportKind::Scanned(scan) => dest.fill_scanned::<T, W>(src, comptime!(scan)),
    }
}

/// Record in a gathered stage's `source` where its fill read from: the source `window`'s origin
/// and bound.
#[cube]
fn record_source_window(source: &mut SourceWindow, window: &Window) {
    source.origin = window.origin.clone();
    source.bound = window.bound.clone();
}

/// [`fill_from`] of a packed stage: its words, straight, at their physical width.
#[cube]
fn fill_packed_words(dest: &mut Memory, src: &Memory, #[comptime] space: &Space) {
    let size!(WP) = comptime!(dest.store().packing().physical(dest.store().vector_size()));
    dest.fill_straight::<u32, WP>(src, space);
}

/// [`fill_from`] of a stage laid along a run: read at the source's width, transposed.
#[cube]
fn fill_transposed_at_source_width<T: Numeric>(
    dest: &mut Memory,
    src: &Memory,
    #[comptime] space: &Space,
) {
    let size!(SW) = comptime!(src.store().vector_size());
    dest.fill_transposed::<T, SW>(src, space);
}

impl Scan {
    /// What the scan reads per line, decided by the source's form.
    fn new(dst: StoreForm, src: StoreForm, space: &Space) -> Self {
        // The scan walks both windows cell by cell in their logical order and reaches each
        // buffer through its own map: a destination whose gather partitions its buffer takes
        // every cell once, and only one that lands two cells on one would alias a write.
        assert!(
            !src.gathered && !dst.overlaps,
            "TransportKind: a gathered tile fills only a whole, unmasked, unpacked \
             destination (a stage), and a scan writes no destination whose gather overlaps"
        );
        assert!(
            dst.vector_size == src.vector_size,
            "TransportKind: a plain source is scanned at the destination's width, so a padded \
             stage has to take the straight fill"
        );
        // `storage_extents` rounds the innermost extent up; the scan would miss an unfillable line.
        fill_extent(space, src.vector_size, dst.vector_size, src.masks);
        match src.packing {
            Packing::Plain | Packing::Words { .. } => Scan::Element,
            Packing::Packed { field: _ } => Scan::Words,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operand::packing::Field;
    use crate::operand::storage::Schedule;
    use crate::space::dimension::Dimension;
    use crate::space::partition::level::Level;
    use crate::tile::kind::memory::base::{Access, Overhang, WindowStorage};
    use cubecl::ir::types::Fp8Format;
    use cubecl::quant::scheme::QuantValue;

    const K: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);

    fn space() -> Space {
        Space::new(&[(K, 8), (N, 32)])
    }

    fn access() -> Access {
        Access {
            whole: true,
            overhang: Overhang::Never,
            write: Write::Replace,
            copy: Level::copied_by_cube(64),
            storage: WindowStorage::Contiguous,
            delivery: CopyEngine::Units,
        }
    }

    fn plain_at_width(vector_size: usize) -> StoreForm {
        StoreForm {
            packing: Packing::Plain,
            vector_size,
            gathered: false,
            overlaps: false,
            masks: false,
            addressed: true,
            delivery: CopyEngine::Units,
            order: StageOrder::AsSource,
        }
    }

    /// A plain destination laid along its run of `K`, one value a line.
    fn along_run() -> StoreForm {
        StoreForm {
            order: StageOrder::AlongRun {
                dimension: K,
                run: 8,
            },
            ..plain_at_width(1)
        }
    }

    fn asynchronous(form: StoreForm) -> StoreForm {
        StoreForm {
            delivery: CopyEngine::AsyncCopy,
            ..form
        }
    }

    fn words_at_width(vector_size: usize) -> StoreForm {
        StoreForm {
            packing: Packing::Packed {
                field: Field::Quant(QuantValue::Q4F),
            },
            ..plain_at_width(vector_size)
        }
    }

    fn kind(dst: StoreForm, src: StoreForm, access: &Access) -> TransportKind {
        TransportKind::new(dst, src, access, &space())
    }

    #[test]
    fn a_whole_plain_stage_is_filled_straight() {
        assert_eq!(
            kind(plain_at_width(4), plain_at_width(4), &access()),
            TransportKind::Straight
        );
    }

    #[test]
    fn a_padded_stage_is_still_straight() {
        assert_eq!(
            kind(plain_at_width(4), plain_at_width(1), &access()),
            TransportKind::Straight
        );
    }

    #[test]
    fn a_windowed_masked_or_summing_destination_scans() {
        let windowed = Access {
            whole: false,
            ..access()
        };
        let masked = Access {
            overhang: Overhang::Masked,
            ..access()
        };
        let summing = Access {
            write: Write::Accumulate,
            ..access()
        };
        let relayed = Access {
            write: Write::Exclusive(Schedule::Sequential),
            ..access()
        };
        for access in [windowed, masked, summing, relayed] {
            assert_eq!(
                kind(plain_at_width(4), plain_at_width(4), &access),
                TransportKind::Scanned(Scan::Element),
                "{access:?}"
            );
        }
    }

    #[test]
    fn a_whole_sink_scans() {
        let sink = StoreForm {
            addressed: false,
            ..plain_at_width(4)
        };
        assert_eq!(
            kind(sink, plain_at_width(4), &access()),
            TransportKind::Scanned(Scan::Element)
        );
    }

    #[test]
    fn a_packed_stage_moves_words_and_nothing_else() {
        assert_eq!(
            kind(words_at_width(8), words_at_width(8), &access()),
            TransportKind::Packed
        );
    }

    #[test]
    fn the_source_names_what_a_scan_reads() {
        let scanned = Access {
            whole: false,
            ..access()
        };
        for (src, scan) in [
            (plain_at_width(4), Scan::Element),
            (words_at_width(4), Scan::Words),
        ] {
            assert_eq!(
                kind(plain_at_width(4), src, &scanned),
                TransportKind::Scanned(scan),
                "{src:?}"
            );
        }
    }

    /// An async copy rides the transports whose every line is one source line moved whole: the
    /// straight and packed ones, never a scan.
    #[test]
    fn an_async_copy_rides_a_straight_or_packed_fill() {
        assert_eq!(
            kind(
                plain_at_width(4),
                asynchronous(plain_at_width(4)),
                &access()
            ),
            TransportKind::Straight
        );
        assert_eq!(
            kind(
                words_at_width(8),
                asynchronous(words_at_width(8)),
                &access()
            ),
            TransportKind::Packed
        );
    }

    #[test]
    #[should_panic(expected = "memory to memory fills a whole, unmasked stage")]
    fn an_async_copy_refuses_a_scan() {
        let masked = Access {
            overhang: Overhang::Masked,
            ..access()
        };
        kind(plain_at_width(4), asynchronous(plain_at_width(4)), &masked);
    }

    /// A stage laid along its run is filled by transposing its source's lines, whatever its
    /// width.
    #[test]
    fn a_stage_laid_along_a_run_is_filled_transposed() {
        assert_eq!(
            kind(along_run(), plain_at_width(8), &access()),
            TransportKind::Transposed
        );
    }

    /// A copy engine moves each source line whole, which lays no line's values apart.
    #[test]
    #[should_panic(expected = "lays each one's values apart")]
    fn an_async_copy_refuses_a_stage_laid_along_a_run() {
        kind(along_run(), asynchronous(plain_at_width(8)), &access());
    }

    /// A padded stage assembles each line out of scalar cells, which no single copy moves.
    #[test]
    #[should_panic(expected = "memory to memory moves whole source lines")]
    fn an_async_copy_refuses_a_padded_stage() {
        kind(
            plain_at_width(4),
            asynchronous(plain_at_width(1)),
            &access(),
        );
    }

    /// A destination whose gather partitions its buffer, as a block-split output's does, is
    /// scanned cell by cell through its map: every cell lands once.
    #[test]
    fn a_partitioning_destination_scans() {
        let windowed = Access {
            whole: false,
            ..access()
        };
        let partitioned = StoreForm {
            gathered: true,
            ..plain_at_width(4)
        };
        assert_eq!(
            kind(partitioned, plain_at_width(4), &windowed),
            TransportKind::Scanned(Scan::Element)
        );
    }

    /// A destination whose gather lands two cells on one would take a value twice.
    #[test]
    #[should_panic(expected = "no destination whose gather overlaps")]
    fn an_overlapping_destination_refuses_a_scan() {
        let windowed = Access {
            whole: false,
            ..access()
        };
        let overlapping = StoreForm {
            gathered: true,
            overlaps: true,
            ..plain_at_width(4)
        };
        kind(overlapping, plain_at_width(4), &windowed);
    }

    #[test]
    #[should_panic(expected = "a gathered tile fills only a whole")]
    fn a_gathered_source_refuses_a_scan() {
        let windowed = Access {
            whole: false,
            ..access()
        };
        let gathered = StoreForm {
            gathered: true,
            ..plain_at_width(4)
        };
        kind(plain_at_width(4), gathered, &windowed);
    }

    #[test]
    fn an_unscaled_packed_source_transposes_into_an_along_run_stage() {
        let src = StoreForm {
            packing: Packing::Packed {
                field: Field::Fp8(Fp8Format::E4M3),
            },
            ..plain_at_width(8)
        };
        assert_eq!(kind(along_run(), src, &access()), TransportKind::Transposed);
    }

    #[test]
    #[should_panic(expected = "filled from a plain or unscaled non-index packed source")]
    fn an_index_packed_source_refuses_an_along_run_stage() {
        let src = StoreForm {
            packing: Packing::Packed {
                field: Field::Index { bits: 4 },
            },
            ..plain_at_width(8)
        };
        kind(along_run(), src, &access());
    }

    #[test]
    #[should_panic(expected = "filled from a plain or unscaled non-index packed source")]
    fn a_words_packed_source_refuses_an_along_run_stage() {
        let src = StoreForm {
            packing: Packing::Words {
                field: Field::Fp8(Fp8Format::E4M3),
            },
            ..plain_at_width(8)
        };
        kind(along_run(), src, &access());
    }

    #[test]
    #[should_panic(expected = "plain, direct, whole buffer one value a line")]
    fn a_words_destination_refuses_an_along_run_stage() {
        let dst = StoreForm {
            packing: Packing::Words {
                field: Field::Fp8(Fp8Format::E4M3),
            },
            ..along_run()
        };
        kind(dst, plain_at_width(8), &access());
    }

    #[test]
    #[should_panic(expected = "plain, direct, whole buffer one value a line")]
    fn a_gathered_destination_refuses_an_along_run_stage() {
        let dst = StoreForm {
            gathered: true,
            ..along_run()
        };
        kind(dst, plain_at_width(8), &access());
    }
}
