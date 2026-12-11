//! The smallest physical box a gathered operand's sub-tile can be staged in, and its mapping.

use crate::space::base::MAX_RANK;
use cubecl::zspace::SmallVec;

use crate::algebra::gcd;
use crate::layout::projection::axis_map::{DimensionTerm, Divisor, Offset, PhysicalAxisMap, Scale};
use crate::{Dimension, Projection};

/// The compacted stage of a [`Projection`]: per physical axis, its cell count and source step,
/// plus the projection addressing it.
///
/// # Assumptions
///
/// The projection it compacts reads forward along every axis, is not flattened, and is valid at
/// the width it is compacted for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Compaction {
    axes: StageAxes,
    projection: Projection,
}

/// The physical axes of a compacted stage: each one's cell count and source step.
#[derive(Clone, PartialEq, Eq, Debug)]
struct StageAxes {
    /// The step per physical axis: a Position Usage by axis.
    pub steps: SmallVec<[usize; MAX_RANK]>,
    /// The cell count per physical axis, in elements: a Position Usage by axis.
    pub extents: SmallVec<[usize; MAX_RANK]>,
}

impl Compaction {
    /// Compact `projection`'s window over the sub-tile whose extents `extent_of` gives.
    ///
    /// # Panics
    ///
    /// Where `projection` breaks the type's Assumption.
    pub fn new(
        projection: &Projection,
        vector_size: usize,
        extent_of: impl Fn(Dimension) -> usize,
    ) -> Compaction {
        projection.refuse_backward("Compaction");
        assert!(
            projection.digit_dimensions().is_empty(),
            "Compaction: a flattened operand's window covers every value of each digit, not the cells a tile \
             reads, so it is staged dense (`StageStorage::Tiled`)"
        );
        let rank = projection.physical_rank();
        let mut steps = SmallVec::new();
        let mut extents = SmallVec::new();
        let mut physical = Vec::with_capacity(rank);

        for pa in 0..rank {
            let axis_map = projection.physical_axis(pa);
            // At offset 0 on the stage, a static divisor may reduce even under a Dynamic offset.
            let scaled: Vec<(Dimension, Scale)> = axis_map
                .as_stated()
                .terms
                .iter()
                .map(|t| (t.dimension, t.scale))
                .collect();
            let stage_map = PhysicalAxisMap::scaled(&scaled).over(axis_map.as_stated().divisor);
            let (extent, step, map) = if stage_map.as_stated().is_rational() {
                rational_axis(axis_map, stage_map, &extent_of)
            } else {
                integral_axis(&stage_map, &extent_of)
            };
            extents.push(extent);
            steps.push(step);
            physical.push(map);
        }

        let projection = Projection::new(projection.dimensions(), &physical);
        // Compacted at expansion as well as on the host, where no caller takes a decline.
        if let Err(decline) = projection.validate(vector_size) {
            panic!("{decline}");
        }

        Compaction {
            axes: StageAxes { steps, extents },
            projection,
        }
    }

    /// How the stage's own dimensions address its cells.
    pub fn projection(&self) -> &Projection {
        &self.projection
    }

    /// The step per physical axis: stage coordinate times step is the source coordinate.
    pub fn steps(&self) -> &[usize] {
        &self.axes.steps
    }

    /// The cell count per physical axis, in elements.
    pub fn extents(&self) -> &[usize] {
        &self.axes.extents
    }

    /// How many cells the stage allocates, in lines of `vector_size` values.
    ///
    /// # Assumptions
    ///
    /// The window has at least one physical axis, and its innermost is ungathered, stepping by
    /// one: it is read in lines.
    ///
    /// # Panics
    ///
    /// Where the window has no physical axis, or its innermost axis is gathered, breaking that
    /// Assumption.
    pub fn cells_in_lines_of(&self, vector_size: usize) -> usize {
        self.axes.cells_in_lines_of(vector_size)
    }
}

impl Compaction {
    /// Whether the window has no holes, so a fill reads the source box straight through.
    pub(crate) fn is_dense(&self) -> bool {
        self.axes.is_dense()
    }

    /// [`extents`](Compaction::extents) with the innermost in `vector_size`-wide lines.
    pub(crate) fn line_extents(&self, vector_size: usize) -> Vec<usize> {
        self.axes.line_extents(vector_size)
    }
}

impl StageAxes {
    fn cells_in_lines_of(&self, vector_size: usize) -> usize {
        self.line_extents(vector_size).iter().product()
    }

    fn is_dense(&self) -> bool {
        self.steps.iter().all(|&g| g == 1)
    }

    fn line_extents(&self, vector_size: usize) -> Vec<usize> {
        let last = self.extents.len() - 1;
        assert!(
            self.steps[last] == 1,
            "Compaction: the innermost physical axis is addressed in {vector_size}-wide lines, so \
             it must be an ungathered dimension (extent {}, step {})",
            self.extents[last],
            self.steps[last]
        );
        let mut lines: Vec<usize> = self.extents.to_vec();
        lines[last] = lines[last].div_ceil(vector_size);
        lines
    }
}

/// A rational axis of the stage: dense, one cell step, sized at its widest bounds; its cell count,
/// step and map.
fn rational_axis(
    axis_map: &PhysicalAxisMap,
    stage_map: PhysicalAxisMap,
    extent_of: &impl Fn(Dimension) -> usize,
) -> (usize, usize, PhysicalAxisMap) {
    let terms = stage_map.as_stated().terms;
    let d = stage_map.as_stated().divisor.bound();
    let moving: Vec<_> = terms
        .iter()
        .filter(|t| extent_of(t.dimension) > 1)
        .collect();
    let field: usize = moving
        .iter()
        .map(|t| (extent_of(t.dimension) - 1) * t.scale.bound())
        .sum();
    // A window that starts on a cell reads its extent's cells. Otherwise it may start partway
    // into one and straddle one more.
    let extent = if starts_on_cells(axis_map, &stage_map, &moving, extent_of) {
        field.div_ceil(d).max(1)
    } else {
        1 + field.div_ceil(d)
    };
    (extent, 1, stage_map)
}

/// Whether every window of a rational axis mapped by `stage_map`, `moving` its terms along
/// dimensions of more than one value, starts on a cell. A window starts on a multiple of its own
/// extent, the windows tiling the dimension: one dimension at coefficient one, whole cells of a
/// static divisor wide and shifted by whole cells alone, starts on a cell; a dynamic divisor's
/// cells are wider than its bound, so its windows may not.
fn starts_on_cells(
    axis_map: &PhysicalAxisMap,
    stage_map: &PhysicalAxisMap,
    moving: &[&DimensionTerm],
    extent_of: &impl Fn(Dimension) -> usize,
) -> bool {
    let d = stage_map.as_stated().divisor.bound();
    match moving {
        [term] => {
            term.scale.bound() == 1
                && shifted_by_cells(stage_map, extent_of)
                && matches!(stage_map.as_stated().divisor, Divisor::Static(_))
                && extent_of(term.dimension).is_multiple_of(d)
                && axis_map.offset() == Offset::Static(0)
        }
        _ => false,
    }
}

/// Whether `stage_map` shifts by whole cells alone: every term along a dimension of one value has
/// a static coefficient its divisor's bound divides.
fn shifted_by_cells(stage_map: &PhysicalAxisMap, extent_of: &impl Fn(Dimension) -> usize) -> bool {
    let d = stage_map.as_stated().divisor.bound();
    stage_map
        .as_stated()
        .terms
        .iter()
        .filter(|t| extent_of(t.dimension) == 1)
        .all(|t| match t.scale {
            Scale::Static(s) => s.unsigned_abs().is_multiple_of(d),
            Scale::Dynamic { .. } => false,
        })
}

/// An integral axis of the stage: its cell count, its step, the gcd of its moving static
/// coefficients, and its map.
fn integral_axis(
    stage_map: &PhysicalAxisMap,
    extent_of: &impl Fn(Dimension) -> usize,
) -> (usize, usize, PhysicalAxisMap) {
    let terms = stage_map.as_stated().terms;
    // Only moving terms constrain the step; a moving Dynamic coefficient forces step 1.
    let step = terms
        .iter()
        .filter(|t| extent_of(t.dimension) > 1)
        .try_fold(0, |g, t| match t.scale {
            Scale::Static(s) => Some(gcd(g, s.unsigned_abs())),
            Scale::Dynamic { .. } => None,
        })
        .unwrap_or(1);
    let step = step.max(1);
    // Non-moving static terms pin to 1; Dynamic ones keep their coefficient-array slot.
    let scaled: Vec<(Dimension, Scale)> = terms
        .iter()
        .map(|t| {
            let scale = match t.scale {
                Scale::Static(s) if extent_of(t.dimension) > 1 => Scale::Static(s / step as isize),
                Scale::Static(_) => Scale::Static(1),
                dynamic => dynamic,
            };
            (t.dimension, scale)
        })
        .collect();
    let extent = 1 + scaled
        .iter()
        .map(|&(dimension, scale)| (extent_of(dimension) - 1) * scale.bound())
        .sum::<usize>();
    (extent, step, PhysicalAxisMap::scaled(&scaled))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::projection::axis_map::{Divisor, Offset};

    const OH: Dimension = Dimension(0);
    const RH: Dimension = Dimension(1);
    const CI: Dimension = Dimension(2);

    /// `Ih <- Oh*stride + Rh*dilation`, `Ci` passed through.
    fn conv(stride: usize, dilation: usize) -> Projection {
        Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::affine(&[(OH, stride), (RH, dilation)]),
                PhysicalAxisMap::of(CI),
            ],
        )
    }

    fn extents(oh: usize, rh: usize, ci: usize) -> impl Fn(Dimension) -> usize {
        move |a| match a {
            OH => oh,
            RH => rh,
            _ => ci,
        }
    }

    fn extents2(oh: usize, rh: usize) -> impl Fn(Dimension) -> usize {
        move |a| match a {
            OH => oh,
            RH => rh,
            _ => unreachable!("dimension not spanned by this projection"),
        }
    }

    #[test]
    fn direct_compacts_to_itself() {
        let p = Projection::direct(&[OH, CI]);
        let c = Compaction::new(&p, 4, extents(8, 1, 16));
        assert!(c.is_dense());
        assert_eq!(c.steps(), &[1, 1]);
        assert_eq!(c.extents(), &[8, 16]);
        assert_eq!(c.projection(), &p);
    }

    #[test]
    fn a_unit_stride_window_is_the_receptive_field() {
        let c = Compaction::new(&conv(1, 1), 4, extents(8, 3, 16));
        assert!(c.is_dense());
        assert_eq!(c.extents(), &[10, 16]);
        assert_eq!(c.cells_in_lines_of(4), 10 * 4);
    }

    #[test]
    fn a_strided_window_with_adjacent_taps_stays_dense() {
        let c = Compaction::new(&conv(2, 1), 4, extents(8, 3, 16));
        assert!(c.is_dense());
        // 1 + 7*2 + 2*1
        assert_eq!(c.extents(), &[17, 16]);
    }

    #[test]
    fn a_single_tap_at_stride_two_halves_the_stage() {
        for dilation in [1, 3] {
            let c = Compaction::new(&conv(2, dilation), 4, extents(8, 1, 16));
            assert!(!c.is_dense());
            assert_eq!(c.steps(), &[2, 1]);
            assert_eq!(c.extents(), &[8, 16]);
            assert_eq!(c.projection().scale(0, OH), 1);
            assert_eq!(c.projection().scale(0, RH), 1);
        }
    }

    #[test]
    fn a_shared_factor_quotients_the_window() {
        let c = Compaction::new(&conv(2, 2), 4, extents(8, 3, 16));
        assert_eq!(c.steps(), &[2, 1]);
        // Bounding box 1 + 7*2 + 2*2 = 19, on the even lattice: 1 + 7 + 2 = 10.
        assert_eq!(c.extents(), &[10, 16]);
        assert_eq!(c.projection().scale(0, OH), 1);
        assert_eq!(c.projection().scale(0, RH), 1);
    }

    /// A window shifted partway into a divided cell by a dimension it holds one of straddles one more.
    #[test]
    fn a_window_shifted_into_a_cell_straddles_one_more() {
        const CELL: usize = 4;
        let shifted = Projection::new(
            &[OH, RH],
            &[PhysicalAxisMap::affine(&[(OH, 1), (RH, 1)]).over(CELL)],
        );
        let c = Compaction::new(&shifted, 1, extents(2 * CELL, 1, 16));
        assert_eq!(c.extents(), &[3]);
    }

    /// `{0, 1}` at stride 3 reaches `{0, 1, 3, 4, 6, 7}`: gcd 1, holes kept as padding.
    #[test]
    fn unreachable_offsets_inside_the_box_stay_as_padding() {
        let c = Compaction::new(&conv(3, 1), 4, extents(3, 2, 16));
        assert!(c.is_dense());
        assert_eq!(c.extents(), &[8, 16]);
    }

    #[test]
    fn a_ragged_innermost_extent_is_padded() {
        let lines = Compaction::new(&conv(1, 1), 4, extents(8, 3, 6)).line_extents(4);
        assert_eq!(lines, &[10, 2]);
    }

    #[test]
    fn a_scalar_gather_may_compact_its_only_dimension() {
        let p = Projection::new(&[OH, RH], &[PhysicalAxisMap::affine(&[(OH, 2), (RH, 1)])]);
        let c = Compaction::new(&p, 1, extents2(8, 3));
        assert!(c.is_dense());
        assert_eq!(c.extents(), &[17]);
    }

    #[test]
    fn padded_projection_compacts_identically() {
        let p = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::affine(&[(OH, 2), (RH, 1)]).shifted(-2),
                PhysicalAxisMap::of(CI),
            ],
        );
        let c = Compaction::new(&p, 4, extents(8, 3, 16));
        assert!(c.is_dense());
        assert_eq!(c.steps(), &[1, 1]);
        assert_eq!(c.extents(), &[17, 16]);
        assert_eq!(c.projection().offset(0), Offset::Static(0));
    }

    #[test]
    fn dynamic_offset_projection_compacts_identically() {
        let p = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::affine(&[(OH, 2), (RH, 1)]).shifted(Offset::Dynamic),
                PhysicalAxisMap::of(CI),
            ],
        );
        let c = Compaction::new(&p, 4, extents(8, 3, 16));
        assert!(c.is_dense());
        assert_eq!(c.steps(), &[1, 1]);
        assert_eq!(c.extents(), &[17, 16]);
        assert_eq!(c.projection().offset(0), Offset::Static(0));
    }

    #[test]
    #[should_panic(expected = "backward coefficient")]
    fn a_backward_coefficient_has_no_compaction() {
        let p = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::scaled(&[(OH, Scale::Static(1)), (RH, Scale::Static(-1))]),
                PhysicalAxisMap::of(CI),
            ],
        );
        Compaction::new(&p, 4, extents(8, 3, 16));
    }

    #[test]
    fn a_dynamic_coefficient_compacts_dense_against_its_max() {
        let p = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::scaled(&[(OH, Scale::Dynamic { max: 2 }), (RH, Scale::Static(1))]),
                PhysicalAxisMap::of(CI),
            ],
        );
        let c = Compaction::new(&p, 4, extents(8, 3, 16));
        assert!(c.is_dense());
        // 1 + 7*2 + 2*1, the box `conv(2, 1)` fills.
        assert_eq!(c.extents(), &[17, 16]);
        assert_eq!(
            Compaction::new(&conv(2, 1), 4, extents(8, 3, 16)).extents(),
            c.extents()
        );
        assert!(
            c.projection()
                .physical_axis(0)
                .as_stated()
                .has_dynamic_scale()
        );
        assert_eq!(c.projection().dynamic_scale_index(0, 0), Some(0));
    }

    #[test]
    fn a_moving_dynamic_coefficient_gives_up_the_lattice() {
        let p = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::scaled(&[(OH, Scale::Static(2)), (RH, Scale::Dynamic { max: 2 })]),
                PhysicalAxisMap::of(CI),
            ],
        );
        let c = Compaction::new(&p, 4, extents(8, 3, 16));
        assert!(c.is_dense());
        assert_eq!(c.steps(), &[1, 1]);
        // 1 + 7*2 + 2*2, the bounding box `conv(2, 2)` quotients but this one cannot.
        assert_eq!(c.extents(), &[19, 16]);
    }

    #[test]
    fn a_non_moving_dynamic_coefficient_keeps_its_array_slot() {
        let p = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::scaled(&[(OH, Scale::Static(2)), (RH, Scale::Dynamic { max: 4 })]),
                PhysicalAxisMap::of(CI),
            ],
        );
        let c = Compaction::new(&p, 4, extents(8, 1, 16));
        assert_eq!(c.steps(), &[2, 1]);
        assert_eq!(c.extents(), &[8, 16]);
        assert_eq!(p.dynamic_scale_index(0, 1), Some(0));
        assert_eq!(c.projection().dynamic_scale_index(0, 1), Some(0));
    }

    #[test]
    fn rational_dimension_compacts_dense_with_conservative_extent() {
        let p = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::affine(&[(OH, 2), (RH, 3)]).over(3),
                PhysicalAxisMap::of(CI),
            ],
        );
        // field = 7*2 + 2*3 = 20, extent = 1 + ⌈20 / 3⌉ = 8
        let c = Compaction::new(&p, 4, extents(8, 3, 16));
        assert!(c.is_dense());
        assert_eq!(c.steps(), &[1, 1]);
        assert_eq!(c.extents(), &[8, 16]);
        assert!(c.projection().physical_axis(0).as_stated().is_rational());
        assert_eq!(c.projection().divisor(0), Divisor::Static(3));
    }

    /// Words of block scales read a word every four blocks: a window of whole words starts on a
    /// word, the windows tiling the dimension, and holds exactly its words, which is what a box of
    /// them lands. A window of part of a word may start partway into one and keeps the margin, as
    /// does one under a dynamic divisor or an offset.
    #[test]
    fn a_window_of_whole_cells_holds_exactly_its_cells() {
        let words =
            |map: PhysicalAxisMap| Projection::new(&[OH, CI], &[PhysicalAxisMap::of(OH), map]);
        let whole = Compaction::new(
            &words(PhysicalAxisMap::of(CI).over(4)),
            1,
            extents(128, 1, 8),
        );
        assert_eq!(whole.extents(), &[128, 2]);
        let part = Compaction::new(
            &words(PhysicalAxisMap::of(CI).over(4)),
            1,
            extents(128, 1, 6),
        );
        assert_eq!(part.extents(), &[128, 3]);
        let dynamic = Compaction::new(
            &words(PhysicalAxisMap::of(CI).over(Divisor::Dynamic { min: 4 })),
            1,
            extents(128, 1, 8),
        );
        assert_eq!(dynamic.extents(), &[128, 3]);
        let offset = Compaction::new(
            &words(PhysicalAxisMap::of(CI).shifted(Offset::Dynamic).over(4)),
            1,
            extents(128, 1, 8),
        );
        assert_eq!(offset.extents(), &[128, 3]);
    }

    #[test]
    fn a_dynamic_divisor_compacts_against_its_min() {
        let p = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::affine(&[(OH, 2), (RH, 3)]).over(Divisor::Dynamic { min: 3 }),
                PhysicalAxisMap::of(CI),
            ],
        );
        let c = Compaction::new(&p, 4, extents(8, 3, 16));
        assert!(c.is_dense());
        assert_eq!(c.extents(), &[8, 16]);
        assert_eq!(c.projection().divisor(0), Divisor::Dynamic { min: 3 });
        assert_eq!(c.projection().dynamic_divisor_index(0), Some(0));
    }

    #[test]
    fn a_dynamic_divisor_box_holds_every_divisor_above_its_min() {
        let bounded = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::affine(&[(OH, 2), (RH, 3)]).over(Divisor::Dynamic { min: 2 }),
                PhysicalAxisMap::of(CI),
            ],
        );
        let box_extent = Compaction::new(&bounded, 4, extents(8, 3, 16)).extents()[0];
        for d in 2..24 {
            let exact = Projection::new(
                &[OH, RH, CI],
                &[
                    PhysicalAxisMap::affine(&[(OH, 2), (RH, 3)]).over(d),
                    PhysicalAxisMap::of(CI),
                ],
            );
            if exact.physical_axis(0).as_stated().is_rational() {
                assert!(Compaction::new(&exact, 4, extents(8, 3, 16)).extents()[0] <= box_extent);
            }
        }
    }

    #[test]
    fn dynamic_offset_with_cancelling_divisor_compacts_as_integers() {
        let p_dynamic_offset = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::scaled(&[(OH, Scale::Static(16)), (RH, Scale::Static(8))])
                    .shifted(Offset::Dynamic)
                    .over(4),
                PhysicalAxisMap::of(CI),
            ],
        );
        let p_integer = Projection::new(
            &[OH, RH, CI],
            &[
                PhysicalAxisMap::affine(&[(OH, 4), (RH, 2)]),
                PhysicalAxisMap::of(CI),
            ],
        );
        let c_dynamic = Compaction::new(&p_dynamic_offset, 4, extents(8, 3, 16));
        let c_integer = Compaction::new(&p_integer, 4, extents(8, 3, 16));

        assert_eq!(c_dynamic.steps(), c_integer.steps());
        assert_eq!(c_dynamic.extents(), c_integer.extents());
        assert_eq!(c_dynamic.projection(), c_integer.projection());
        assert_eq!(c_dynamic.steps(), &[2, 1]);
    }
}
