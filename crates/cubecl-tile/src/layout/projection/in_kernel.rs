//! In-kernel evaluation of a [`Projection`] ([`ProjectionInKernel`]).

use cubecl::prelude::*;

use cubecl_std::tensor::layout::{CoordsDyn, Layout, LayoutExpand};

use crate::*;

/// A [`Layout`] mapping a tile's logical coordinate to its window's physical one:
/// `phys[pa] = (Σ logical[dimension] * scale + residue) / divisor`, constant offsets excluded; a
/// digit term reads its digit of `logical[dimension]` plus the tile's start along it.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(crate) struct ProjectionInKernel {
    /// Per-logical-dimension extents in space order, the innermost in lines.
    shape: Coords<u32>,
    /// The runtime coefficients, division residues and digit starts.
    map: RuntimeMap,
    #[cube(comptime)]
    space: Space,
    #[cube(comptime)]
    projection: Projection,
    /// The line width the innermost physical axis is addressed in.
    #[cube(comptime)]
    width: usize,
}

#[cube]
impl ProjectionInKernel {
    pub(crate) fn new(
        shape: Coords<u32>,
        map: RuntimeMap,
        #[comptime] space: Space,
        #[comptime] projection: Projection,
        #[comptime] width: usize,
    ) -> Self {
        let rank = shape.len();
        comptime!(assert!(
            rank == space.rank(),
            "ProjectionInKernel: shape has {rank} entries but the space spans {} dimensions",
            space.rank()
        ));
        let given = map.coefficients.len();
        comptime!(assert!(
            given == projection.dynamic_coefficient_count(),
            "ProjectionInKernel: the projection has {} Dynamic coefficients and divisors but {given} \
             were given",
            projection.dynamic_coefficient_count()
        ));
        let phases = map.residues.len();
        comptime!(assert!(
            phases == projection.physical_rank(),
            "ProjectionInKernel: the projection has {} physical axes but {phases} residues were given",
            projection.physical_rank()
        ));
        let digits = map.digit_starts.len();
        comptime!(assert!(
            digits == projection.digit_dimensions().len(),
            "ProjectionInKernel: the projection folds {} dimensions but {digits} digit starts were \
             given",
            projection.digit_dimensions().len()
        ));
        ProjectionInKernel {
            shape,
            map,
            space,
            projection,
            width,
        }
    }
}

/// A term's coefficient in its physical axis's units: lines on the innermost, which must divide.
/// A backward coefficient is its two's complement, so a wrapping product and sum subtract it.
fn line_scale(
    space: &Space,
    projection: &Projection,
    width: usize,
    pa: usize,
    dimension: Dimension,
    scale: isize,
) -> u32 {
    let innermost = space.dimension_at(space.rank() - 1);
    if pa != projection.physical_rank() - 1 || width == 1 || dimension == innermost {
        return scale as u32;
    }
    assert!(
        scale.unsigned_abs().is_multiple_of(width),
        "ProjectionInKernel: {dimension:?} steps {scale} values of a physical axis read {width} at a time, \
         so one line spans more than one {dimension:?}; serve narrower lines, or give {dimension:?} a \
         physical axis of its own"
    );
    (scale / width as isize) as u32
}

/// How many values one coordinate of `dimension` counts on physical axis `pa`: the line width
/// where `pa` is the innermost axis, read in lines, and `dimension` the innermost dimension, whose
/// coordinates then count lines; `1` otherwise.
fn lined_width(
    space: &Space,
    projection: &Projection,
    width: usize,
    pa: usize,
    dimension: Dimension,
) -> usize {
    let innermost = space.dimension_at(space.rank() - 1);
    match pa == projection.physical_rank() - 1 && dimension == innermost {
        true => width,
        false => 1,
    }
}

#[cube]
impl ProjectionInKernel {
    /// The source coordinate of `pos` with every dimension in `moving` held at zero.
    pub(crate) fn anchor(&self, pos: CoordsDyn, #[comptime] moving: Vec<Dimension>) -> CoordsDyn {
        let mut out = CoordsDyn::new();

        #[unroll]
        for pa in 0..comptime!(self.projection.physical_rank()) {
            out.push(self.project_dimension(&pos, pa, moving.clone()));
        }

        out
    }

    /// [`anchor`](Self::anchor) for one physical axis.
    fn project_dimension(
        &self,
        pos: &CoordsDyn,
        #[comptime] pa: usize,
        #[comptime] moving: Vec<Dimension>,
    ) -> u32 {
        let axis_map = comptime!(self.projection.physical_axis(pa));
        let n = axis_map.terms().len();

        // Per-term products kept in the numerator; under a division the sum starts at the residue.
        let mut terms = Coords::<u32>::new();
        if axis_map.is_rational() {
            terms.push(self.map.residues.at(pa));
        }
        // Exact steps stay outside the numerator, added after the floor.
        let mut offsets = Coords::<u32>::new();
        #[unroll]
        for t in 0..n {
            let term = comptime!(axis_map.terms()[t]);
            if !moving.contains(&term.dimension) {
                let p = comptime!(self.space.position(term.dimension));
                match (term.digit, axis_map.static_offset_step(t)) {
                    (Some(_), _) => terms.push(self.digit_term(pos, pa, t)),
                    (None, Some(step)) => offsets.push(pos[p].times(comptime!(step as u32))),
                    (None, None) => match term.scale {
                        Scale::Static(s) => terms.push(pos[p].times(comptime!(line_scale(
                            &self.space,
                            &self.projection,
                            self.width,
                            pa,
                            term.dimension,
                            s
                        )))),
                        Scale::Dynamic { .. } => {
                            terms.push(pos[p].times(self.map.coefficients.at(comptime!(
                                self.projection.dynamic_scale_index(pa, t).unwrap()
                            ))))
                        }
                    },
                }
            }
        }
        let n_kept = terms.len();
        let n_exact = offsets.len();
        let sum = terms.sum(comptime!((0..n_kept).collect::<Vec<_>>()));

        if axis_map.is_rational() {
            match axis_map.divisor() {
                Divisor::Static(d) => {
                    let offset = offsets.sum(comptime!((0..n_exact).collect::<Vec<_>>()));
                    sum.divided_by(comptime!(d as u32)).plus(offset)
                }
                Divisor::Dynamic { .. } => {
                    let divisor = self.map.coefficients.at(comptime!(
                        self.projection.dynamic_divisor_index(pa).unwrap()
                    ));
                    sum.divided_by(divisor)
                }
            }
        } else {
            sum
        }
    }

    /// Term `t` of physical axis `pa`, a digit, at `pos`: its digit of the position plus the
    /// tile's start along the dimension, times its coefficient. The start counts values; on the
    /// innermost axis read in lines, a digit of the innermost dimension is taken of the position
    /// in values and its product counted back in lines.
    fn digit_term(&self, pos: &CoordsDyn, #[comptime] pa: usize, #[comptime] t: usize) -> u32 {
        let term = comptime!(self.projection.physical_axis(pa).terms()[t]);
        let digit = term.digit.unwrap();
        let p = comptime!(self.space.position(term.dimension));
        let start = self
            .map
            .digit_starts
            .at(comptime!(self.projection.digit_start_index(term.dimension)));
        let width = comptime!(lined_width(
            &self.space,
            &self.projection,
            self.width,
            pa,
            term.dimension
        ));
        let quotient = pos[p]
            .times(comptime!(width as u32))
            .plus(start)
            .divided_by(comptime!(digit.place_value as u32));
        let place = match digit.quotient {
            Quotient::Whole => quotient,
            Quotient::Modulo => quotient.remainder(comptime!(digit.extent as u32)),
        };
        place
            .times(comptime!(term.scale.get() as u32))
            .divided_by(comptime!(width as u32))
    }

    /// `anchor` moved to where `pos` places the `moving` dimensions it was anchored against.
    pub(crate) fn advance(
        &self,
        anchor: &CoordsDyn,
        pos: CoordsDyn,
        #[comptime] moving: Vec<Dimension>,
    ) -> CoordsDyn {
        let mut out = CoordsDyn::new();

        #[unroll]
        for pa in 0..comptime!(self.projection.physical_rank()) {
            let axis_map = comptime!(self.projection.physical_axis(pa));
            let n = axis_map.terms().len();

            let mut steps = Coords::<u32>::new();
            steps.push(anchor[pa]);
            #[unroll]
            for t in 0..n {
                let term = comptime!(axis_map.terms()[t]);
                if moving.contains(&term.dimension) && term.digit.is_some() {
                    steps.push(self.digit_term(&pos, pa, t));
                } else if moving.contains(&term.dimension) {
                    let p = comptime!(self.space.position(term.dimension));
                    match axis_map.additive_step(t) {
                        // Same units as `anchor`'s offset, since the two are added.
                        Some(step) => steps.push(pos[p].times(comptime!(line_scale(
                            &self.space,
                            &self.projection,
                            self.width,
                            pa,
                            term.dimension,
                            step
                        )))),
                        None => steps.push(pos[p].times(self.map.coefficients.at(comptime!(
                            self.projection.dynamic_scale_index(pa, t).unwrap()
                        )))),
                    }
                }
            }
            let n_steps = steps.len();
            out.push(steps.sum(comptime!((0..n_steps).collect::<Vec<_>>())));
        }

        out
    }
}

#[cube]
impl Layout for ProjectionInKernel {
    type Coordinates = CoordsDyn;
    type SourceCoordinates = CoordsDyn;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        self.anchor(pos, comptime!(Vec::new()))
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        let in_bounds = self.is_in_bounds(pos.clone());
        (self.to_source_pos(pos), in_bounds)
    }

    fn shape(&self) -> Self::Coordinates {
        self.shape.to_dyn()
    }

    /// The logical box; physical validity is the [`Window`](crate::Window)'s question.
    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        self.shape.within(pos)
    }
}
