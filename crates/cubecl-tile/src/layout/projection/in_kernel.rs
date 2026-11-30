//! In-kernel evaluation of a [`Projection`] ([`ProjectionInKernel`]).

use cubecl::prelude::*;

use cubecl_std::tensor::layout::{CoordsDyn, Layout, LayoutExpand};

use crate::*;

/// A [`Layout`] mapping a tile's logical coordinate to its window's physical one:
/// `phys[pa] = (Σ logical[dimension] * scale + residue) / divisor`, constant offsets excluded; a
/// digit term reads its digit of `logical[dimension]` plus the tile's start along it.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct ProjectionInKernel {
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
    pub fn new(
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
        scale as u32
    } else {
        scale_in_lines(width, dimension, scale)
    }
}

/// `scale`, a coefficient of `dimension` on the innermost physical axis read `width` at a time,
/// in lines.
fn scale_in_lines(width: usize, dimension: Dimension, scale: isize) -> u32 {
    assert!(
        scale.unsigned_abs().is_multiple_of(width),
        "ProjectionInKernel: {dimension:?} steps {scale} values of a physical axis read {width} at a time, \
         so one line spans more than one {dimension:?}; serve narrower lines, or give {dimension:?} a \
         physical axis of its own"
    );
    (scale / width as isize) as u32
}

#[cube]
impl ProjectionInKernel {
    /// The source coordinate of `pos` with every dimension in `moving` held at zero.
    pub fn anchor(&self, pos: CoordsDyn, #[comptime] moving: Vec<Dimension>) -> CoordsDyn {
        let mut out = CoordsDyn::new();

        #[unroll]
        for pa in 0..comptime!(self.projection.physical_rank()) {
            out.push(self.project_dimension(&pos, pa, moving.clone()));
        }

        out
    }

    /// `anchor` moved to where `pos` places the `moving` dimensions it was anchored against.
    pub fn advance(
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
                if comptime!(moving.contains(&term.dimension)) {
                    steps.push(self.moved_term(&pos, pa, t));
                }
            }
            let n_steps = steps.len();
            out.push(steps.sum(comptime!((0..n_steps).collect::<Vec<_>>())));
        }

        out
    }
}

#[cube]
impl ProjectionInKernel {
    /// [`anchor`](Self::anchor) for one physical axis.
    fn project_dimension(
        &self,
        pos: &CoordsDyn,
        #[comptime] pa: usize,
        #[comptime] moving: Vec<Dimension>,
    ) -> u32 {
        let axis_map = comptime!(self.projection.physical_axis(pa));
        let (terms, offsets) = self.held_terms(pos, pa, moving);
        let n_kept = terms.len();
        let sum = terms.sum(comptime!((0..n_kept).collect::<Vec<_>>()));

        if axis_map.is_rational() {
            self.floored(sum, &offsets, pa)
        } else {
            sum
        }
    }

    /// The terms of physical axis `pa` at `pos` that no dimension in `moving` steps: the products
    /// kept in the numerator, and apart the exact steps added after the floor.
    fn held_terms(
        &self,
        pos: &CoordsDyn,
        #[comptime] pa: usize,
        #[comptime] moving: Vec<Dimension>,
    ) -> (Coords<u32>, Coords<u32>) {
        let axis_map = comptime!(self.projection.physical_axis(pa));
        let n = axis_map.terms().len();
        let mut terms = self.seeded_terms_of_axis(pa);
        let mut offsets = Coords::<u32>::new();
        #[unroll]
        for t in 0..n {
            let term = comptime!(axis_map.terms()[t]);
            if !moving.contains(&term.dimension) {
                self.push_held_term(pos, pa, t, &mut terms, &mut offsets);
            }
        }
        (terms, offsets)
    }

    /// The numerator's first products of physical axis `pa`: under a division the sum starts at
    /// the residue.
    fn seeded_terms_of_axis(&self, #[comptime] pa: usize) -> Coords<u32> {
        let axis_map = comptime!(self.projection.physical_axis(pa));
        let mut terms = Coords::<u32>::new();
        if axis_map.is_rational() {
            terms.push(self.map.residues.at(pa));
        }
        terms
    }

    /// Term `t` of physical axis `pa` at `pos`, pushed to `offsets` where it is an exact step
    /// outside the floor, else to `terms`.
    fn push_held_term(
        &self,
        pos: &CoordsDyn,
        #[comptime] pa: usize,
        #[comptime] t: usize,
        terms: &mut Coords<u32>,
        offsets: &mut Coords<u32>,
    ) {
        let axis_map = comptime!(self.projection.physical_axis(pa));
        let term = comptime!(axis_map.terms()[t]);
        let p = comptime!(self.space.position(term.dimension));
        match (term.digit, axis_map.static_offset_step(t)) {
            (Some(_), _) => terms.push(self.digit_term(pos, pa, t)),
            (None, Some(step)) => offsets.push(pos[p].times(comptime!(step as u32))),
            (None, None) => terms.push(self.scaled_term(pos, pa, t)),
        }
    }

    /// Term `t` of physical axis `pa` at `pos`, neither a digit nor an exact step: the position
    /// times its coefficient.
    fn scaled_term(&self, pos: &CoordsDyn, #[comptime] pa: usize, #[comptime] t: usize) -> u32 {
        let term = comptime!(self.projection.physical_axis(pa).terms()[t]);
        let p = comptime!(self.space.position(term.dimension));
        match term.scale {
            Scale::Static(s) => pos[p].times(comptime!(line_scale(
                &self.space,
                &self.projection,
                self.width,
                pa,
                term.dimension,
                s
            ))),
            Scale::Dynamic { .. } => pos[p].times(self.map.coefficients.at(comptime!(
                self.projection.dynamic_scale_index(pa, t).unwrap()
            ))),
        }
    }

    /// `sum`, the numerator of rational physical axis `pa`, divided by its divisor and floored,
    /// plus the exact steps `offsets` kept outside it.
    fn floored(&self, sum: u32, offsets: &Coords<u32>, #[comptime] pa: usize) -> u32 {
        let axis_map = comptime!(self.projection.physical_axis(pa));
        match axis_map.divisor() {
            Divisor::Static(d) => floored_by_constant(sum, offsets, d),
            Divisor::Dynamic { .. } => sum.divided_by(self.map.coefficients.at(comptime!(
                self.projection.dynamic_divisor_index(pa).unwrap()
            ))),
        }
    }

    /// What term `t` of physical axis `pa`, along a moving dimension, adds where `pos` places that
    /// dimension: its digit where it reads one, its step otherwise.
    fn moved_term(&self, pos: &CoordsDyn, #[comptime] pa: usize, #[comptime] t: usize) -> u32 {
        let term = comptime!(self.projection.physical_axis(pa).terms()[t]);
        if comptime!(term.digit.is_some()) {
            self.digit_term(pos, pa, t)
        } else {
            self.moved_step(pos, pa, t)
        }
    }

    /// Term `t` of physical axis `pa`, a digit, at `pos`: its digit of the position plus the
    /// tile's start along the dimension, times its coefficient.
    fn digit_term(&self, pos: &CoordsDyn, #[comptime] pa: usize, #[comptime] t: usize) -> u32 {
        let term = comptime!(self.projection.physical_axis(pa).terms()[t]);
        let digit = term.digit.unwrap();
        let p = comptime!(self.space.position(term.dimension));
        let start = self
            .map
            .digit_starts
            .at(comptime!(self.projection.digit_start_index(term.dimension)));
        let quotient = pos[p]
            .plus(start)
            .divided_by(comptime!(digit.place_value as u32));
        let place = match digit.quotient {
            Quotient::Whole => quotient,
            Quotient::Modulo => quotient.remainder(comptime!(digit.extent as u32)),
        };
        place.times(comptime!(term.scale.get() as u32))
    }

    /// What term `t` of physical axis `pa`, along a moving dimension and no digit, adds where
    /// `pos` places that dimension.
    fn moved_step(&self, pos: &CoordsDyn, #[comptime] pa: usize, #[comptime] t: usize) -> u32 {
        let axis_map = comptime!(self.projection.physical_axis(pa));
        let term = comptime!(axis_map.terms()[t]);
        let p = comptime!(self.space.position(term.dimension));
        match axis_map.additive_step(t) {
            // Same units as `anchor`'s offset, since the two are added.
            Some(step) => pos[p].times(comptime!(line_scale(
                &self.space,
                &self.projection,
                self.width,
                pa,
                term.dimension,
                step
            ))),
            None => pos[p].times(self.map.coefficients.at(comptime!(
                self.projection.dynamic_scale_index(pa, t).unwrap()
            ))),
        }
    }
}

/// `sum` divided by the constant `d`, floored, plus the exact steps `offsets` kept outside it.
#[cube]
fn floored_by_constant(sum: u32, offsets: &Coords<u32>, #[comptime] d: usize) -> u32 {
    let n_exact = offsets.len();
    let offset = offsets.sum(comptime!((0..n_exact).collect::<Vec<_>>()));
    sum.divided_by(comptime!(d as u32)).plus(offset)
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
