//! Addressing the bytes: [`Window`] and [`SourceWindow`].

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::memory::base::Guard;
use cubecl::prelude::*;
use cubecl::zspace::SmallVec;
use cubecl_std::tensor::layout::{CoordsDyn, Layout, LayoutExpand};

use crate::operand::boundary::Boundary;
use crate::space::base::MAX_RANK;
use crate::space::coords::Coords;

/// The layout [`Tile::at`] applies: shift every axis to `origin` and crop it to `extent`.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Window {
    /// Where the window starts, one coordinate per axis, read by the axis's position.
    pub origin: Coords<i32>,
    /// The window's extent, one per axis, read by the axis's position.
    pub extent: Coords<u32>,
    /// Absolute logical extent; `is_in_bounds` clips against it, while `shape()` stays `extent`.
    /// Read by the axis's position.
    pub bound: Coords<u32>,
    /// Whether the origin can be negative.
    #[cube(comptime)]
    pub signed: bool,
    /// Per-axis boundary handling; `None` (or an empty list) means in bounds by construction.
    /// Read by the axis's position.
    #[cube(comptime)]
    pub boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
}

#[cube]
impl Window {
    pub fn new(
        origin: Coords<i32>,
        extent: Coords<u32>,
        bound: Coords<u32>,
        #[comptime] signed: bool,
        #[comptime] boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
    ) -> Self {
        // `bound` is left out: a sub-window inherits its parent's, which may differ in rank.
        let origin_rank = origin.len();
        let extent_rank = extent.len();
        comptime!(assert!(
            extent_rank == origin_rank
                && (boundaries.is_empty() || boundaries.len() == origin_rank),
            "Window: origin ({origin_rank}), extent ({extent_rank}) and boundaries ({}) index the \
             same axes and must agree in rank",
            boundaries.len()
        ));
        Window {
            origin,
            extent,
            bound,
            signed,
            boundaries,
        }
    }

    /// Whether `pos` is valid on the selected physical axes.
    #[allow(clippy::needless_range_loop)] // `#[unroll]` requires a range loop.
    pub fn axes_in_bounds(&self, pos: &CoordsDyn, #[comptime] axes: Vec<usize>) -> bool {
        let mut valid = true;
        #[unroll]
        for a in 0..axes.len() {
            let i = comptime!(axes[a]);
            if comptime!(
                self.boundaries
                    .get(i)
                    .copied()
                    .flatten()
                    .is_some_and(Boundary::masks)
            ) {
                valid &= self.axis_in_bounds(pos[i], i);
            }
        }
        valid
    }

    /// Whether `pos` lands inside the buffer on every axis a read does not clamp onto its edge.
    ///
    /// Every axis, not only those the window masks ([`Boundary::masks`]): a window opened at a
    /// box larger than its buffer, as a fragment taller than the rows it is drained into, leaves
    /// the buffer along an axis that names none.
    #[allow(clippy::needless_range_loop)] // `#[unroll]` requires a range loop.
    pub fn holds(&self, pos: &CoordsDyn) -> bool {
        let mut valid = true;
        #[unroll]
        for i in 0..self.origin.len() {
            if comptime!(self.boundaries.get(i).copied().flatten() != Some(Boundary::Clamp)) {
                // Branchless, as each axis's comparison is cheaper than a branch: this runs per
                // cell of every checked read and write.
                valid &= self.lands(pos[i], i);
            }
        }
        valid
    }

    /// This window without axis `position`: its origin, extent, bound and boundary there dropped,
    /// the other axes in order. What a window reads once that axis is held at one index folded
    /// into its buffer's base ([`Memory::restricted`]).
    ///
    /// # Assumptions
    ///
    /// - `position` is one of the window's axes, and its bound states one extent per axis.
    /// - Nothing along that axis is masked or clamped: its bound and boundary go with it, so a
    ///   cell past its edge there is read and written as any other.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where the first Assumption is broken.
    pub fn without_axis(&self, #[comptime] position: usize) -> Window {
        Window {
            origin: self.origin.without_at(position),
            extent: self.extent.without_at(position),
            bound: self.bound.without_at(position),
            signed: comptime!(self.signed),
            boundaries: comptime!(boundaries_without(&self.boundaries, position)),
        }
    }

    /// This window under `guard`: [`Guard::Proved`] drops clamping and [`Boundary`] modes.
    pub fn with_guard(self, #[comptime] guard: Guard) -> Window {
        Window {
            origin: self.origin,
            extent: self.extent,
            bound: self.bound,
            signed: comptime!(guard.checks() && self.signed),
            boundaries: comptime!(match guard {
                Guard::Checked => self.boundaries.clone(),
                Guard::Proved => SmallVec::new(),
            }),
        }
    }

    /// This window addressing as a read that zeroes past the edge must: every axis clamps onto
    /// the edge cell, so the address stays in the buffer whatever the read keeps. Every axis, as
    /// [`holds`](Self::holds) checks every axis.
    #[allow(
        dead_code,
        reason = "called through its expansion, by `WindowedView`'s reads"
    )]
    pub fn edge_clamped(self) -> Window {
        let rank = self.origin.len();
        Window {
            origin: self.origin,
            extent: self.extent,
            bound: self.bound,
            signed: comptime!(self.signed),
            boundaries: comptime!(SmallVec::from_elem(Some(Boundary::Clamp), rank)),
        }
    }
}

#[cube]
impl Window {
    /// The scalar physical-axis check behind [`axes_in_bounds`](Self::axes_in_bounds).
    fn axis_in_bounds(&self, pos: u32, #[comptime] axis: usize) -> bool {
        if comptime!(
            self.boundaries
                .get(axis)
                .copied()
                .flatten()
                .is_some_and(Boundary::masks)
        ) {
            self.lands(pos, axis)
        } else {
            true.runtime()
        }
    }

    /// Whether `pos` along `axis` lands inside the buffer.
    fn lands(&self, pos: u32, #[comptime] axis: usize) -> bool {
        let abs = self.origin.at(axis).plus(pos.cast::<i32>());
        if comptime!(self.signed) {
            (abs >= 0i32) & (abs.cast::<u32>() < self.bound.at(axis))
        } else {
            abs.cast::<u32>() < self.bound.at(axis)
        }
    }

    /// `shifted` along `axis` clamped onto the edge cell of the buffer.
    fn clamped(&self, shifted: u32, #[comptime] axis: usize) -> u32 {
        let bound = self.bound.at(axis);
        let edge = select(shifted >= bound, bound.minus(1u32), shifted);
        // Both arms evaluate: a zero-extent axis's wrapped `bound - 1` is discarded.
        select(bound == 0u32, 0u32, edge)
    }
}

/// `boundaries` without the one of axis `position`; none stated stays none.
fn boundaries_without(
    boundaries: &SmallVec<[Option<Boundary>; MAX_RANK]>,
    position: usize,
) -> SmallVec<[Option<Boundary>; MAX_RANK]> {
    boundaries
        .iter()
        .enumerate()
        .filter(|&(axis, _)| axis != position)
        .map(|(_, &boundary)| boundary)
        .collect()
}

/// Where a gathered stage sits inside the buffer it was filled from; invariant under
/// [`at`](Memory::at).
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct SourceWindow {
    /// The source window's origin, read by the axis's position.
    pub origin: Coords<i32>,
    /// The source buffer's logical extent, read by the axis's position.
    pub bound: Coords<u32>,
    /// Per physical axis, what a stage coordinate is multiplied by to land on the source, read
    /// by the axis's position.
    #[cube(comptime)]
    pub steps: SmallVec<[usize; MAX_RANK]>,
    /// Whether the source origin can be negative.
    #[cube(comptime)]
    pub signed: bool,
    /// The source's per-axis boundary handling, read by the axis's position.
    #[cube(comptime)]
    pub boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
}

#[cube]
impl SourceWindow {
    /// Whether `pos` of the staged window at `stage_origin` lands inside the source on `axes`.
    #[allow(clippy::needless_range_loop)] // `#[unroll]` requires a range loop.
    pub fn axes_in_bounds(
        &self,
        stage_origin: &Coords<i32>,
        pos: &CoordsDyn,
        #[comptime] axes: Vec<usize>,
    ) -> bool {
        let mut valid = true;
        #[unroll]
        for a in 0..axes.len() {
            let i = comptime!(axes[a]);
            if comptime!(
                self.boundaries
                    .get(i)
                    .copied()
                    .flatten()
                    .is_some_and(Boundary::masks)
            ) {
                valid = valid && self.axis_in_bounds(stage_origin.at(i), pos[i], i);
            }
        }
        valid
    }
}

#[cube]
impl SourceWindow {
    /// Whether `stage_origin + pos` on `axis` lands inside the source.
    fn axis_in_bounds(&self, stage_origin: i32, pos: u32, #[comptime] axis: usize) -> bool {
        if comptime!(
            self.boundaries
                .get(axis)
                .copied()
                .flatten()
                .is_some_and(Boundary::masks)
        ) {
            self.lands(stage_origin, pos, axis)
        } else {
            true.runtime()
        }
    }

    /// Whether `stage_origin + pos` on `axis` lands inside the source buffer.
    fn lands(&self, stage_origin: i32, pos: u32, #[comptime] axis: usize) -> bool {
        let step = comptime!(self.steps.get(axis).copied().unwrap_or(1) as i32);
        let cell = (stage_origin + pos.cast::<i32>()) * step;
        let abs = self.origin.at(axis) + cell;
        if comptime!(self.signed) {
            (abs >= 0i32) & (abs.cast::<u32>() < self.bound.at(axis))
        } else {
            abs.cast::<u32>() < self.bound.at(axis)
        }
    }
}

/// Adds a signed `origin` and unsigned `offset`, clamping negative results to zero without
/// branching.
#[cube]
fn shift_signed_to_unsigned(origin: i32, offset: u32) -> u32 {
    let abs = origin.plus(offset.cast::<i32>());
    select(abs >= 0i32, abs.cast::<u32>(), 0u32)
}

#[cube]
impl Layout for Window {
    type Coordinates = CoordsDyn;
    type SourceCoordinates = CoordsDyn;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        let mut out = CoordsDyn::new();

        #[unroll]
        for i in 0..self.origin.len() {
            // Branchless: this runs per tap of every gathered read. Keep unsigned arithmetic pure
            // when the origin cannot be negative so downstream div/mod optimizations stay intact.
            let shifted = if comptime!(self.signed) {
                shift_signed_to_unsigned(self.origin.at(i), pos[i])
            } else {
                self.origin.at(i).cast::<u32>().plus(pos[i])
            };
            let shifted = match comptime!(self.boundaries.get(i).copied().flatten()) {
                Some(Boundary::Clamp) => self.clamped(shifted, i),
                None | Some(Boundary::Zero) | Some(Boundary::Identity(_)) => shifted,
            };
            out.push(shifted);
        }

        out
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        let in_bounds = self.is_in_bounds(pos.clone());
        (self.to_source_pos(pos), in_bounds)
    }

    fn shape(&self) -> Self::Coordinates {
        self.extent.to_dyn()
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        self.holds(&pos)
    }
}
