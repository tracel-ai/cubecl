//! An operand bound to a launch: the [`Bound`].

use cubecl::ir::ElemType;
use cubecl::prelude::*;

use super::Unbound;
use crate::launch::arg::output::{self, OutputArgs};
use crate::{Boundary, Decline, Geometry, Indexing, TileSpec, TileTensorLaunch};

/// A bound operand: its tensor argument and the element its buffer holds, comptime [`TileSpec`] and
/// served width.
pub struct Bound {
    values: BoundValues,
    /// Served width (values per line); a packed binding is narrower by the packing factor.
    vector_size: usize,
    spec: TileSpec,
}

/// What a [`Bound`] operand reads: its tensor and the element its buffer holds, the launch a table
/// places it through, or nothing for an operand built over geometry alone.
enum BoundValues {
    Tensor(TensorArg, ElemType),
    Indexed(TileTensorLaunch),
    Geometry,
}

impl Bound {
    /// The operand as the kernel's [`TileTensor`](crate::TileTensor) launch argument.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor: an [`Arg`] built with a binding.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn arg(self) -> TileTensorLaunch {
        launch_arg(self)
    }

    /// This operand read through `table` under `indexing`, as
    /// [`TileTensorLaunch::indexed`] states it, so a destination that serves the operand serves
    /// the indexed one. [`spec`](Self::spec) is then the spec the indexed launch compiles with.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor that no table places yet.
    ///
    /// # Errors
    ///
    /// As [`TileTensorLaunch::indexed`].
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn indexed(self, table: TileTensorLaunch, indexing: Indexing) -> Result<Self, Decline> {
        let vector_size = self.vector_size;
        let launch = self.arg().indexed(table, indexing)?;
        Ok(Bound {
            spec: launch.spec().clone(),
            values: BoundValues::Indexed(launch),
            vector_size,
        })
    }

    /// The tensor argument itself.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor: an [`Arg`] built with a binding, and no table places it.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn tensor(self) -> TensorArg {
        tensor_arg(self)
    }

    /// The comptime spec the kernel compiles this operand with.
    pub fn spec(&self) -> &TileSpec {
        &self.spec
    }

    /// The width it is served at, in values a line; a packed binding is declared narrower
    /// ([`bound_width`](Self::bound_width)).
    pub fn vector_size(&self) -> usize {
        self.vector_size
    }

    /// This operand with `boundaries` checking its coordinate dimensions, one entry per
    /// coordinate dimension: a `Some` replaces the mode the launch gave the dimension, and a
    /// `None` keeps it.
    ///
    /// # Assumptions
    ///
    /// The operand is not placed by a table, whose launch already holds its spec, and
    /// `boundaries` holds one entry per coordinate dimension.
    ///
    /// # Errors
    ///
    /// [`Decline::UncheckableVectorEdge`] where it adds a check on the innermost dimension of an
    /// operand served wider than one value a line, or turns a masking check there into a clamp;
    /// [`Decline::MixedEdgeFills`] where its masking modes are then of two different monoids;
    /// and
    /// [`Decline::IdentityEdgePastDelivery`], [`Decline::IdentityEdgeOfPackedValues`] or
    /// [`Decline::CheckedInsideStorageTile`] where the edges read through its delivery, packing
    /// or storage tiles as no launch can serve.
    ///
    /// # Panics
    ///
    /// For an operand a table places, or where `boundaries` holds a count other than its
    /// coordinate rank.
    pub fn with_boundaries(self, boundaries: &[Option<Boundary>]) -> Result<Self, Decline> {
        added_boundaries(self, boundaries)
    }

    /// The width the binding is declared at, narrower than `vector_size` when packed: a packed
    /// binding served fewer values a line than a word holds is still read a whole word at a time.
    pub fn bound_width(&self) -> usize {
        self.spec.packing().physical(self.vector_size).max(1)
    }

    /// This operand as an [`Output::Tensor`](crate::launch::Output::Tensor): read and replaced.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor: an [`Arg`] built with a binding.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn output<E: Numeric>(self) -> OutputArgs<'static, E> {
        output::output::<E>(self)
    }

    /// This operand as an [`Output::Atomic`](crate::launch::Output::Atomic), which only ever adds.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor: an [`Arg`] built with a binding, and no table places it. Its
    /// buffer arrives holding zero.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn atomic<E: Numeric>(self) -> OutputArgs<'static, E> {
        output::atomic::<E>(self)
    }
}

impl Bound {
    /// The operand reading `tensor` and the element its buffer holds, or geometry alone where
    /// `None`, served `vector_size` values a line under `spec`.
    pub(crate) fn new(
        tensor: Option<(TensorArg, ElemType)>,
        vector_size: usize,
        spec: TileSpec,
    ) -> Self {
        Bound {
            values: match tensor {
                Some((tensor, element)) => BoundValues::Tensor(tensor, element),
                None => BoundValues::Geometry,
            },
            vector_size,
            spec,
        }
    }

    /// The operand's spec and width beside `geometry`, its tensor dropped.
    pub(crate) fn into_unbound(self, geometry: Geometry) -> Unbound {
        Unbound {
            spec: self.spec,
            vector_size: self.vector_size,
            geometry,
        }
    }
}

/// [`Bound::tensor`].
fn tensor_arg(this: Bound) -> TensorArg {
    match this.values {
        BoundValues::Tensor(tensor, _) => tensor,
        BoundValues::Indexed(_) => {
            panic!("Bound::tensor: a table should not place an operand read as a bare tensor")
        }
        BoundValues::Geometry => {
            panic!("Bound::tensor: the operand should hold a tensor, not geometry alone")
        }
    }
}

/// [`Bound::arg`].
fn launch_arg(this: Bound) -> TileTensorLaunch {
    let width = this.bound_width();
    match this.values {
        BoundValues::Tensor(tensor, element) => {
            TileTensorLaunch::new(tensor, element, width, this.spec)
        }
        BoundValues::Indexed(launch) => launch,
        BoundValues::Geometry => {
            panic!("Bound::arg: the operand should hold a tensor, not geometry alone")
        }
    }
}

/// [`Bound::with_boundaries`].
fn added_boundaries(mut bound: Bound, boundaries: &[Option<Boundary>]) -> Result<Bound, Decline> {
    assert!(
        !matches!(bound.values, BoundValues::Indexed(_)),
        "Bound::with_boundaries: the spec should not change once a table places the operand"
    );
    let rank = bound.spec.projection().coordinate_rank();
    assert!(
        boundaries.len() == rank,
        "Bound::with_boundaries: {} modes stated but the operand has {rank} coordinate dimensions",
        boundaries.len()
    );
    let kept = bound.spec.boundary_modes();
    let kept_at = |pa: usize| kept.get(pa).copied().flatten();
    let merged: Vec<Option<Boundary>> = boundaries
        .iter()
        .enumerate()
        .map(|(pa, &stated)| stated.or(kept_at(pa)))
        .collect();
    // A line of the innermost dimension is checked whole only where it masks: a check added
    // there, or one turned into a clamp, could cut a line.
    let innermost = rank.saturating_sub(1);
    let (was, now) = (kept_at(innermost), merged.last().copied().flatten());
    let cuts_a_line = match (was, now) {
        (None, Some(_)) => true,
        (Some(before), Some(after)) => before.masks() && !after.masks(),
        (_, None) => false,
    };
    if bound.vector_size > 1 && cuts_a_line {
        return Err(Decline::UncheckableVectorEdge);
    }
    let spec = bound.spec.with_modes(&merged);
    spec.servable()?;
    bound.spec = spec;
    Ok(bound)
}
