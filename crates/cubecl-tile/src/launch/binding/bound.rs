//! An operand bound to a launch: the [`Bound`].

use cubecl::ir::ElemType;
use cubecl::prelude::*;

use super::Unbound;
use crate::launch::arg::output::{self, OutputArgs};
use crate::operand::boundary::Boundary;
use crate::operand::decline::Decline;
use crate::{Geometry, Indexing, TileSpec, TileTensorLaunch};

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
    /// The operand holds a tensor: an [`Arg`](super::Arg) built with a binding.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn arg(self) -> TileTensorLaunch {
        let width = self.bound_width();
        self.values.into_launch(width, self.spec)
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
    /// The operand holds a tensor: an [`Arg`](super::Arg) built with a binding, and no table places it.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn tensor(self) -> TensorArg {
        self.values.into_tensor()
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
    pub fn with_boundaries(mut self, boundaries: &[Option<Boundary>]) -> Result<Self, Decline> {
        assert!(
            !self.values.is_indexed(),
            "Bound::with_boundaries: the spec should not change once a table places the operand"
        );
        let rank = self.spec.projection().coordinate_rank();
        assert!(
            boundaries.len() == rank,
            "Bound::with_boundaries: {} modes stated but the operand has {rank} coordinate dimensions",
            boundaries.len()
        );
        let merged = self
            .spec
            .edges()
            .with_stated(boundaries, self.vector_size)?;
        self.spec = self.spec.with_modes(&merged);
        self.spec.servable()?;
        Ok(self)
    }

    /// The width the binding is declared at, narrower than `vector_size` when packed.
    ///
    /// # Guarantees
    ///
    /// At least one: a packed binding served fewer values a line than a word holds is still read
    /// a whole word at a time.
    pub fn bound_width(&self) -> usize {
        self.spec.packing().physical(self.vector_size).max(1)
    }

    /// This operand as an [`Output::Tensor`](crate::launch::Output::Tensor): read and replaced.
    ///
    /// # Assumptions
    ///
    /// The operand holds a tensor: an [`Arg`](super::Arg) built with a binding.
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
    /// The operand holds a tensor: an [`Arg`](super::Arg) built with a binding, and no table places it. Its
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
            vector_value_count: self.vector_size,
            geometry,
        }
    }
}

impl BoundValues {
    /// The tensor these values read.
    ///
    /// # Assumptions
    ///
    /// They are a tensor no table places.
    fn into_tensor(self) -> TensorArg {
        match self {
            BoundValues::Tensor(tensor, _) => tensor,
            BoundValues::Indexed(_) => {
                panic!("Bound::tensor: a table should not place an operand read as a bare tensor")
            }
            BoundValues::Geometry => {
                panic!("Bound::tensor: the operand should hold a tensor, not geometry alone")
            }
        }
    }

    /// The kernel's launch argument reading these values bound `width` values a line under
    /// `spec`: the launch a table places them through as it is.
    ///
    /// # Assumptions
    ///
    /// They hold a tensor.
    fn into_launch(self, width: usize, spec: TileSpec) -> TileTensorLaunch {
        match self {
            BoundValues::Tensor(tensor, element) => {
                TileTensorLaunch::new(tensor, element, width, spec)
            }
            BoundValues::Indexed(launch) => launch,
            BoundValues::Geometry => {
                panic!("Bound::arg: the operand should hold a tensor, not geometry alone")
            }
        }
    }

    /// Whether a table places these values, whose launch then already holds their spec.
    fn is_indexed(&self) -> bool {
        matches!(self, BoundValues::Indexed(_))
    }
}
