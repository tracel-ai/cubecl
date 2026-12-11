//! A buffer's coordinate split into the pieces it is stored as ([`PieceSplit`]).

use cubecl::prelude::*;

use cubecl_std::tensor::layout::{CoordsDyn, Layout, LayoutExpand};

use crate::layout::projection::in_kernel::ProjectionInKernel;

/// The split of a buffer's coordinate into the pieces the buffer stores it as: a layout that only
/// addresses, and answers every position in its bounds, so a checked read through it checks only
/// what its caller and the buffer check.
///
/// # Assumptions
///
/// - Every coordinate it is given lies in the buffer's coordinate box: the window views mask and
///   clamp it first, and the copy engines and the transposed store give it the lines of the
///   buffer's own box.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct PieceSplit {
    /// The buffer's pieces read as digits of the coordinates they store
    /// ([`Projection::pieces_as_digits`]), from the buffer's origin.
    pieces: ProjectionInKernel,
}

#[cube]
impl PieceSplit {
    pub fn new(pieces: ProjectionInKernel) -> Self {
        PieceSplit { pieces }
    }
}

#[cube]
impl Layout for PieceSplit {
    type Coordinates = CoordsDyn;
    type SourceCoordinates = CoordsDyn;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        self.pieces.to_source_pos(pos)
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        (self.pieces.to_source_pos(pos), true.runtime())
    }

    fn shape(&self) -> Self::Coordinates {
        self.pieces.shape()
    }

    fn is_in_bounds(&self, _pos: Self::Coordinates) -> bool {
        true.runtime()
    }
}
