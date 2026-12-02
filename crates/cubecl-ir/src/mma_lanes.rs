//! Where a target's manual matrix instruction places an operand's elements in its lanes
//! ([`MmaLanes`]).

use alloc::vec;

#[cfg(feature = "amd")]
use crate::amd::AmdMatrixCore;
#[cfg(feature = "nvidia")]
use crate::nvidia::SmArch;
use crate::{
    CoordinatePart, ElemType, ElementIndex, ElementPositions, TypeHash, VectorSize,
    types::matrix::{MatrixIdent, MatrixShape},
};

/// The cells a lane of Apple's simdgroup matrix holds of any operand: two adjacent columns of one
/// row.
pub const SIMDGROUP_CELLS_PER_LANE: usize = 2;

/// Whose manual matrix instruction a target runs, which places every operand's elements in its
/// lanes: where each lies, and how many a lane holds in one run.
///
/// # Guarantees
///
/// - Each answer depends on the variant and the operand asked alone, so two equal values, and a
///   value and its deserialized copy, answer alike.
/// - A kernel that indexes its fragment by these answers reads it as the instruction holds it.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, TypeHash, Default)]
pub enum MmaLanes {
    /// A target whose lanes this crate does not place: no manual matrix instruction, or one whose
    /// layout is not written down.
    #[default]
    Unstated,
    /// An AMD matrix core's WMMA or MFMA.
    #[cfg(feature = "amd")]
    Amd(AmdMatrixCore),
    /// NVIDIA's `mma.sync`, laid out alike on every compute capability that has it.
    #[cfg(feature = "nvidia")]
    MmaSync,
    /// Apple's `8 × 8` simdgroup matrix, its cells handed over through `thread_elements()`.
    Simdgroup,
}

impl MmaLanes {
    /// Where the elements a lane holds of operand `ident`, of `elem`, in a contraction of `shape`
    /// lie in it. `None` where the lanes are [`Unstated`](Self::Unstated).
    ///
    /// # Assumptions
    ///
    /// - The instruction runs `shape` on `elem`: `16 × 16` on an AMD core, `8 × 8 × 8` on the
    ///   simdgroup matrix, a PTX `mma.sync` shape on NVIDIA.
    #[cfg_attr(not(all(feature = "amd", feature = "nvidia")), allow(unused_variables))]
    pub fn element_positions(
        self,
        ident: MatrixIdent,
        shape: MatrixShape,
        elem: ElemType,
    ) -> Option<ElementPositions> {
        match self {
            Self::Unstated => None,
            #[cfg(feature = "amd")]
            Self::Amd(core) => Some(core.element_positions(ident, shape)),
            #[cfg(feature = "nvidia")]
            Self::MmaSync => Some(SmArch::element_positions(ident, elem)),
            Self::Simdgroup => Some(simdgroup_element_positions()),
        }
    }

    /// The consecutive elements of operand `ident`, of `elem`, in a contraction of `shape` that a
    /// lane holds in one vector: two where the lanes are [`Unstated`](Self::Unstated).
    ///
    /// # Assumptions
    ///
    /// - The instruction runs `shape` on `elem`, as for
    ///   [`element_positions`](Self::element_positions).
    #[cfg_attr(not(all(feature = "amd", feature = "nvidia")), allow(unused_variables))]
    pub fn contiguous_elements(
        self,
        ident: MatrixIdent,
        shape: MatrixShape,
        elem: ElemType,
    ) -> VectorSize {
        match self {
            Self::Unstated => 2,
            #[cfg(feature = "amd")]
            Self::Amd(core) => core.contiguous_elements(ident, shape, elem),
            #[cfg(feature = "nvidia")]
            Self::MmaSync => SmArch::contiguous_elements(ident, elem),
            Self::Simdgroup => SIMDGROUP_CELLS_PER_LANE,
        }
    }
}

/// Where a simdgroup matrix lane's cells lie, whatever the operand: lane `l` holds row
/// `(l / 16) * 4 + (l / 2) % 4` and columns `((l / 8) % 2) * 4 + (l % 2) * 2` and the one after
/// it. Apple does not document it; MLX's `BaseMMAFrag` relies on it on every Apple GPU MLX runs
/// on, and the manual MMA runtime tests check it on the device they run on.
fn simdgroup_element_positions() -> ElementPositions {
    let lane = CoordinatePart::of(ElementIndex::Lane);
    ElementPositions {
        row: vec![
            lane.in_runs_of(16).spaced_by(4),
            lane.in_runs_of(2).counted_over(4),
        ],
        col: vec![
            lane.in_runs_of(8).counted_over(2).spaced_by(4),
            lane.counted_over(2).spaced_by(SIMDGROUP_CELLS_PER_LANE),
            CoordinatePart::of(ElementIndex::Nth),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FloatKind;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// The 32 lanes of a simdgroup matrix hold each of its `8 × 8` cells once.
    #[test]
    fn the_lanes_of_a_simdgroup_matrix_hold_every_cell_once() {
        let positions = MmaLanes::Simdgroup
            .element_positions(MatrixIdent::A, (8, 8, 8).into(), F16)
            .expect("the simdgroup matrix should state its positions");
        let mut held = [[0; 8]; 8];
        for lane in 0..32 {
            for nth in 0..SIMDGROUP_CELLS_PER_LANE {
                let (row, col) = positions.of_nth(lane, nth);
                held[row][col] += 1;
            }
        }
        assert_eq!(held, [[1; 8]; 8]);
    }

    /// Lanes no instruction places state no positions and hold two elements a run.
    #[test]
    fn unstated_lanes_state_no_positions() {
        let lanes = MmaLanes::Unstated;
        let shape = (16, 16, 16).into();
        assert_eq!(lanes.element_positions(MatrixIdent::A, shape, F16), None);
        assert_eq!(lanes.contiguous_elements(MatrixIdent::A, shape, F16), 2);
    }
}
