use crate::{
    ElemType, ElementPositions, MmaLanes, TypeHash, VectorSize,
    types::matrix::{MatrixIdent, MatrixLayout, MatrixShape},
};

/// What a target states of itself to the kernels expanded for it, read while they expand.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, TypeHash, Default)]
pub struct TargetProperties {
    pub mma: MmaProperties,
}

/// How a target's manual matrix instruction holds its operands in the registers of a plane.
///
/// # Guarantees
///
/// - A deserialized value answers every operand query as the value it was serialized from; one
///   stored before its `lanes` were, as [`MmaLanes::Unstated`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, TypeHash)]
pub struct MmaProperties {
    /// The bits one register holds, which a vector of an operand's elements fills.
    pub register_size_bits: usize,
    /// The lanes of the plane the instruction runs on, which a lane's place in an operand counts
    /// over.
    pub const_plane_lane_count: u32,
    /// The layout along which a lane's run of A's elements lies.
    pub register_layout_a: MatrixLayout,
    /// The layout along which a lane's run of B's elements lies.
    pub register_layout_b: MatrixLayout,
    /// The layout along which a lane's run of the accumulator's elements lies.
    pub register_layout_acc: MatrixLayout,
    /// The lanes that hold each cell of A.
    pub register_copy_count_a: usize,
    /// The lanes that hold each cell of B.
    pub register_copy_count_b: usize,
    /// The lanes that hold each cell of the accumulator.
    pub register_copy_count_acc: usize,
    /// Whose manual matrix instruction the target runs, which places every operand's elements in
    /// its lanes.
    #[cfg_attr(feature = "serde", serde(default))]
    pub lanes: MmaLanes,
    pub fragment_positions: FragmentPositions,
    /// Whether the compiler's fragment load reads a lane's run of an A or B operand laid across
    /// the rows of its memory more slowly than one laid along them.
    #[cfg_attr(feature = "serde", serde(default))]
    pub strided_run_read: StridedRunRead,
    /// Where the compiler puts a fragment load among the instructions around it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub fragment_load_order: FragmentLoadOrder,
}

/// Where a compiler puts a fragment load (`cmma::load`) among the instructions around it.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, TypeHash, Default)]
pub enum FragmentLoadOrder {
    /// Where its own scheduler finds best, whatever order the kernel states.
    #[default]
    Scheduled,
    /// Where the kernel states it, so a kernel that states every load of a grid ahead of its
    /// products holds the whole grid in registers.
    AsStated,
}

/// Whether a compiler's fragment load (`cmma::load`) reads a lane's run of an A or B operand more
/// slowly where the run lies across the rows of the memory it loads from, stepping by the stride,
/// than where it lies along a row.
///
/// # Guarantees
///
/// - It describes the compiler's own fragment load of the fragment API alone, no other load.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, TypeHash, Default)]
pub enum StridedRunRead {
    /// No more slowly: the load reads a strided run at the cost of a contiguous one, whether it
    /// reads both whole or both one element at a time.
    #[default]
    Whole,
    /// One element at a time, where it reads a contiguous run in one access.
    ElementWise,
}

/// How a lane's cells of a manual-mma accumulator become its cells of the `A` operand of a product
/// that contracts that accumulator, without leaving the plane's registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccumulatorAsA {
    /// A lane holds an accumulator's cells as it holds the same cells of `A`.
    AsHeld,
    /// A lane holds every other column of a row of the accumulator, the first half of the plane
    /// the even columns and the second the odd ones, where both halves hold the whole row of `A`:
    /// a lane takes the cells of the other parity from the lane half a plane away, at the same
    /// place in its half, the accumulator's `n`th cell being `A`'s cell `2n` or `2n + 1`.
    HalvesByParity,
}

/// Whether a compiler states which lane holds which cell of a fragment of the fragment API.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, TypeHash, Default)]
pub enum FragmentPositions {
    /// The compiler hides which lane holds a cell, as `wmma`, rocWMMA, SPIR-V and Metal do.
    #[default]
    Hidden,
    /// A fragment's registers hold their cells where the manual MMA's element positions say.
    AsElementPositions,
}

impl MmaProperties {
    /// Elements a lane holds in one vector of operand `ident`, of `elem`, in a contraction of
    /// `shape`: what a kernel reads off its own definition of it, for code that picks one ahead.
    pub fn vector_size(
        &self,
        ident: MatrixIdent,
        shape: MatrixShape,
        elem: ElemType,
    ) -> VectorSize {
        self.lanes.contiguous_elements(ident, shape, elem)
    }

    /// Where the elements a lane holds of operand `ident`, of `elem`, in a contraction of `shape`
    /// lie in it, for code that picks a definition ahead.
    ///
    /// # Assumptions
    ///
    /// - The target's positions depend on neither the operand's layout nor its scope.
    ///
    /// # Guarantees
    ///
    /// - The answer is the positions a kernel reads off its own `MmaDefinition` of that operand,
    ///   `None` where the target has no manual matrix instruction for it.
    pub fn element_positions_of(
        &self,
        ident: MatrixIdent,
        shape: MatrixShape,
        elem: ElemType,
    ) -> Option<ElementPositions> {
        self.lanes.element_positions(ident, shape, elem)
    }

    /// How a lane's accumulator cells become its cells of the next product's `A` in registers, or
    /// `None` where they cannot.
    ///
    /// # Assumptions
    ///
    /// - A target that copies `A` and the accumulator across a different count of lanes places
    ///   their cells alike at every shape and element of its manual mma, so its positions at a
    ///   `16 × 16 × 16` contraction of 16-bit values stand for all of them.
    ///
    /// # Guarantees
    ///
    /// - [`AsHeld`](AccumulatorAsA::AsHeld) where `A` and the accumulator lie along the same
    ///   layout, each cell held by as many lanes.
    /// - [`HalvesByParity`](AccumulatorAsA::HalvesByParity) where they lie along the same layout
    ///   but are copied across a different count of lanes, and the target's element positions
    ///   place every lane's cells as that variant says.
    /// - `None` otherwise: where the layouts differ, or where the copy counts differ and the
    ///   target states no positions or places its cells otherwise.
    pub fn accumulator_as_a(&self) -> Option<AccumulatorAsA> {
        if self.register_layout_a != self.register_layout_acc {
            return None;
        }
        if self.register_copy_count_a == self.register_copy_count_acc {
            return Some(AccumulatorAsA::AsHeld);
        }
        self.halves_by_parity()
            .then_some(AccumulatorAsA::HalvesByParity)
    }

    /// The elements a lane holds of operand `ident` of `elems` elements, each held by its
    /// operand's register copy count of lanes.
    pub fn elems_per_lane(&self, ident: MatrixIdent, elems: usize) -> usize {
        let copies = match ident {
            MatrixIdent::A => self.register_copy_count_a,
            MatrixIdent::B => self.register_copy_count_b,
            MatrixIdent::Accumulator => self.register_copy_count_acc,
        };
        elems * copies / self.const_plane_lane_count as usize
    }
}

impl MmaProperties {
    /// Whether every lane's cell `c` of the `A` of a `16 × 16 × 16` contraction of 16-bit values
    /// is the accumulator's cell `c / 2` of the lane at its place in the half `c % 2` of the
    /// plane: [`AccumulatorAsA::HalvesByParity`], memoized per `MmaProperties`.
    fn halves_by_parity(&self) -> bool {
        const MAX_CACHED_TARGET_COUNT: usize = 64;
        static CACHE: cubecl_common::sync::RwLock<alloc::vec::Vec<(MmaProperties, bool)>> =
            cubecl_common::sync::RwLock::new(alloc::vec::Vec::new());

        if let Some((_, matched)) = CACHE.read().iter().find(|(kept, _)| kept == self) {
            return *matched;
        }
        let matched = self.check_halves_by_parity();
        let mut cache = CACHE.write();
        if cache.len() < MAX_CACHED_TARGET_COUNT && !cache.iter().any(|(kept, _)| kept == self) {
            cache.push((self.clone(), matched));
        }
        matched
    }

    fn check_halves_by_parity(&self) -> bool {
        let shape = MatrixShape {
            m: 16,
            n: 16,
            k: 16,
        };
        let elem = ElemType::Float(crate::FloatKind::F16);
        let (Some(a), Some(acc)) = (
            self.element_positions_of(MatrixIdent::A, shape, elem),
            self.element_positions_of(MatrixIdent::Accumulator, shape, elem),
        ) else {
            return false;
        };
        let lanes = self.const_plane_lane_count as usize;
        let half = lanes / 2;
        let cells = shape.num_elems(MatrixIdent::A);
        let a_cells = self.elems_per_lane(MatrixIdent::A, cells);
        let acc_cells = self.elems_per_lane(MatrixIdent::Accumulator, cells);
        a_cells == 2 * acc_cells
            && (0..lanes).all(|lane| {
                (0..a_cells).all(|cell| {
                    let holder = lane % half + half * (cell % 2);
                    a.of_nth(lane, cell) == acc.of_nth(holder, cell / 2)
                })
            })
    }
}

impl Default for MmaProperties {
    fn default() -> Self {
        Self {
            register_size_bits: 32,
            const_plane_lane_count: 32,
            register_layout_a: MatrixLayout::RowMajor,
            register_layout_b: MatrixLayout::ColMajor,
            register_layout_acc: MatrixLayout::RowMajor,
            register_copy_count_a: 1,
            register_copy_count_b: 1,
            register_copy_count_acc: 1,
            lanes: MmaLanes::default(),
            fragment_positions: FragmentPositions::default(),
            strided_run_read: StridedRunRead::default(),
            fragment_load_order: FragmentLoadOrder::default(),
        }
    }
}

#[cfg(all(test, feature = "amd"))]
mod tests {
    use super::*;
    use crate::amd::{AmdMatrixCore, AmdMfma, AmdWmma};

    /// RDNA3 runs its instruction transposed, each half of the plane holding a row's columns of
    /// one parity where `A` holds the whole row in both.
    #[test]
    fn an_rdna3_accumulator_is_an_a_across_the_halves_of_its_plane() {
        let rdna3 = AmdMatrixCore::Wmma(AmdWmma::Rdna3).mma_properties();

        assert_eq!(
            rdna3.accumulator_as_a(),
            Some(AccumulatorAsA::HalvesByParity)
        );
    }

    #[test]
    fn an_rdna4_accumulator_is_an_a_as_held() {
        let rdna4 = AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties();

        assert_eq!(rdna4.accumulator_as_a(), Some(AccumulatorAsA::AsHeld));
    }

    /// CDNA holds its accumulator along its columns, `A` along its rows.
    #[test]
    fn a_cdna_accumulator_is_no_a() {
        let cdna3 = AmdMatrixCore::Mfma(AmdMfma::Cdna3).mma_properties();

        assert_eq!(cdna3.accumulator_as_a(), None);
    }

    /// RDNA3's copy counts over positions the halves do not split by parity, RDNA4's, say
    /// nothing: the positions decide.
    #[test]
    fn copy_counts_alone_make_no_a_across_the_halves() {
        let rdna4_positions = MmaProperties {
            register_copy_count_a: 2,
            ..AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties()
        };

        assert_eq!(rdna4_positions.accumulator_as_a(), None);
    }

    /// Copy counts that differ where the target states no positions say nothing either.
    #[test]
    fn copy_counts_without_positions_make_no_a_across_the_halves() {
        let unstated = MmaProperties {
            register_copy_count_a: 2,
            ..MmaProperties::default()
        };

        assert_eq!(unstated.accumulator_as_a(), None);
    }
}
