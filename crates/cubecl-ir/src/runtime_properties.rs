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
        }
    }
}
