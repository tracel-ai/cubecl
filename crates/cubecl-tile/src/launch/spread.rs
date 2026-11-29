//! What the Lowering reads to decide a launch's [`DimensionSpread`](crate::layout::DimensionSpread):
//! each operand the caller marks ([`SpreadOperand`]) and the launch's box along the dimension
//! ([`SpreadRequest`]).

use crate::{ComputeScope, Delivery, Dimension, Geometry, Partitioning, Space};

/// One operand a caller offers to take a launch's spread: an operand that holds its data and
/// spans the spread dimension, as it will be bound.
///
/// # Assumptions
///
/// - `stretch_elements` covers every run of consecutive values along the dimension that an access
///   of the operand makes in global memory: its lines, a fragment's rows, a copy engine's box.
#[derive(Clone, Copy, Debug)]
pub struct SpreadOperand<'a> {
    /// The operand's buffer, as it will be bound.
    pub geometry: &'a Geometry,
    /// The dimensions its trailing axes carry, the innermost last.
    pub dimensions: &'a [Dimension],
    /// The bytes one of its values takes.
    pub element_bytes: usize,
    /// The longest run of consecutive values along the dimension one of its accesses makes.
    pub stretch_elements: usize,
    /// Who moves it into a stage.
    pub delivery: Delivery,
}

impl SpreadOperand<'_> {
    /// The bytes between two rows of this operand along `dimension`: the stride of its axis next
    /// out from the innermost, where the innermost carries `dimension`; `None` otherwise.
    pub(crate) fn row_stride_bytes(&self, dimension: Dimension) -> Option<usize> {
        let strides = self.geometry.strides();
        let row = strides.len().checked_sub(2)?;
        (self.dimensions.last() == Some(&dimension)).then(|| strides[row] * self.element_bytes)
    }
}

/// What a spread decision reads of one launch: the dimension, its extent, the box one cube covers
/// along it, and the operands the caller marks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpreadRequest<'a> {
    pub dimension: Dimension,
    pub extent_coordinates: usize,
    pub box_coordinates: usize,
    pub operands: &'a [SpreadOperand<'a>],
}

impl<'a> SpreadRequest<'a> {
    /// The request of a launch partitioned as `partitioning` over `concrete`'s extents, or `None`
    /// where no spread can apply along `dimension`: no level distributes over cubes, the kernel
    /// leaves the dimension's extent dynamic, or the cubes do not cut it into whole boxes.
    pub(crate) fn of(
        partitioning: &Partitioning,
        concrete: &Space,
        dimension: Dimension,
        operands: &'a [SpreadOperand<'a>],
    ) -> Option<SpreadRequest<'a>> {
        let kernel = partitioning.space();
        if !kernel.contains(dimension) || kernel.is_dynamic(dimension) {
            return None;
        }
        partitioning.level_distributed(ComputeScope::Cube)?;
        let over_concrete = Partitioning::new(concrete.clone(), partitioning.levels().to_vec());
        let box_coordinates = over_concrete.box_of(ComputeScope::Cube).extent(dimension);
        let extent_coordinates = concrete.extent(dimension);
        let cut = box_coordinates < extent_coordinates
            && extent_coordinates.is_multiple_of(box_coordinates);
        cut.then_some(SpreadRequest {
            dimension,
            extent_coordinates,
            box_coordinates,
            operands,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Levels;

    const K: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);

    fn cubes_along_n(n: usize, box_n: usize) -> Partitioning {
        Partitioning::new(
            Space::new(&[(K, 64), (N, n)]),
            Levels::leaf(&[(K, 16), (N, box_n)])
                .walk_every(&[K])
                .cubes(&[N])
                .build(),
        )
    }

    #[test]
    fn a_request_reads_the_cube_box_and_the_extent() {
        let partitioning = cubes_along_n(3072, 64);
        let request =
            SpreadRequest::of(&partitioning, partitioning.space(), N, &[]).expect("cut along N");
        assert_eq!(request.box_coordinates, 64);
        assert_eq!(request.extent_coordinates, 3072);
    }

    #[test]
    fn a_cube_box_spanning_the_extent_gives_no_request() {
        let partitioning = cubes_along_n(64, 64);
        assert!(SpreadRequest::of(&partitioning, partitioning.space(), N, &[]).is_none());
    }

    #[test]
    fn a_dimension_the_kernel_leaves_dynamic_gives_no_request() {
        let concrete = Space::new(&[(K, 64), (N, 3072)]);
        let partitioning = Partitioning::new(
            Space::new(&[(K, 64), (N, 3072)]).with_dynamic(&[N]),
            Levels::leaf(&[(K, 16), (N, 64)])
                .walk_every(&[K])
                .cubes(&[N])
                .build(),
        );
        assert!(SpreadRequest::of(&partitioning, &concrete, N, &[]).is_none());
    }

    #[test]
    fn rows_of_an_operand_laid_along_another_dimension_have_no_stride() {
        let geometry = Geometry::row_major(&[64, 3072]);
        let operand = SpreadOperand {
            geometry: &geometry,
            dimensions: &[K, N],
            element_bytes: 2,
            stretch_elements: 8,
            delivery: Delivery::SyncPerUnit,
        };
        assert_eq!(operand.row_stride_bytes(N), Some(6144));
        assert_eq!(operand.row_stride_bytes(K), None);
    }
}
