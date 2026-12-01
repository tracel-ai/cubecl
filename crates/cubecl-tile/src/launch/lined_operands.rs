//! The operands a launch lines together along one dimension ([`LinedOperands`]).

use crate::{Dimension, Geometry};

/// The operands a launch serves in lines along one dimension, each its geometry and the labels of
/// its trailing axes.
#[derive(Clone, Copy, Debug)]
pub struct LinedOperands<'a> {
    pub dimension: Dimension,
    /// Each operand's geometry and labels: an Arrival Usage, every one asked in turn.
    pub operands: &'a [(&'a Geometry, &'a [Dimension])],
}

impl LinedOperands<'_> {
    /// The widest of `widths` that every operand serves along the dimension and that divides the
    /// leaf edge along it; one where an operand spans a dimension of `overhangs`, since a masked
    /// access counts in lines and would clip wrongly. `leaf_edge` is called only once every
    /// operand is checked and none is masked.
    pub fn widest_vector_size(
        &self,
        widths: impl Iterator<Item = usize>,
        overhangs: &[Dimension],
        leaf_edge: impl FnOnce() -> usize,
    ) -> usize {
        let dimension = self.dimension;
        for (_, dimensions) in self.operands {
            assert_eq!(
                dimensions.last(),
                Some(&dimension),
                "Launcher::vector_size: dimension {dimension:?} should label each operand's innermost axis"
            );
        }
        if self.spans_any(overhangs) {
            return 1;
        }
        let leaf = leaf_edge();
        widths
            .filter(|&width| leaf.is_multiple_of(width) && self.serve_vector_value_count(width))
            .max()
            .unwrap_or(1)
    }
}

impl LinedOperands<'_> {
    /// Whether some operand spans one of `dimensions`.
    fn spans_any(&self, dimensions: &[Dimension]) -> bool {
        self.operands
            .iter()
            .any(|(_, labels)| labels.iter().any(|label| dimensions.contains(label)))
    }

    /// Whether every operand serves lines of `vector_value_count` values along the dimension.
    fn serve_vector_value_count(&self, vector_value_count: usize) -> bool {
        self.operands.iter().all(|(geometry, labels)| {
            geometry
                .serves(&[(self.dimension, vector_value_count)], labels)
                .is_ok()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    /// The widest width every operand serves and the leaf edge divides wins.
    #[test]
    fn the_widest_width_every_operand_serves_wins() {
        let geometry = Geometry::row_major(&[8, 16]);
        let lined = LinedOperands {
            dimension: K,
            operands: &[(&geometry, &[M, K])],
        };
        assert_eq!(
            lined.widest_vector_size([1, 2, 4, 8].into_iter(), &[], || 4),
            4
        );
    }

    /// An operand spanning an overhanging dimension is read a value a line.
    #[test]
    fn an_operand_spanning_an_overhang_is_read_a_value_a_line() {
        let geometry = Geometry::row_major(&[8, 16]);
        let lined = LinedOperands {
            dimension: K,
            operands: &[(&geometry, &[M, K])],
        };
        assert_eq!(
            lined.widest_vector_size([1, 2, 4].into_iter(), &[M], || 16),
            1
        );
    }

    /// Labels whose innermost is another dimension cannot be lined along this one.
    #[test]
    #[should_panic(expected = "should label each operand's innermost axis")]
    fn labels_ending_elsewhere_panic() {
        let geometry = Geometry::row_major(&[8, 16]);
        let lined = LinedOperands {
            dimension: M,
            operands: &[(&geometry, &[M, K])],
        };
        let _ = lined.widest_vector_size([1].into_iter(), &[], || 1);
    }
}
