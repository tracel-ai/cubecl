//! Where a tile sits in its partitioning.

use crate::space::partition::compute_scope::ComputeScope;
use crate::{Dimension, Level, Space};

/// A tile's place in its nest: its box (`space`), how many levels down it sits (`depth`), and the
/// partitioning levels it is walked with (`levels`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Placement {
    pub space: Space,
    pub depth: usize,
    /// The nest's levels, outermost first: read in order up to and past a depth, and
    /// searched for a level.
    pub levels: Vec<Level>,
}

impl Placement {
    pub fn new(space: Space, depth: usize, levels: Vec<Level>) -> Self {
        Placement {
            space,
            depth,
            levels,
        }
    }

    /// At the top of `levels`.
    pub fn root(space: Space, levels: Vec<Level>) -> Self {
        Placement::new(space, 0, levels)
    }

    /// Outside any partitioning.
    pub fn alone(space: Space) -> Self {
        Placement::new(space, 0, Vec::new())
    }

    /// Who holds this tile: the narrowest scope a level above it in its nest hands its tiles to,
    /// the cube where none distributes below it. A plane's window of a cube's buffer is the
    /// plane's, whoever filled the buffer.
    pub fn holder(&self) -> ComputeScope {
        self.levels[..self.depth.min(self.levels.len())]
            .iter()
            .filter_map(|level| level.coverage().scope())
            .min()
            .unwrap_or(ComputeScope::Cube)
    }

    /// The levels below this depth.
    pub fn below(&self) -> &[Level] {
        &self.levels[self.depth..]
    }

    /// The levels below `level` in this nest; none where `level` is not one of them.
    pub fn below_level(&self, level: &Level) -> &[Level] {
        match self.levels.iter().position(|other| other == level) {
            Some(at) => &self.levels[at + 1..],
            None => &[],
        }
    }

    /// This place without `dimension`: the box on the Subspace of its other dimensions, at the
    /// same depth of the same levels. A level that cuts `dimension` still names it, as a level
    /// names every dimension of the kernel's Space whatever an operand's Subspace omits, so the
    /// levels count the same regions along every other dimension.
    ///
    /// # Assumptions
    ///
    /// `dimension` is one of the box's dimensions.
    ///
    /// # Panics
    ///
    /// Where its Assumption is broken.
    pub fn restricted(&self, dimension: Dimension) -> Placement {
        let others: Vec<Dimension> = self
            .space
            .dimensions()
            .filter(|&other| other != dimension)
            .collect();
        assert!(
            others.len() < self.space.rank(),
            "Placement::restricted: {dimension:?} should be a dimension of this box"
        );
        Placement::new(
            self.space.subspace(&others),
            self.depth,
            self.levels.clone(),
        )
    }

    /// One level down, through `level`.
    pub fn at_step(&self, level: &Level) -> Placement {
        Placement::new(
            level.child(&self.space),
            self.depth + 1,
            self.levels.clone(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW: Dimension = Dimension(0);
    const COL: Dimension = Dimension(1);

    #[test]
    #[should_panic(expected = "should be a dimension of this box")]
    fn a_place_is_not_restricted_along_a_dimension_it_lacks() {
        Placement::new(Space::new(&[(ROW, 4)]), 0, Vec::new()).restricted(COL);
    }
}
