//! The comptime shape of a region's path: the levels taken from a root space ([`Path`]).

use super::{ComputeScope, Level, Partitioning, Space};
use crate::Dimension;

/// The comptime shape of a [`Region`](crate::Region)'s path: the levels taken from a root space,
/// outermost first.
#[derive(Clone, Debug)]
pub struct Path {
    base: usize,
    root: Partitioning,
    levels: Vec<Level>,
}

impl Path {
    pub fn new(base: usize, root: Partitioning, levels: Vec<Level>) -> Self {
        Path { base, root, levels }
    }

    /// The depth of the box this path names.
    pub fn depth(&self) -> usize {
        self.base + self.levels.len()
    }

    pub fn base(&self) -> usize {
        self.base
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn level(&self, i: usize) -> &Level {
        &self.levels[i]
    }

    /// The space the `i`-th level of the path cuts.
    pub fn space_at(&self, i: usize) -> Space {
        self.root.space().leaf(&self.levels[..i])
    }

    /// The box this path names.
    pub fn child(&self) -> Space {
        self.root.space().leaf(&self.levels)
    }

    /// The partitioning's level at this path's depth.
    pub fn next(&self) -> Level {
        let depth = self.depth();
        let levels = self.root.levels();
        assert!(
            depth < levels.len(),
            "this region sits {depth} levels down a partitioning of {} levels, so there is no \
             level below it to iterate; a walk of the kernel's own says `over`",
            levels.len()
        );
        levels[depth].clone()
    }

    /// Who runs the box this path names: the narrowest scope any level from the root down to it
    /// hands its tiles to — a unit, a plane, or, where every level is walked or distributed over
    /// cubes, the cube.
    pub fn scope(&self) -> ComputeScope {
        self.root.levels()[..self.base]
            .iter()
            .chain(&self.levels)
            .filter_map(|level| level.coverage().scope())
            .min()
            .unwrap_or(ComputeScope::Cube)
    }

    /// The root partitioning's levels, outermost first: what a tile placed on this path is walked
    /// with.
    pub fn root_levels(&self) -> Vec<Level> {
        self.root.levels().to_vec()
    }

    /// The planes one cube of the root's partitioning holds ([`Partitioning::planes_per_cube`]).
    pub fn planes_per_cube(&self) -> usize {
        self.root.planes_per_cube() as usize
    }

    /// The dimensions the root's partitioning distributes across a cube's planes that `along`
    /// admits, each with its count of planes, outermost first: the planes holding the same box of a
    /// tile that lacks those dimensions, or splitting the same slices of one that runs along them.
    pub fn planes_along(&self, along: impl Fn(Dimension) -> bool) -> Vec<(Dimension, usize)> {
        let mut handed = self.root.space().clone();
        let mut planes = Vec::new();
        for level in self.root.levels() {
            let scope = level.coverage().scope();
            for dimension in level.dimensions() {
                if !(scope.and_then(ComputeScope::planes).is_some()
                    && level.distributes(dimension)
                    && along(dimension))
                {
                    continue;
                }
                assert!(
                    scope == Some(ComputeScope::Plane),
                    "{dimension:?} is split across the cube's plane groups, and nothing merges what \
                     plane groups hold of the same box yet; deal each group a box of its own"
                );
                let count = level.instances_along(&handed, dimension).unwrap_or_else(|| {
                    panic!(
                        "{dimension:?} is split across the cube's planes at a count only the launch \
                         knows, so the planes holding the same box cannot be counted"
                    )
                });
                planes.push((dimension, count));
            }
            handed = level.child(&handed);
        }
        planes
    }

    /// Whether this path reaches the partitioning's innermost level, with no level below it.
    pub fn at_bottom(&self) -> bool {
        self.depth() == self.root.levels().len()
    }

    /// This path under its root's partitioning folded by `factor` along `dimension`
    /// ([`Partitioning::folded`]), every level it took folded alike.
    ///
    /// # Panics
    ///
    /// Where the root's partitioning or a level the path took does not fold by `factor`.
    pub(crate) fn folded(&self, dimension: Dimension, factor: usize) -> Path {
        let root = self
            .root
            .folded(dimension, factor)
            .expect("the region's partitioning should fold by the factor");
        let levels = self
            .levels
            .iter()
            .map(|level| {
                level
                    .folded(dimension, factor)
                    .expect("every level the region's path took should fold by the factor")
            })
            .collect();
        Path::new(self.base, root, levels)
    }

    /// Where `dimension` sits in the root's space: the position of its runtime size.
    pub(crate) fn root_position(&self, dimension: Dimension) -> usize {
        self.root.space().position(dimension)
    }

    /// This path one level further down.
    pub fn below(&self, level: Level) -> Path {
        let mut levels = self.levels.clone();
        levels.push(level);
        Path::new(self.base, self.root.clone(), levels)
    }
}
