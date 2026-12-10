//! Cutting a space down a sequence of levels ([`LevelCutter`]).

use crate::{Level, Space};

/// Cuts a space down a sequence of levels, outermost first, yielding each level with the space it
/// cuts.
pub struct LevelCutter<'a> {
    levels: core::slice::Iter<'a, Level>,
    space: Space,
}

impl<'a> LevelCutter<'a> {
    /// `space` about to be cut by `levels`, outermost first.
    pub fn new(space: &Space, levels: &'a [Level]) -> Self {
        LevelCutter {
            levels: levels.iter(),
            space: space.clone(),
        }
    }

    /// The space every level left cuts down to: the leaf.
    pub fn cut_to_leaf(mut self) -> Space {
        self.by_ref().for_each(drop);
        self.space
    }
}

impl<'a> Iterator for LevelCutter<'a> {
    type Item = (&'a Level, Space);

    fn next(&mut self) -> Option<Self::Item> {
        let level = self.levels.next()?;
        let child = level.child(&self.space);
        Some((level, core::mem::replace(&mut self.space, child)))
    }
}

#[cfg(test)]
mod tests {
    use crate::space::base::Space;
    use crate::space::dimension::Dimension;
    use crate::space::partition::level::Level;

    const M: Dimension = Dimension(0);

    /// Each level comes with the space it cuts, outermost first.
    #[test]
    fn each_level_comes_with_the_space_it_cuts() {
        let space = Space::new(&[(M, 64)]);
        let levels = [Level::every(&[(M, 16)]), Level::every(&[(M, 4)])];
        let cut: Vec<_> = super::LevelCutter::new(&space, &levels)
            .map(|(_, space)| space.extent(M))
            .collect();
        assert_eq!(cut, [64, 16]);
    }

    /// The leaf is the space past the last level.
    #[test]
    fn the_leaf_is_the_space_past_the_last_level() {
        let space = Space::new(&[(M, 64)]);
        let levels = [Level::every(&[(M, 16)]), Level::every(&[(M, 4)])];
        let leaf = super::LevelCutter::new(&space, &levels).cut_to_leaf();
        assert_eq!(leaf.extent(M), 4);
    }

    /// With no level, the leaf is the space itself.
    #[test]
    fn the_leaf_of_no_level_is_the_space() {
        let space = Space::new(&[(M, 64)]);
        let leaf = super::LevelCutter::new(&space, &[]).cut_to_leaf();
        assert_eq!(leaf.extent(M), 64);
    }
}
