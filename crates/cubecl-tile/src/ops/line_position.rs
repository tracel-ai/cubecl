//! Where a value falls among the lines of a width.

/// The line a value falls in and its component there, the lines counted from the first value.
/// Of a count of values, the lines it fills whole and the values left past them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LinePosition {
    /// The line the value falls in; of a count, the whole lines it fills.
    pub line: usize,
    /// The value's component within its line; of a count, the values past its whole lines.
    pub component: usize,
}

impl LinePosition {
    /// Where the value at `value` falls among lines `width` values wide.
    ///
    /// # Assumptions
    ///
    /// `width` is not zero.
    pub fn of(value: usize, width: usize) -> Self {
        LinePosition {
            line: value / width,
            component: value % width,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_inside_a_line_falls_at_its_component() {
        let position = LinePosition::of(9, 4);
        assert_eq!((position.line, position.component), (2, 1));
    }

    #[test]
    fn a_count_of_whole_lines_leaves_no_component() {
        let position = LinePosition::of(8, 4);
        assert_eq!((position.line, position.component), (2, 0));
    }

    #[test]
    fn a_count_shorter_than_a_line_fills_none() {
        let position = LinePosition::of(3, 4);
        assert_eq!((position.line, position.component), (0, 3));
    }
}
