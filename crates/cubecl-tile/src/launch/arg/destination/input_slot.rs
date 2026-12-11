//! Typed input port index on a [`TileLauncher`](super::TileLauncher): [`InputSlot`].

/// Index of one input operand slot on a [`TileLauncher`](super::TileLauncher), preventing
/// positional mix-ups with widths or element counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InputSlot {
    /// Zero-based index into [`TileLaunchSpec::inputs`](super::TileLaunchSpec::inputs).
    pub index: usize,
}
