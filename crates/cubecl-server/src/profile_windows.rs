//! The profiling windows a profiler has open, and the tokens that name them.

use cubecl_environment::collections::HashMap;

use crate::server::ProfilingToken;

/// The windows one profiler has open, each under the token that opened it.
///
/// The windows nest: each one closes before every window still open that opened before it, so
/// the window opened last of those open is the innermost.
#[derive(Debug)]
pub struct OpenWindows<W> {
    /// Each open window by the token that opened it. Keyed usage, by token: a window goes in as
    /// it opens and comes out as it closes. Ordered usage, by the token's id: the innermost
    /// window is the one under the greatest. The whole map is also swept to change every window
    /// in place.
    windows: HashMap<ProfilingToken, W>,
    /// The id of the token the next window opened takes.
    next_id: u64,
}

impl<W> OpenWindows<W> {
    /// Opens `window` under a token that names no other window, and returns that token.
    pub fn open(&mut self, window: W) -> ProfilingToken {
        let token = ProfilingToken { id: self.next_id };
        self.next_id += 1;
        self.windows.insert(token, window);
        token
    }

    /// Closes the window `token` opened and returns it; `None` for a token this never issued or
    /// whose window has closed already.
    pub fn close(&mut self, token: ProfilingToken) -> Option<W> {
        self.windows.remove(&token)
    }

    /// The innermost open window, the one opened last of those open; `None` with none open.
    pub fn innermost_mut(&mut self) -> Option<&mut W> {
        innermost(&mut self.windows)
    }

    /// Every open window, in no particular order, to change in place.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut W> {
        self.windows.values_mut()
    }

    /// Whether no window is open.
    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    /// How many windows are open.
    pub fn len(&self) -> usize {
        self.windows.len()
    }
}

impl<W> Default for OpenWindows<W> {
    fn default() -> Self {
        Self {
            windows: HashMap::default(),
            next_id: 0,
        }
    }
}

/// The window of `windows` under the token with the greatest id, the one opened last.
fn innermost<W>(windows: &mut HashMap<ProfilingToken, W>) -> Option<&mut W> {
    windows
        .iter_mut()
        .max_by_key(|(token, _)| token.id)
        .map(|(_, window)| window)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_innermost_window_is_the_one_opened_last() {
        let mut windows = OpenWindows::default();
        windows.open("outer");
        windows.open("inner");

        assert_eq!(windows.innermost_mut(), Some(&mut "inner"));
    }

    #[test]
    fn closing_the_innermost_window_makes_the_one_before_it_innermost() {
        let mut windows = OpenWindows::default();
        windows.open("outer");
        let inner = windows.open("inner");

        windows.close(inner);

        assert_eq!(windows.innermost_mut(), Some(&mut "outer"));
    }

    #[test]
    fn no_window_is_innermost_with_none_open() {
        let mut windows = OpenWindows::<&str>::default();

        assert_eq!(windows.innermost_mut(), None);
    }
}
