//! The profiling windows a profiler has open, and the tokens that name them.

use alloc::vec::Vec;

use crate::server::ProfilingToken;

/// The windows one profiler has open, each under the token that opened it.
#[derive(Debug)]
pub struct OpenWindows<W> {
    /// Each open window with the token that opened it, in the order they opened. Keyed usage, by
    /// token: a window goes in as it opens and comes out as it closes, found by scanning from the
    /// back. Arrival usage: the innermost window is the last one in. The whole list is also swept
    /// to change every window in place.
    windows: Vec<(ProfilingToken, W)>,
    /// The id of the token the next window opened takes.
    next_id: u64,
}

impl<W> OpenWindows<W> {
    /// Opens `window` under a token that names no other window, and returns that token.
    pub fn open(&mut self, window: W) -> ProfilingToken {
        let token = ProfilingToken { id: self.next_id };
        self.next_id += 1;
        self.windows.push((token, window));
        token
    }

    /// Closes the window `token` opened and returns it; `None` where no window under `token` is
    /// open.
    pub fn close(&mut self, token: ProfilingToken) -> Option<W> {
        take_window(&mut self.windows, token)
    }

    /// The innermost open window, the one opened last of those open; `None` with none open.
    pub fn innermost_mut(&mut self) -> Option<&mut W> {
        self.windows.last_mut().map(|(_, window)| window)
    }

    /// Every open window, in the order they opened, to change in place.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut W> {
        self.windows.iter_mut().map(|(_, window)| window)
    }

    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    pub fn len(&self) -> usize {
        self.windows.len()
    }
}

impl<W> Default for OpenWindows<W> {
    fn default() -> Self {
        Self {
            windows: Vec::new(),
            next_id: 0,
        }
    }
}

/// Takes the window under `token` out of `windows`, scanning from the innermost; `None` where no
/// window under `token` is open.
fn take_window<W>(windows: &mut Vec<(ProfilingToken, W)>, token: ProfilingToken) -> Option<W> {
    let index = windows.iter().rposition(|(open, _)| *open == token)?;
    Some(windows.remove(index).1)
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
    fn closing_a_window_twice_returns_nothing_the_second_time() {
        let mut windows = OpenWindows::default();
        let window = windows.open("window");
        windows.close(window);

        assert_eq!(windows.close(window), None);
    }
}
