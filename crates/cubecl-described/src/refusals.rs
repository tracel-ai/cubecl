use cubecl_environment::backtrace::BackTrace;
use cubecl_server::server::ServerError;

/// Keeps what one stream was refused until its next sync.
#[derive(Debug, Default)]
pub struct RefusalKeeper {
    /// In arrival order.
    errors: Vec<ServerError>,
}

impl RefusalKeeper {
    pub fn keep(&mut self, error: ServerError) {
        self.errors.push(error);
    }

    /// Forgets what was kept, and answers it: one refusal as itself, more as one error.
    pub fn take(&mut self) -> Result<(), ServerError> {
        let mut refused = self.errors.drain(..);
        match (refused.next(), refused.next()) {
            (None, _) => Ok(()),
            (Some(only), None) => Err(only),
            (Some(first), Some(second)) => Err(ServerError::Several {
                errors: [first, second].into_iter().chain(refused).collect(),
                backtrace: BackTrace::capture(),
            }),
        }
    }
}
