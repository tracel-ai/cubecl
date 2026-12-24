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
        let mut errors: Vec<ServerError> = std::mem::take(&mut self.errors);
        match errors.len() {
            0 => Ok(()),
            1 => Err(errors.remove(0)),
            _ => Err(ServerError::Several {
                errors,
                backtrace: BackTrace::capture(),
            }),
        }
    }
}
