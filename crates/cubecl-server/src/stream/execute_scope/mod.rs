mod scope;
mod write_scoped;

pub use scope::{ExecuteScope, ScopedOutcome, failed_writing};
pub use write_scoped::WriteScoped;
