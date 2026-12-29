use alloc::string::ToString;

use super::super::{Opening, SqlError};
use super::Connection;

/// The engine, as a message names it.
pub const ENGINE: &str = "Turso";

/// A database file opened by the engine, which every connection to the file
/// in this process shares.
#[derive(Debug)]
pub struct Database(::turso::Database);

impl Database {
    /// Opens the browser's file at `location`, which this tab alone reads and
    /// writes, whatever `opening` says.
    ///
    /// # Errors
    ///
    /// The browser refused the file, another tab holds it, or the engine refused to open it.
    pub async fn open(location: &str, opening: Opening) -> Result<Self, SqlError> {
        let _ = opening;
        let wal = alloc::format!("{location}-wal");
        let io = crate::persistence::turso_browser::BrowserIo::of_paths(&[location, &wal])
            .await
            .map_err(SqlError::Other)?;
        ::turso::Builder::new_local(location)
            .with_io_impl(alloc::sync::Arc::new(io))
            .build()
            .await
            .map(Self)
            .map_err(SqlError::from)
    }

    /// A new connection to the file.
    ///
    /// # Errors
    ///
    /// The engine refused the connection.
    pub fn connect(&self) -> Result<Connection, SqlError> {
        connect_to(&self.0)
    }
}

/// [`Database::connect`].
fn connect_to(database: &::turso::Database) -> Result<Connection, SqlError> {
    database
        .connect()
        .map(Connection::from_engine)
        .map_err(SqlError::from)
}

impl From<::turso::Error> for SqlError {
    fn from(error: ::turso::Error) -> Self {
        let message = error.to_string();
        match error {
            ::turso::Error::Busy(_) | ::turso::Error::BusySnapshot(_) => Self::Busy(message),
            ::turso::Error::Corrupt(_) => Self::Corrupt(message),
            ::turso::Error::NotAdb(_) => Self::NotADatabase(message),
            ::turso::Error::Readonly(_) => Self::ReadOnly(message),
            ::turso::Error::DatabaseFull(_) => Self::Full(message),
            ::turso::Error::IoError(..) => Self::Io(message),
            _ => Self::Other(message),
        }
    }
}
