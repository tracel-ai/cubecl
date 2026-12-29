use alloc::string::{String, ToString};

use ::rusqlite::{ErrorCode, OpenFlags};

use super::super::{Opening, SqlError};
use super::Connection;

/// The engine, as a message names it.
pub const ENGINE: &str = "SQLite";

/// The pragma that names a file's journal, and the journal a writable file keeps.
const JOURNAL_MODE_PRAGMA: &str = "journal_mode";
const WAL_JOURNAL: &str = "WAL";

/// A database file, which each connection opens on its own: what to open,
/// and how.
#[derive(Debug)]
pub struct Database {
    path: String,
    flags: OpenFlags,
}

impl Database {
    /// Opens the file at `location` as `opening` says: a writable one is
    /// created when missing and put in WAL mode, which the file keeps.
    ///
    /// # Errors
    ///
    /// The engine refused to open the file, or to put it in WAL mode.
    pub async fn open(location: &str, opening: Opening) -> Result<Self, SqlError> {
        match opening {
            Opening::ReadOnly => Self::open_read_only_at(location),
            Opening::Shared | Opening::Staging => Self::open_writable_at(location),
        }
    }

    /// A new connection to the file.
    ///
    /// # Errors
    ///
    /// The engine refused to open the file.
    pub fn connect(&self) -> Result<Connection, SqlError> {
        self.open_connection().map(Connection::from_engine)
    }
}

impl Database {
    /// Opens a file for reading and writing, in WAL mode.
    fn open_writable_at(location: &str) -> Result<Self, SqlError> {
        let database = Self {
            path: location.to_string(),
            flags: OpenFlags::default(),
        };
        database.open_connection()?.pragma_update_and_check(
            None,
            JOURNAL_MODE_PRAGMA,
            WAL_JOURNAL,
            |_| Ok(()),
        )?;
        Ok(database)
    }

    /// Opens a file for reading, tolerating a directory this process may not
    /// write.
    ///
    /// A reader of a WAL file has to create the `-shm` index next to it, so a
    /// file in a container image layer, a Nix store or `/usr/share` fails to
    /// open at all. The URI `immutable=1` form skips locking and the index
    /// entirely, which is right for a file nobody can write, and wrong for one
    /// another process is appending to: it is only ever a fallback.
    fn open_read_only_at(location: &str) -> Result<Self, SqlError> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let in_place = Self {
            path: location.to_string(),
            flags,
        };
        // Opening is lazy; reading the schema is what creates the index, so
        // an open alone proves nothing.
        let read = in_place.open_connection().and_then(|connection| {
            connection.query_row("SELECT count(*) FROM sqlite_schema", [], |_| Ok(()))?;
            Ok(())
        });
        let Err(err) = read else {
            return Ok(in_place);
        };
        log::debug!(
            "cubecl cache: {location} is not readable in place ({err}); reading it immutable"
        );
        Ok(Self {
            path: immutable_uri_of_path(location),
            flags: flags | OpenFlags::SQLITE_OPEN_URI,
        })
    }

    fn open_connection(&self) -> Result<::rusqlite::Connection, SqlError> {
        Ok(::rusqlite::Connection::open_with_flags(
            &self.path, self.flags,
        )?)
    }
}

/// The `file:` URI naming the file at `path` as an immutable database.
fn immutable_uri_of_path(path: &str) -> String {
    let mut uri = String::from("file:");
    for character in path.chars() {
        match character {
            // The only characters that would end the path of a URI.
            '?' => uri.push_str("%3f"),
            '#' => uri.push_str("%23"),
            '%' => uri.push_str("%25"),
            _ => uri.push(character),
        }
    }
    uri.push_str("?immutable=1");
    uri
}

impl From<::rusqlite::Error> for SqlError {
    fn from(error: ::rusqlite::Error) -> Self {
        let message = error.to_string();
        let code = match &error {
            ::rusqlite::Error::SqliteFailure(failure, _) => Some(failure.code),
            _ => None,
        };
        match code {
            Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked) => Self::Busy(message),
            Some(ErrorCode::DatabaseCorrupt) => Self::Corrupt(message),
            Some(ErrorCode::NotADatabase) => Self::NotADatabase(message),
            Some(ErrorCode::ReadOnly) => Self::ReadOnly(message),
            Some(ErrorCode::DiskFull) => Self::Full(message),
            Some(ErrorCode::SystemIoFailure | ErrorCode::CannotOpen) => Self::Io(message),
            _ => Self::Other(message),
        }
    }
}
