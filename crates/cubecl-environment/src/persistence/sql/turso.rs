//! Turso under an environment's database in the browser.
//!
//! The engine's API is a set of futures, but its work is synchronous: a
//! statement steps, asks its I/O for a page, and steps again once the I/O has
//! answered. The browser's files are synchronous access handles that answer
//! within the call, so a statement never waits on anything an event loop
//! would deliver. Every statement here is driven to completion on the spot
//! ([`drive`]), and the calls this engine answers are synchronous like the
//! other engine's.
//!
//! Opening is the exception: the browser reaches its files through promises,
//! so [`Database::open`] stays `async`.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::future::Future;
use core::time::Duration;

use super::{Opening, Param, SqlError};

/// The engine, as a message names it.
pub(crate) const ENGINE: &str = "Turso";

/// A database file opened by the engine, which every connection to the file
/// in this process shares.
#[derive(Debug)]
pub(crate) struct Database(::turso::Database);

impl Database {
    /// Opens the browser's file at `location`, which this tab alone reads and
    /// writes, whatever `opening` says.
    pub(crate) async fn open(location: &str, opening: Opening) -> Result<Self, SqlError> {
        let _ = opening;
        let wal = alloc::format!("{location}-wal");
        let io = crate::persistence::turso_browser::BrowserIo::new(&[location, &wal])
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
    pub(crate) fn connect(&self) -> Result<Connection, SqlError> {
        self.0.connect().map(Connection).map_err(SqlError::from)
    }
}

/// Whether `message` is the engine refusing to open a file for this process
/// alone because another process has it open.
///
/// The engine reports it as a locking error, which reaches the SDK as a plain
/// [`::turso::Error::Error`] like most of its errors: the wording is what sets
/// it apart.
fn held_by_another_process(message: &str) -> bool {
    message.contains("in another process") || message.contains("locked by another process")
}

impl From<::turso::Error> for SqlError {
    fn from(error: ::turso::Error) -> Self {
        let message = error.to_string();
        match error {
            ::turso::Error::Busy(_) | ::turso::Error::BusySnapshot(_) => Self::Busy(message),
            ::turso::Error::Error(_) if held_by_another_process(&message) => {
                Self::HeldByAnotherProcess(message)
            }
            ::turso::Error::Corrupt(_) => Self::Corrupt(message),
            ::turso::Error::NotAdb(_) => Self::NotADatabase(message),
            ::turso::Error::Readonly(_) => Self::ReadOnly(message),
            ::turso::Error::DatabaseFull(_) => Self::Full(message),
            ::turso::Error::IoError(..) => Self::Io(message),
            _ => Self::Other(message),
        }
    }
}

/// A connection to a database file.
pub(crate) struct Connection(::turso::Connection);

impl Connection {
    /// Runs `sql`, returning how many rows it changed.
    pub(crate) fn execute(&self, sql: &str, params: &[Param<'_>]) -> Result<u64, SqlError> {
        drive(self.0.execute(sql, values(params))).map_err(SqlError::from)
    }

    /// Runs `sql`, visiting each row it returns, in order.
    pub(crate) fn query<E: From<SqlError>>(
        &self,
        sql: &str,
        params: &[Param<'_>],
        visit: &mut dyn FnMut(&Row<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut rows = drive(self.0.query(sql, values(params))).map_err(SqlError::from)?;
        while let Some(row) = drive(rows.next()).map_err(SqlError::from)? {
            visit(&Row(&row))?;
        }
        Ok(())
    }

    /// Runs `PRAGMA <pragma>`, visiting each row it returns. An assignment
    /// answers with no rows, which [`execute`](Self::execute) would refuse.
    pub(crate) fn pragma(
        &self,
        pragma: &str,
        visit: &mut dyn FnMut(&Row<'_>),
    ) -> Result<(), SqlError> {
        drive(self.0.pragma_query(pragma, |row| {
            visit(&Row(row));
            Ok(())
        }))
        .map_err(SqlError::from)
    }

    /// How long a statement waits on a lock another connection holds before
    /// it fails as [`SqlError::Busy`].
    pub(crate) fn busy_timeout(&self, timeout: Duration) -> Result<(), SqlError> {
        self.0.busy_timeout(timeout).map_err(SqlError::from)
    }
}

/// One row a query returned.
pub(crate) struct Row<'r>(&'r ::turso::Row);

impl Row<'_> {
    /// The text of column `index`.
    pub(crate) fn text(&self, index: usize) -> Result<String, SqlError> {
        self.0.get(index).map_err(SqlError::from)
    }

    /// The bytes of column `index`.
    pub(crate) fn blob(&self, index: usize) -> Result<Vec<u8>, SqlError> {
        self.0.get(index).map_err(SqlError::from)
    }

    /// The integer of column `index`.
    pub(crate) fn integer(&self, index: usize) -> Result<i64, SqlError> {
        self.0.get(index).map_err(SqlError::from)
    }
}

/// `params` as the engine binds them.
fn values(params: &[Param<'_>]) -> Vec<::turso::Value> {
    params
        .iter()
        .map(|param| match *param {
            Param::Text(text) => ::turso::Value::Text(text.to_string()),
            Param::Blob(blob) => ::turso::Value::Blob(blob.to_vec()),
            Param::Integer(integer) => ::turso::Value::Integer(integer),
        })
        .collect()
}

/// Runs one of the engine's futures to completion.
///
/// Nothing in the browser can block, and nothing has to: an engine future is
/// pending only between a step that asked for I/O and the next, and the
/// browser's files ([`crate::persistence::turso_browser`]) answer within the
/// call, so the next poll finds the answer. Polling in a loop is therefore
/// how it is driven — and why a future that awaits the event loop must never
/// come through here. Opening the database does, and stays `async`.
fn drive<T>(future: impl Future<Output = T>) -> T {
    use core::pin::pin;
    use core::task::{Context, Poll, Waker};

    let mut future = pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return output;
        }
    }
}
