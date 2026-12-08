use alloc::string::ToString;
use alloc::vec::Vec;
use core::future::Future;
use core::time::Duration;

use super::super::{Param, SqlError};
use super::Row;

/// A connection to a database file, which serves one call at a time.
pub struct Connection(::turso::Connection);

impl Connection {
    /// The engine's connection, wrapped.
    pub fn from_engine(connection: ::turso::Connection) -> Self {
        Self(connection)
    }

    /// Runs `sql`, returning how many rows it changed.
    ///
    /// # Errors
    ///
    /// The engine refused the statement, in its words.
    pub fn execute(&self, sql: &str, params: &[Param<'_>]) -> Result<u64, SqlError> {
        execute_on(&self.0, sql, params)
    }

    /// Runs `sql`, visiting each row it returns, in order.
    ///
    /// # Errors
    ///
    /// The engine refused the statement, or `visit` failed, stopping the visit.
    pub fn query<E: From<SqlError>>(
        &self,
        sql: &str,
        params: &[Param<'_>],
        visit: &mut dyn FnMut(&Row<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        query_on(&self.0, sql, params, visit)
    }

    /// Runs `PRAGMA <pragma>`, visiting each row it returns. An assignment
    /// answers with no rows, which [`execute`](Self::execute) would refuse.
    ///
    /// # Errors
    ///
    /// The engine refused the pragma, in its words.
    pub fn pragma(&self, pragma: &str, visit: &mut dyn FnMut(&Row<'_>)) -> Result<(), SqlError> {
        pragma_on(&self.0, pragma, visit)
    }

    /// How long a statement waits on a lock another connection holds before
    /// it fails as [`SqlError::Busy`].
    ///
    /// # Errors
    ///
    /// The engine refused the timeout, in its words.
    pub fn busy_timeout(&self, timeout: Duration) -> Result<(), SqlError> {
        self.0.busy_timeout(timeout).map_err(SqlError::from)
    }
}

/// [`Connection::execute`].
fn execute_on(
    connection: &::turso::Connection,
    sql: &str,
    params: &[Param<'_>],
) -> Result<u64, SqlError> {
    drive(connection.execute(sql, values(params))).map_err(SqlError::from)
}

/// [`Connection::query`].
fn query_on<E: From<SqlError>>(
    connection: &::turso::Connection,
    sql: &str,
    params: &[Param<'_>],
    visit: &mut dyn FnMut(&Row<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let mut rows = drive(connection.query(sql, values(params))).map_err(SqlError::from)?;
    while let Some(row) = drive(rows.next()).map_err(SqlError::from)? {
        visit(&Row::from_engine(&row))?;
    }
    Ok(())
}

/// [`Connection::pragma`].
fn pragma_on(
    connection: &::turso::Connection,
    pragma: &str,
    visit: &mut dyn FnMut(&Row<'_>),
) -> Result<(), SqlError> {
    drive(connection.pragma_query(pragma, |row| {
        visit(&Row::from_engine(row));
        Ok(())
    }))
    .map_err(SqlError::from)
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
