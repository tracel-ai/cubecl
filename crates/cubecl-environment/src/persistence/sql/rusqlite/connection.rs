use core::time::Duration;

use ::rusqlite::ToSql;
use ::rusqlite::types::{ToSqlOutput, ValueRef};

use super::super::{Param, SqlError};
use super::Row;

/// A connection to a database file, which serves one call at a time.
pub struct Connection(::rusqlite::Connection);

impl Connection {
    /// The engine's connection, wrapped.
    pub fn from_engine(connection: ::rusqlite::Connection) -> Self {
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

    /// Runs `PRAGMA <pragma>`, visiting each row it returns.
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
        Ok(self.0.busy_timeout(timeout)?)
    }

    /// Folds the log into the file and truncates it, answering whether it completed; it
    /// doesn't when another connection holds the log.
    ///
    /// # Errors
    ///
    /// The engine refused the checkpoint, in its words.
    pub fn checkpoint(&self) -> Result<bool, SqlError> {
        checkpoint_on(self)
    }
}

/// [`Connection::execute`].
fn execute_on(
    connection: &::rusqlite::Connection,
    sql: &str,
    params: &[Param<'_>],
) -> Result<u64, SqlError> {
    let mut statement = connection.prepare_cached(sql)?;
    let changed = statement.execute(::rusqlite::params_from_iter(params))?;
    Ok(changed as u64)
}

/// [`Connection::query`].
fn query_on<E: From<SqlError>>(
    connection: &::rusqlite::Connection,
    sql: &str,
    params: &[Param<'_>],
    visit: &mut dyn FnMut(&Row<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let mut statement = connection.prepare_cached(sql).map_err(SqlError::from)?;
    let mut rows = statement
        .query(::rusqlite::params_from_iter(params))
        .map_err(SqlError::from)?;
    while let Some(row) = rows.next().map_err(SqlError::from)? {
        visit(&Row::from_engine(row))?;
    }
    Ok(())
}

/// [`Connection::pragma`].
fn pragma_on(
    connection: &::rusqlite::Connection,
    pragma: &str,
    visit: &mut dyn FnMut(&Row<'_>),
) -> Result<(), SqlError> {
    let mut statement = connection.prepare(&alloc::format!("PRAGMA {pragma}"))?;
    let mut rows = statement.query([])?;
    while let Some(row) = rows.next()? {
        visit(&Row::from_engine(row));
    }
    Ok(())
}

/// [`Connection::checkpoint`].
fn checkpoint_on(connection: &Connection) -> Result<bool, SqlError> {
    let mut complete = true;
    connection.pragma("wal_checkpoint(TRUNCATE)", &mut |row| {
        // A row that doesn't decode is read as "did not complete".
        complete &= row.integer_at(0).is_ok_and(|busy| busy == 0);
    })?;
    Ok(complete)
}

impl ToSql for Param<'_> {
    fn to_sql(&self) -> ::rusqlite::Result<ToSqlOutput<'_>> {
        Ok(ToSqlOutput::Borrowed(match *self {
            Param::Text(text) => ValueRef::Text(text.as_bytes()),
            Param::Blob(blob) => ValueRef::Blob(blob),
            Param::Integer(integer) => ValueRef::Integer(integer),
        }))
    }
}
