//! The SQL engine under an environment's database: the few calls the
//! persistence makes of one, each engine answering them alike, except that
//! SQLite lends a row's text and bytes where Turso hands over copies.
//!
//! `SQLite`, through rusqlite, is the engine under the native files, and
//! Turso the engine under the browser's: each target compiles only its own.
//! Both read and write the same file format.

mod base;

pub(crate) use base::*;

#[cfg(turso_engine)]
mod turso;

#[cfg(turso_engine)]
pub(crate) use self::turso::*;

#[cfg(sqlite_engine)]
mod rusqlite;

#[cfg(sqlite_engine)]
pub(crate) use self::rusqlite::*;
