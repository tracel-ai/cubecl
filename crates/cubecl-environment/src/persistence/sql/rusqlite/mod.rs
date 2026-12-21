//! `SQLite`, through rusqlite, under an environment's native files.
//!
//! `SQLite` coordinates every process sharing a file through the file's own
//! locks and its `-shm` index.

mod connection;
mod database;
mod row;

pub use connection::Connection;
pub use database::{Database, ENGINE};
pub use row::Row;
