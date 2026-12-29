//! Turso under an environment's database in the browser.
//!
//! The engine's API is a set of futures, but its work is synchronous: a
//! statement steps, asks its I/O for a page, and steps again once the I/O has
//! answered. The browser's files are synchronous access handles that answer
//! within the call, so a statement never waits on anything an event loop
//! would deliver. Every statement here is driven to completion on the spot,
//! and the calls this engine answers are synchronous like the other engine's.
//!
//! Opening is the exception: the browser reaches its files through promises,
//! so [`Database::open`] stays `async`.

mod connection;
mod database;
mod row;

pub use connection::Connection;
pub use database::{Database, ENGINE};
pub use row::Row;
