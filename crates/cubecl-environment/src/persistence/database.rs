//! The database file shared by every namespace of an environment, on the
//! engine [`sql`] names.
//!
//! Every statement runs to completion on the spot, so the keepers this module
//! serves are synchronous like every other. Opening is the exception: the
//! browser reaches its files through promises. The database therefore opens
//! through an `async` step ([`open_ahead`]), which a page awaits once before
//! anything needs it; natively a keeper opens the database itself on first
//! use, blocking on the file system as a file read would.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;

use hashbrown::HashMap;

use super::sql::{self, Opening, Param, SqlError, Transaction, TransactionStart};
use super::{InsertSummary, Insertion, NamespaceSummary, Origin};
use crate::bytes::Bytes;
use crate::sync::{LazyLock, Mutex};

/// The database schema this build reads and writes. A file carrying any other
/// version has its entries table dropped and rebuilt: it is a cache, so the
/// only cost is one cold start. Bump this on any change to
/// [`CREATE_ENTRIES`], including a renamed column.
pub const SCHEMA_VERSION: u32 = 3;

/// The `meta` key holding [`SCHEMA_VERSION`].
pub const SCHEMA_VERSION_KEY: &str = "schema_version";

/// Created first and never dropped, so the schema version survives a rebuild
/// of the entries table.
const CREATE_META: &str = "
    CREATE TABLE IF NOT EXISTS meta (
        k TEXT PRIMARY KEY,
        v TEXT NOT NULL
    )
";

const META_GET: &str = "SELECT v FROM meta WHERE k = ?1";

const META_SET: &str = "INSERT INTO meta (k, v) VALUES (?1, ?2) \
                        ON CONFLICT(k) DO UPDATE SET v = excluded.v";

/// The columns of the entries table, which [`CREATE_ENTRIES`] and
/// [`CREATE_INCOMING`] share.
macro_rules! entries_columns {
    () => {
        "(
            namespace TEXT NOT NULL,
            key BLOB NOT NULL,
            value BLOB NOT NULL,
            origin INTEGER NOT NULL,
            PRIMARY KEY (namespace, key)
        )"
    };
}

const CREATE_ENTRIES: &str = concat!("CREATE TABLE IF NOT EXISTS entries ", entries_columns!());

/// The table a replacement fills before it takes the place of the entries
/// ([`copy_in_batches`]).
#[cfg(native_cache)]
const CREATE_INCOMING: &str = concat!("CREATE TABLE entries_incoming ", entries_columns!());

#[cfg(native_cache)]
const DROP_INCOMING: &str = "DROP TABLE IF EXISTS entries_incoming";

#[cfg(native_cache)]
const INSERT_INCOMING: &str = "INSERT INTO entries_incoming (namespace, key, value, origin) \
                               VALUES (?1, ?2, ?3, ?4)";

/// Run in one write, so that the replacement lands as a whole.
#[cfg(native_cache)]
const SWAP_INCOMING: [&str; 2] = [
    "DROP TABLE entries",
    "ALTER TABLE entries_incoming RENAME TO entries",
];

const DROP_ENTRIES: &str = "DROP TABLE IF EXISTS entries";

/// The keeper's insert rule in one statement: insert-only, except that a
/// local value (origin 0) replaces an imported one (origin 1). The primary
/// key arbitrates, so the check and the write are one atomic step, and the
/// count of changed rows says whether anything was stored.
const INSERT: &str = "INSERT INTO entries (namespace, key, value, origin) \
                      VALUES (?1, ?2, ?3, ?4) \
                      ON CONFLICT(namespace, key) DO UPDATE \
                      SET value = excluded.value, origin = excluded.origin \
                      WHERE entries.origin = 1 AND excluded.origin = 0";

const REPLACE: &str = "INSERT INTO entries (namespace, key, value, origin) \
                       VALUES (?1, ?2, ?3, ?4) \
                       ON CONFLICT(namespace, key) DO UPDATE \
                       SET value = excluded.value, origin = excluded.origin";

const SELECT: &str = "SELECT value FROM entries WHERE namespace = ?1 AND key = ?2";

const SCAN: &str = "SELECT key, value, origin FROM entries WHERE namespace = ?1";

#[cfg(native_cache)]
const KEYS: &str = "SELECT key FROM entries WHERE namespace = ?1";

#[cfg(native_cache)]
const ENTRIES: &str = "SELECT namespace, key, value FROM entries";

const PURGE: &str = "DELETE FROM entries WHERE namespace = ?1";

#[cfg(native_cache)]
const CLEAR: &str = "DELETE FROM entries";

const PURGE_KEY: &str = "DELETE FROM entries WHERE namespace = ?1 AND key = ?2";

const PURGE_RANGE: &str = "DELETE FROM entries WHERE namespace >= ?1 AND namespace < ?2";

const SUMMARY: &str = "SELECT namespace, COUNT(*), SUM(length(key) + length(value)) \
                       FROM entries GROUP BY namespace ORDER BY namespace";

const NAMESPACES: &str = "SELECT DISTINCT namespace FROM entries ORDER BY namespace";

/// One entry the engine refused.
const ONE_FAILED: InsertSummary = InsertSummary {
    stored_count: 0,
    conflict_count: 0,
    failed_count: 1,
};

/// What a failure names when a call spans every namespace.
const NO_NAMESPACE: &str = "";

type DatabaseResult = Result<Arc<sql::Database>, String>;

/// Where one location of the registry stands.
enum DatabaseState {
    /// An opener is at work; each sender waits on its result, an Arrival Usage.
    Opening(Vec<crate::future::channel::Sender<DatabaseResult>>),
    /// Open, and served to every keeper of the location.
    Ready(Arc<sql::Database>),
}

/// The databases this process has opened, by location, so that every
/// namespace of an environment shares one.
static DATABASES: LazyLock<Mutex<HashMap<String, DatabaseState>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// What [`Database::scan_with_origin`] calls per entry: its key, its value, and
/// where it came from.
type OriginVisitor<'a> = dyn FnMut(&[u8], &[u8], Origin) + 'a;

/// How a database opened at a path ([`Database::open_at`]) may be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Opened by [`Database::open_at`], read and never written: not migrated,
    /// not checkpointed, and refused unless the file is an environment at this
    /// build's schema version.
    /// Safe to point at a file another process is writing, and at one in a
    /// directory nobody may write.
    ///
    /// Natively each handle is a connection of its own, so a read-only one
    /// changes nothing for the other connections to the file, the active
    /// environment's stores included.
    ReadOnly,
    /// Read and written, and brought to this build's schema on open exactly
    /// as the active environment's database is: a file of another schema has
    /// its entries dropped.
    ReadWrite,
}

/// Every namespace of an environment's database file at once: the active
/// environment's ([`open_active`](Self::open_active)), or any other
/// ([`open_at`](Self::open_at)).
///
/// A keeper of a namespace is this bound to one namespace. The records of a
/// build ([`crate::records`]) span namespaces — the sessions', and one per
/// record kind — and are read and written through this instead.
///
/// # Guarantees
///
/// - A handle is a connection of its own natively, which serves one call at a time;
///   other handles to the file, of this process or another, are coordinated by the
///   file's locks.
/// - A statement the engine refuses is logged, naming the file, the cause and what to do,
///   and is answered as each function says, never as a panic.
pub struct Database {
    runner: Runner,
    /// Read by [`into_standalone`](Self::into_standalone), which only a file
    /// system has.
    #[cfg_attr(browser_cache, expect(dead_code, reason = "native only"))]
    access: Access,
}

impl Database {
    /// The active environment's database, or `None` when it can't be opened:
    /// a read-only mount, a missing parent directory, a browser page that
    /// hasn't awaited [`crate::environment::open`]. Callers go without
    /// rather than fail, and the failure is logged.
    pub fn open_active() -> Option<Self> {
        Self::try_open_active(Access::ReadWrite)
            .inspect_err(|error| log::warn!("Unable to open the {} cache: {error}", sql::ENGINE))
            .ok()
    }

    /// The environment database file at `path`, whichever environment is
    /// active: a saved environment, one a build ran in, another process's.
    ///
    /// The handle is a connection of its own, beside any other to the file:
    /// the stores of the active environment, when `path` is its file, and
    /// other processes. The file's locks coordinate them.
    ///
    /// # Errors
    ///
    /// When `path` is not UTF-8, when the file can't be opened with `access`,
    /// and, read-only, when it is missing or is not an environment at this
    /// build's schema.
    #[cfg(native_cache)]
    pub fn open_at(path: &std::path::Path, access: Access) -> Result<Self, String> {
        let location = path
            .to_str()
            .ok_or_else(|| format!("database path {path:?} is not valid UTF-8"))?
            .to_string();
        let database = crate::future::block_on(open_at_path(&location, access))?;
        Ok(Self {
            runner: Runner::connected(&database, location)?,
            access,
        })
    }

    /// The value stored under `key` in `namespace`; a read that fails is a miss.
    pub fn get(&self, namespace: &str, key: &[u8]) -> Option<Bytes> {
        self.runner.get(namespace, key)
    }

    /// Stores `value` under `key` in `namespace` unless a value is stored there already, in
    /// one step for every connection: a local value replaces an imported one, and nothing
    /// else overwrites.
    pub fn insert(&self, namespace: &str, key: &[u8], value: &[u8], origin: Origin) -> Insertion {
        self.runner.insert(namespace, key, value, origin)
    }

    /// Stores `value` under `key` in `namespace`, overwriting whatever is there.
    pub fn replace(&self, namespace: &str, key: &[u8], value: &[u8], origin: Origin) -> Insertion {
        self.runner.replace(namespace, key, value, origin)
    }

    /// Stores every entry of `entries` in `namespace` under the rules of
    /// [`insert`](Self::insert), in one transaction: it holds the writer once
    /// rather than once per entry, and lands as a whole.
    ///
    /// # Assumptions
    ///
    /// - `entries` makes no call on this database, which is busy until they are all
    ///   stored.
    ///
    /// # Guarantees
    ///
    /// - A statement that fails stops the batch: what the transaction held, and what
    ///   follows in `entries`, are counted failed, since the engine may have rolled the
    ///   transaction back.
    pub fn insert_many(
        &self,
        namespace: &str,
        entries: &mut dyn Iterator<Item = (Bytes, Bytes)>,
        origin: Origin,
    ) -> InsertSummary {
        self.runner.insert_many(namespace, entries, origin)
    }

    /// Replaces every entry with those of `source`, stored as
    /// [`Origin::Imported`], or with nothing without one.
    ///
    /// The entries of `source` are copied into a table beside the entries in
    /// batches of at most 16 MiB, each its own write, and that
    /// table then takes the entries' place in one small write, so the log
    /// never holds more than a batch, where a whole environment copied in one
    /// write would grow it by about twice the environment's size. The file
    /// holds both until the swap, and keeps that size after it: the pages the
    /// old entries held are free for later writes, the next replacement's
    /// among them, but not given back.
    ///
    /// # Assumptions
    ///
    /// - `source` is another handle than this one, and no other thread replaces
    ///   `source` with this one meanwhile.
    ///
    /// # Guarantees
    ///
    /// - A failure leaves the entries as they were.
    ///
    /// # Errors
    ///
    /// When `source` can't be read or this database can't be written.
    ///
    /// # Panics
    ///
    /// When `source` is this handle, which breaks the Assumption above.
    #[cfg(native_cache)]
    pub fn replace_with(&self, source: Option<&Database>) -> Result<(), String> {
        self.runner
            .replace_with(source.map(|source| &source.runner))
    }

    /// Visits every entry of `namespace`, as
    /// [`scan_with_origin`](Self::scan_with_origin) does without the origin.
    ///
    /// # Assumptions
    ///
    /// - `visit` makes no call on this database, which is busy until the scan returns.
    pub fn scan(&self, namespace: &str, visit: &mut dyn FnMut(&[u8], &[u8])) {
        self.scan_with_origin(namespace, &mut |key, value, _| visit(key, value));
    }

    /// Deletes every entry of `namespace`; a delete that fails is logged, not reported.
    pub fn purge_namespace(&self, namespace: &str) {
        let _ = self.runner.run("purge", namespace, |connection| {
            purge_namespace_on(connection, namespace)
        });
    }

    /// Deletes the entry of `namespace` under `key`, failing as
    /// [`purge_namespace`](Self::purge_namespace) does.
    pub fn purge_key(&self, namespace: &str, key: &[u8]) {
        let _ = self
            .runner
            .run("purge a key from", namespace, |connection| {
                purge_key_on(connection, namespace, key)
            });
    }

    /// Deletes every entry of each namespace in `namespaces`, compared as bytes, failing
    /// as [`purge_namespace`](Self::purge_namespace) does.
    pub fn purge_range(&self, namespaces: Range<&str>) {
        self.runner.purge_range(namespaces);
    }

    /// Visits every entry of `namespace` with the [`Origin`] it was stored
    /// under: whether this environment computed it or imported it. A read that fails ends
    /// the visit, and is logged.
    ///
    /// # Assumptions
    ///
    /// - `visit` makes no call on this database, which is busy until the scan returns.
    pub fn scan_with_origin(&self, namespace: &str, visit: &mut OriginVisitor<'_>) {
        let _ = self.runner.run("scan", namespace, |connection| {
            scan_on(connection, namespace, visit)
        });
    }

    /// Entry count and total size per namespace.
    ///
    /// # Errors
    ///
    /// The database refused the count, in its words.
    pub fn summary(&self) -> Result<Vec<NamespaceSummary>, String> {
        self.runner.run("summarize", NO_NAMESPACE, summarize)
    }

    /// Whether the file was last left [standalone](Self::into_standalone): a
    /// rollback-journal header, which the next writable open turns back into
    /// a WAL one.
    #[cfg(native_cache)]
    pub fn is_standalone(&self) -> bool {
        is_standalone_file(self.runner.location())
    }

    /// Folds the WAL into the file and switches it to a rollback journal, so
    /// that it stands on its own and opens from a directory nobody may write,
    /// as an exported bundle does. Consumes the handle, whose connection is
    /// closed once the journal mode changed.
    ///
    /// # Assumptions
    ///
    /// - No other connection holds the file: the journal mode can't change while one
    ///   does. Other handles from [`open_at`](Self::open_at) on the same file are the
    ///   caller's to drop first.
    ///
    /// # Errors
    ///
    /// When the handle was opened [`Access::ReadOnly`], when the file is an
    /// environment's this process has open (the active one's, or one it was
    /// active on earlier), and when the journal mode does not change.
    #[cfg(native_cache)]
    pub fn into_standalone(self) -> Result<(), String> {
        self.runner.into_standalone(self.access)
    }

    /// The names of every namespace this database holds; none when the read fails.
    pub fn namespaces(&self) -> Vec<String> {
        self.runner
            .run("list the namespaces of", NO_NAMESPACE, namespaces_on)
            .unwrap_or_default()
    }
}

impl Database {
    /// A connection to the active environment's database, used with `access`: the file is
    /// created and brought to this build's schema first, whichever `access` says, since
    /// the environment's stores write it.
    pub(crate) fn try_open_active(access: Access) -> Result<Self, String> {
        let database = database()?;
        Ok(Self {
            runner: Runner::connected(&database, location()?)?,
            access,
        })
    }

    /// Whether the file at `path` holds every entry a connection to it would read: it is
    /// [standalone](Self::is_standalone) and no log lies beside it, which the engine would replay.
    /// Opens no connection, since one to a file in WAL mode leaves files beside it.
    #[cfg(native_cache)]
    pub(crate) fn is_whole_at(path: &std::path::Path) -> bool {
        let Ok(file) = std::fs::canonicalize(path) else {
            return false;
        };
        let mut log = file.clone().into_os_string();
        log.push("-wal");
        file.to_str().is_some_and(is_standalone_file) && !std::path::Path::new(&log).exists()
    }

    /// The keys of `namespace`, read without the values; a read that fails is logged and
    /// answers none.
    #[cfg(native_cache)]
    pub(crate) fn keys(&self, namespace: &str) -> Vec<Vec<u8>> {
        self.runner
            .run("read the keys of", namespace, |connection| {
                collect_rows(connection, KEYS, &[namespace.into()], |row| {
                    row.blob_at(0).map(Vec::from)
                })
            })
            .unwrap_or_default()
    }

    /// Runs `operation` on the connection, for the table beside the entries (a bundle's
    /// manifest).
    #[cfg(native_cache)]
    pub(crate) fn with_connection<T>(&self, operation: impl FnOnce(&sql::Connection) -> T) -> T {
        self.runner.with_connection(operation)
    }

    /// The file, as messages name it.
    pub(crate) fn location(&self) -> &str {
        self.runner.location()
    }
}

impl core::fmt::Debug for Database {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Debug::fmt(&self.runner, formatter)
    }
}

/// An environment's database reads as a bundle: a bundle file carries the
/// same schema, so what one environment holds imports into another the way a
/// shipped bundle does.
impl crate::bundle::Bundle for Database {
    fn get(&self, namespace: &str, key: &[u8]) -> Option<Bytes> {
        Database::get(self, namespace, key)
    }

    fn scan(&self, namespace: &str, visit: &mut dyn FnMut(&[u8], &[u8])) {
        Database::scan(self, namespace, visit);
    }

    fn namespaces(&self) -> Vec<String> {
        Database::namespaces(self)
    }

    fn describe(&self) -> String {
        self.location().to_string()
    }
}

/// Runs the calls of one [`Database`] handle on its connection, one at a time, and
/// explains a failure: it names the file, the cause and what to do, logs it, and reports
/// it.
struct Runner {
    connection: Mutex<sql::Connection>,
    location: String,
}

impl Runner {
    /// Runs `operation` on the connection, a failure explained against `namespace` and the
    /// call `name` names.
    pub fn run<T>(
        &self,
        name: &str,
        namespace: &str,
        operation: impl FnOnce(&sql::Connection) -> Result<T, SqlError>,
    ) -> Result<T, String> {
        operation(&self.connection.lock()).map_err(|error| self.failed(name, namespace, &error))
    }
}

impl Runner {
    /// A connection to `database`, at `location`.
    fn connected(database: &sql::Database, location: String) -> Result<Self, String> {
        Ok(Self {
            connection: Mutex::new(connect(database).map_err(self::error)?),
            location,
        })
    }

    fn location(&self) -> &str {
        &self.location
    }

    /// The failure of the call `name` names on `namespace` for `error`: logged, and
    /// reported.
    fn failed(&self, name: &str, namespace: &str, error: &SqlError) -> String {
        let failure = format!(
            "unable to {name} {}: {}",
            describe(&self.location, namespace),
            explain(error, &self.location)
        );
        log::warn!("{failure}");
        failure
    }

    #[cfg(native_cache)]
    fn with_connection<T>(&self, operation: impl FnOnce(&sql::Connection) -> T) -> T {
        operation(&self.connection.lock())
    }

    /// [`Database::get`].
    fn get(&self, namespace: &str, key: &[u8]) -> Option<Bytes> {
        self.run("read", namespace, |connection| {
            select_on(connection, namespace, key)
        })
        .unwrap_or_default()
    }

    /// [`Database::insert`].
    fn insert(&self, namespace: &str, key: &[u8], value: &[u8], origin: Origin) -> Insertion {
        self.run("write", namespace, |connection| {
            insert_on(connection, namespace, key, value, origin)
        })
        .unwrap_or_else(Insertion::Failed)
    }

    /// [`Database::replace`].
    fn replace(&self, namespace: &str, key: &[u8], value: &[u8], origin: Origin) -> Insertion {
        self.run("replace", namespace, |connection| {
            replace_on(connection, namespace, key, value, origin)
        })
        .unwrap_or_else(Insertion::Failed)
    }

    /// [`Database::purge_range`].
    fn purge_range(&self, namespaces: Range<&str>) {
        let _ = self.run(
            "purge the namespaces from",
            &format!("{}..{}", namespaces.start, namespaces.end),
            |connection| purge_range_on(connection, namespaces.clone()),
        );
    }

    /// [`Database::insert_many`].
    fn insert_many(
        &self,
        namespace: &str,
        entries: &mut dyn Iterator<Item = (Bytes, Bytes)>,
        origin: Origin,
    ) -> InsertSummary {
        let connection = self.connection.lock();
        let transaction = match Transaction::new(&connection, write_transaction()) {
            Ok(transaction) => transaction,
            Err(error) => {
                return self.refused_batch(namespace, &error, InsertSummary::default(), entries);
            }
        };
        let mut summary = InsertSummary::default();
        while let Some((key, value)) = entries.next() {
            match insert_on(&transaction, namespace, &key, &value, origin) {
                Ok(insertion) => summary = summary + InsertSummary::from_insertion(&insertion),
                // The engine may have rolled the whole transaction back, so nothing of it
                // is durable, and what follows would land outside it: the batch stops.
                Err(error) => {
                    return self.refused_batch(namespace, &error, summary + ONE_FAILED, entries);
                }
            }
        }
        match transaction.commit() {
            Ok(()) => summary,
            Err(error) => self.refused_batch(namespace, &error, summary, &mut core::iter::empty()),
        }
    }

    /// `summary` of a batch the engine refused for `error`, which is logged: what it
    /// stored is not durable, and `rest` was never written, so both count failed.
    fn refused_batch(
        &self,
        namespace: &str,
        error: &SqlError,
        summary: InsertSummary,
        rest: &mut dyn Iterator<Item = (Bytes, Bytes)>,
    ) -> InsertSummary {
        self.failed("batch write", namespace, error);
        InsertSummary {
            stored_count: 0,
            conflict_count: summary.conflict_count,
            failed_count: summary.failed_count + summary.stored_count + rest.count(),
        }
    }

    /// [`Database::replace_with`].
    #[cfg(native_cache)]
    fn replace_with(&self, source: Option<&Runner>) -> Result<(), String> {
        assert!(
            source.is_none_or(|source| !core::ptr::eq(self, source)),
            "a database should be replaced with another one's entries"
        );
        let connection = self.connection.lock();
        let source = source.map(|source| source.connection.lock());
        copy_in_batches(&connection, source.as_deref())
            .inspect_err(|err| log::warn!("Unable to replace {}: {err}", self.location))?;
        restart_log(&connection, &self.location);
        Ok(())
    }

    /// [`Database::into_standalone`], of a handle opened with `access`.
    #[cfg(native_cache)]
    fn into_standalone(self, access: Access) -> Result<(), String> {
        if access == Access::ReadOnly {
            return Err(format!("{} was opened read-only", self.location));
        }
        if is_registered_file(&self.location) {
            return Err(format!(
                "{} is open as an environment's database in this process",
                self.location
            ));
        }
        make_standalone(
            self.connection.into_inner(),
            std::path::Path::new(&self.location),
        )
    }
}

impl core::fmt::Debug for Runner {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Database")
            .field("location", &self.location)
            .finish()
    }
}

/// The most bytes of entries one write of a replacement copies, which bounds
/// how far the copy grows the log.
#[cfg(native_cache)]
const COPY_BATCH_BYTES: usize = 16 * 1024 * 1024;

/// Replaces the entries of the database behind `connection` with every
/// entry of `source` as [`Origin::Imported`], or empties them without one.
///
/// The entries are copied into a table of their own, [`COPY_BATCH_BYTES`] at a
/// time, which then takes the entries' place in one write
/// ([`SWAP_INCOMING`]): until that write, the entries are as they were, and
/// a failure before it drops the copy and leaves them so.
#[cfg(native_cache)]
fn copy_in_batches(
    connection: &sql::Connection,
    source: Option<&sql::Connection>,
) -> Result<(), String> {
    let Some(source) = source else {
        connection.execute(CLEAR, &[])?;
        return Ok(());
    };
    // Left by a replacement that died before its swap.
    connection.execute(DROP_INCOMING, &[])?;
    connection.execute(CREATE_INCOMING, &[])?;
    let copied = copy_into_incoming(connection, source).and_then(|()| swap_incoming(connection));
    if copied.is_err() {
        connection.execute(DROP_INCOMING, &[]).ok();
    }
    copied
}

/// Puts the copied table in the entries' place, in one write.
#[cfg(native_cache)]
fn swap_incoming(connection: &sql::Connection) -> Result<(), String> {
    let transaction = Transaction::new(connection, write_transaction())?;
    for statement in SWAP_INCOMING {
        transaction.execute(statement, &[])?;
    }
    Ok(transaction.commit()?)
}

/// Copies every entry of `source` into the table a replacement fills, one
/// write per [`COPY_BATCH_BYTES`].
#[cfg(native_cache)]
fn copy_into_incoming(
    connection: &sql::Connection,
    source: &sql::Connection,
) -> Result<(), String> {
    let mut batch: Option<(Transaction<'_>, usize)> = None;
    source.query(ENTRIES, &[], &mut |row| {
        let (transaction, bytes) = open_batch(&mut batch, connection)?;
        *bytes += copy_row(transaction, row)?;
        if let Some((transaction, _)) = batch.take_if(|(_, bytes)| *bytes >= COPY_BATCH_BYTES) {
            transaction.commit()?;
        }
        Ok::<_, String>(())
    })?;
    // A batch that failed partway is rolled back as it drops.
    match batch {
        Some((transaction, _)) => Ok(transaction.commit()?),
        None => Ok(()),
    }
}

/// The write a replacement copies into, and the bytes it copied: `batch`, or a new one on
/// `connection` when none is open.
#[cfg(native_cache)]
fn open_batch<'b, 'c>(
    batch: &'b mut Option<(Transaction<'c>, usize)>,
    connection: &'c sql::Connection,
) -> Result<&'b mut (Transaction<'c>, usize), SqlError> {
    let open = match batch.take() {
        Some(open) => open,
        None => (Transaction::new(connection, write_transaction())?, 0),
    };
    Ok(batch.insert(open))
}

/// Copies the entry `row` holds into the table a replacement fills, on `transaction`:
/// the bytes it copied.
#[cfg(native_cache)]
fn copy_row(transaction: &sql::Connection, row: &sql::Row<'_>) -> Result<usize, SqlError> {
    let namespace = row.text_at(0)?;
    let key = row.blob_at(1)?;
    let value = row.blob_at(2)?;
    transaction.execute(
        INSERT_INCOMING,
        &entry_params(namespace, key, value, Origin::Imported),
    )?;
    Ok(namespace.len() + key.len() + value.len())
}

/// The parameters an entry binds: its namespace, key, value and origin.
fn entry_params<'a>(
    namespace: &'a str,
    key: &'a [u8],
    value: &'a [u8],
    origin: Origin,
) -> [Param<'a>; 4] {
    [
        namespace.into(),
        key.into(),
        value.into(),
        origin_code(origin).into(),
    ]
}

/// One insert on `connection`: the statement arbitrates, and only a declined
/// write costs a second one, to fetch the value that won.
fn insert_on(
    connection: &sql::Connection,
    namespace: &str,
    key: &[u8],
    value: &[u8],
    origin: Origin,
) -> Result<Insertion, SqlError> {
    if connection.execute(INSERT, &entry_params(namespace, key, value, origin))? == 1 {
        return Ok(Insertion::Stored);
    }
    Ok(match select_on(connection, namespace, key)? {
        Some(value) => Insertion::Conflict(value),
        // Purged between the two statements: nothing to report as the
        // winner, and nothing stored.
        None => Insertion::Failed("the entry was removed while it was being written".to_string()),
    })
}

/// One overwrite on `connection`.
fn replace_on(
    connection: &sql::Connection,
    namespace: &str,
    key: &[u8],
    value: &[u8],
    origin: Origin,
) -> Result<Insertion, SqlError> {
    connection.execute(REPLACE, &entry_params(namespace, key, value, origin))?;
    Ok(Insertion::Stored)
}

/// The value stored under `key` in `namespace`, read on `connection`.
fn select_on(
    connection: &sql::Connection,
    namespace: &str,
    key: &[u8],
) -> Result<Option<Bytes>, SqlError> {
    first_row(connection, SELECT, &[namespace.into(), key.into()], |row| {
        row.blob_at(0)
            .map(|value| Bytes::from_elems(Vec::from(value)))
    })
}

/// Visits every entry of `namespace` on `connection`, with its origin.
fn scan_on(
    connection: &sql::Connection,
    namespace: &str,
    visit: &mut OriginVisitor<'_>,
) -> Result<(), SqlError> {
    connection.query(SCAN, &[namespace.into()], &mut |row| {
        let origin = origin_of_code(row.integer_at(2)?);
        // SQLite lends the bytes, which the borrow reborrows; Turso hands over copies, which
        // it lends.
        #[cfg_attr(sqlite_engine, expect(clippy::needless_borrow))]
        visit(&row.blob_at(0)?, &row.blob_at(1)?, origin);
        Ok::<_, SqlError>(())
    })
}

fn purge_namespace_on(connection: &sql::Connection, namespace: &str) -> Result<(), SqlError> {
    connection.execute(PURGE, &[namespace.into()]).map(drop)
}

fn purge_key_on(connection: &sql::Connection, namespace: &str, key: &[u8]) -> Result<(), SqlError> {
    connection
        .execute(PURGE_KEY, &[namespace.into(), key.into()])
        .map(drop)
}

fn purge_range_on(connection: &sql::Connection, namespaces: Range<&str>) -> Result<(), SqlError> {
    connection
        .execute(
            PURGE_RANGE,
            &[namespaces.start.into(), namespaces.end.into()],
        )
        .map(drop)
}

/// The names of every namespace of the database behind `connection`.
fn namespaces_on(connection: &sql::Connection) -> Result<Vec<String>, SqlError> {
    collect_rows(connection, NAMESPACES, &[], |row| {
        row.text_at(0).map(String::from)
    })
}

/// Every row `sql` returns on `connection`, each read with `read`.
fn collect_rows<T>(
    connection: &sql::Connection,
    sql: &str,
    params: &[Param<'_>],
    mut read: impl FnMut(&sql::Row<'_>) -> Result<T, SqlError>,
) -> Result<Vec<T>, SqlError> {
    let mut rows = Vec::new();
    connection.query(sql, params, &mut |row| {
        rows.push(read(row)?);
        Ok::<_, SqlError>(())
    })?;
    Ok(rows)
}

/// The first row `sql` returns on `connection`, read with `read`, if any.
fn first_row<T>(
    connection: &sql::Connection,
    sql: &str,
    params: &[Param<'_>],
    read: impl FnMut(&sql::Row<'_>) -> Result<T, SqlError>,
) -> Result<Option<T>, SqlError> {
    Ok(collect_rows(connection, sql, params, read)?
        .into_iter()
        .next())
}

/// A namespace of the database at `location`, as messages name it.
pub fn describe(location: &str, namespace: &str) -> String {
    format!("{} {location} ({namespace})", sql::ENGINE)
}

/// The active environment's database.
///
/// Natively a database that isn't open yet is opened here, blocking on the
/// file system. The browser can't block on its files' promises: there the
/// database must have been opened ahead ([`open_ahead`]), and a keeper that
/// finds it closed is told so, and falls back to memory.
///
/// # Errors
///
/// When the database can't be opened, or, in the browser, was not opened ahead.
pub fn database() -> DatabaseResult {
    let location = location()?;
    if let Some(DatabaseState::Ready(database)) = DATABASES.lock().get(&location) {
        return Ok(database.clone());
    }

    #[cfg(native_cache)]
    {
        crate::future::block_on(database_at_location(&location))
    }

    #[cfg(browser_cache)]
    {
        Err(format!(
            "the database of environment '{}' is not open; await `environment::open()` \
             before the first use of its caches",
            crate::environment::active()
        ))
    }
}

/// Opens the active environment's database, from a place that can await.
///
/// # Errors
///
/// When the database can't be opened.
pub async fn open_ahead() -> Result<(), String> {
    database_at_location(&location()?).await.map(drop)
}

/// The database at `location`, shared by every caller: opened here when no other opener is
/// at work on it, awaited from the one at work otherwise.
///
/// The location is registered and its opener made in the same poll, so no cancellation
/// leaves the registry claiming an opener that does not exist.
async fn database_at_location(location: &str) -> DatabaseResult {
    match register_location(location) {
        Registration::Ready(database) => Ok(database),
        Registration::Waiting(receiver) => receiver
            .recv()
            .await
            .map_err(|error| format!("database initialization was cancelled: {error}"))?,
        Registration::Opening => Opener::at_location(location).open().await,
    }
}

/// Where `location` stands in the registry, registered as `Opening` when nobody is at work
/// on it.
fn register_location(location: &str) -> Registration {
    let mut databases = DATABASES.lock();
    match databases.get_mut(location) {
        Some(DatabaseState::Ready(database)) => Registration::Ready(database.clone()),
        Some(DatabaseState::Opening(waiters)) => Registration::Waiting(waiter_of(waiters)),
        None => register_opening(&mut databases, location),
    }
}

/// The registry's `Opening` entry for one location, which opens the database there and
/// settles the entry when it is dropped: replaced by `Ready` when the result is `cached`,
/// removed otherwise, and every waiter handed the outcome either way. Dropped halfway, by
/// a timeout or a panic, it still settles the registry and tells the waiters.
struct Opener<'a> {
    location: &'a str,
    result: DatabaseResult,
    cached: bool,
}

impl<'a> Opener<'a> {
    /// The opener of the database at `location`, which this caller registered as opening.
    pub fn at_location(location: &'a str) -> Self {
        Self {
            location,
            result: Err("database initialization was cancelled".to_string()),
            cached: false,
        }
    }

    /// Opens the database writable, or read-only when it can't be written, and settles the
    /// registry with the result.
    pub async fn open(mut self) -> DatabaseResult {
        let writable = match open_database_at(self.location).await {
            Ok(database) => migrate(&database).map(|()| database),
            Err(err) => Err(err),
        };
        self.cached = writable.is_ok();
        self.result = match writable {
            Ok(database) => Ok(Arc::new(database)),
            // A lock another process holds is not a read-only location. Report
            // it and cache nothing, so the next open tries the writable path
            // again rather than serving a read-only file for the rest of the
            // process.
            Err(err @ SqlError::Busy(_)) => Err(error(err)),
            // Served but not cached, so a later open tries the writable path
            // again once the file can be written.
            #[cfg(native_cache)]
            Err(err) => read_only_after(self.location, &err).await,
            #[cfg(not(native_cache))]
            Err(err) => Err(error(err)),
        };
        self.result.clone()
    }
}

impl Drop for Opener<'_> {
    fn drop(&mut self) {
        let waiters = {
            let mut databases = DATABASES.lock();
            let waiters = match databases.remove(self.location) {
                Some(DatabaseState::Opening(waiters)) => waiters,
                _ => Vec::new(),
            };
            if let Ok(database) = &self.result
                && self.cached
            {
                databases.insert(
                    self.location.to_string(),
                    DatabaseState::Ready(database.clone()),
                );
            }
            waiters
        };

        for waiter in waiters {
            let _ = waiter.try_send(self.result.clone());
        }
    }
}

/// Where one location stands for a caller of [`database_at_location`].
enum Registration {
    /// Open.
    Ready(Arc<sql::Database>),
    /// Being opened by another caller, whose result arrives here.
    Waiting(crate::future::channel::Receiver<DatabaseResult>),
    /// Registered as opening, by this caller.
    Opening,
}

/// `location` registered in `databases` as opening, by this caller.
fn register_opening(
    databases: &mut HashMap<String, DatabaseState>,
    location: &str,
) -> Registration {
    databases.insert(location.to_string(), DatabaseState::Opening(Vec::new()));
    Registration::Opening
}

/// A receiver of the result an opener at work hands `waiters`, registered among them.
fn waiter_of(
    waiters: &mut Vec<crate::future::channel::Sender<DatabaseResult>>,
) -> crate::future::channel::Receiver<DatabaseResult> {
    let (sender, receiver) = crate::future::channel::bounded(1);
    waiters.push(sender);
    receiver
}

/// The database at `location` read-only, after a writable open failed with `err`.
#[cfg(native_cache)]
async fn read_only_after(location: &str, err: &SqlError) -> DatabaseResult {
    log::debug!("cubecl cache: {location} is not writable ({err}); opening read-only");
    open_read_only_at(location).await.map(Arc::new)
}

/// Opens `location` writable, shared with every other process using it.
#[cfg(native_cache)]
async fn open_database_at(location: &str) -> Result<sql::Database, SqlError> {
    if let Some(parent) = std::path::Path::new(location).parent() {
        std::fs::create_dir_all(parent).map_err(|error| {
            SqlError::Io(format!(
                "creating the cache directory {}: {error}",
                parent.display()
            ))
        })?;
    }
    sql::Database::open(location, Opening::Shared).await
}

#[cfg(browser_cache)]
async fn open_database_at(location: &str) -> Result<sql::Database, SqlError> {
    sql::Database::open(location, Opening::Shared).await
}

/// A database nobody may write, served as it is: a cache root in a container
/// image layer, a Nix store path, a mounted bundle.
///
/// Only a file already at this build's schema qualifies. Anything else would
/// need the rebuild [`migrate`] performs, which needs a writable file; the
/// caller falls back to memory instead.
#[cfg(native_cache)]
async fn open_read_only_at(location: &str) -> Result<sql::Database, String> {
    let database = sql::Database::open(location, Opening::ReadOnly)
        .await
        .map_err(error)?;
    let connection = connect(&database).map_err(error)?;

    let found = schema_of(&connection).map_err(error)?;
    match is_current_schema(found.as_deref()) {
        true => Ok(database),
        false => Err(format!(
            "read-only database at {location} has schema {found:?}, expected {SCHEMA_VERSION}"
        )),
    }
}

/// A database file opened with `access`, outside the registry.
#[cfg(native_cache)]
async fn open_at_path(location: &str, access: Access) -> Result<sql::Database, String> {
    match access {
        Access::ReadOnly => open_read_only_at(location).await,
        Access::ReadWrite => open_migrated_at(location).await,
    }
}

/// The database at `location`, writable and brought to this build's schema.
#[cfg(native_cache)]
async fn open_migrated_at(location: &str) -> Result<sql::Database, String> {
    let database = open_database_at(location).await.map_err(error)?;
    migrate(&database).map_err(error)?;
    Ok(database)
}

/// Whether `a` and `b` name the same file, compared as written when either
/// does not exist yet.
#[cfg(native_cache)]
pub fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Whether the registry holds the file at `path`: an environment's database this
/// process has open.
#[cfg(native_cache)]
fn is_registered_file(path: &str) -> bool {
    let path = std::path::Path::new(path);
    DATABASES
        .lock()
        .keys()
        .any(|opened| same_file(std::path::Path::new(opened), path))
}

#[cfg(native_cache)]
fn location() -> Result<String, String> {
    crate::environment::path()
        .to_str()
        .map(ToString::to_string)
        .ok_or_else(|| "cache path is not valid UTF-8".to_string())
}

#[cfg(browser_cache)]
fn location() -> Result<String, String> {
    Ok(format!("cubecl-{}.db", crate::environment::active()))
}

/// When a write takes the writer. Natively up front (`IMMEDIATE`), so two processes
/// opening one file wait on each other rather than fail halfway through. The browser is
/// one tab per environment with nothing to wait for, and could not take it up front
/// anyway: an immediate transaction opens the engine's temp database, whose clock has no
/// implementation on wasm.
pub fn write_transaction() -> TransactionStart {
    #[cfg(browser_cache)]
    {
        TransactionStart::Deferred
    }
    #[cfg(not(browser_cache))]
    {
        TransactionStart::Immediate
    }
}

/// Brings the file to [`SCHEMA_VERSION`], dropping the entries of any other.
///
/// The table is dropped rather than emptied: a schema change can rename or
/// retype a column, and keeping the old table would make every later statement
/// fail instead of costing one cold start. The version is read and the schema
/// rebuilt under one write lock, so two processes opening the same file at
/// once rebuild it once: the second waits, then reads the version the first
/// wrote.
///
/// # Errors
///
/// The engine refused a statement, in its words.
pub fn migrate(database: &sql::Database) -> Result<(), SqlError> {
    let connection = connect(database)?;
    connection.execute(CREATE_META, &[])?;

    let transaction = Transaction::new(&connection, write_transaction())?;

    let found = schema_of(&transaction)?;
    if !is_current_schema(found.as_deref()) {
        rebuild(&transaction, found.as_deref(), &SCHEMA_VERSION.to_string())?;
    }

    transaction.execute(CREATE_ENTRIES, &[])?;
    transaction.commit()
}

/// The schema version the file behind `connection` records, `None` when it records none.
fn schema_of(connection: &sql::Connection) -> Result<Option<String>, SqlError> {
    meta_get(connection, SCHEMA_VERSION_KEY)
}

/// Whether `found` is this build's schema version.
fn is_current_schema(found: Option<&str>) -> bool {
    found.is_some_and(|found| found == SCHEMA_VERSION.to_string())
}

/// Drops the entries table of the schema `found`, if any, and records `expected`.
fn rebuild(
    connection: &sql::Connection,
    found: Option<&str>,
    expected: &str,
) -> Result<(), SqlError> {
    match found {
        Some(found) => log::warn!(
            "cubecl cache: database schema {found} is not {expected}, discarding cached entries"
        ),
        // No version at all: the file predates the `meta` table, so
        // whatever entries it holds cannot be trusted either.
        None => log::debug!("cubecl cache: initializing database schema {expected}"),
    }
    connection.execute(DROP_ENTRIES, &[])?;
    meta_set(connection, SCHEMA_VERSION_KEY, expected)
}

/// Reads a `meta` row, or `None` when the key is absent.
///
/// This module owns the table, so everything that touches it goes through
/// here: the schema version, and a bundle's manifest.
///
/// # Errors
///
/// The engine refused the read, in its words.
pub fn meta_get(connection: &sql::Connection, key: &str) -> Result<Option<String>, SqlError> {
    first_row(connection, META_GET, &[key.into()], |row| {
        row.text_at(0).map(String::from)
    })
}

/// Writes a `meta` row, replacing the key's previous value.
///
/// # Errors
///
/// The engine refused the write, in its words.
pub fn meta_set(connection: &sql::Connection, key: &str, value: &str) -> Result<(), SqlError> {
    connection
        .execute(META_SET, &[key.into(), value.into()])
        .map(drop)
}

/// Entry count and total size per namespace of the active environment's
/// database. Empty when the database isn't open.
///
/// # Errors
///
/// The database opened and refused the count, in its words.
pub fn summary() -> Result<Vec<NamespaceSummary>, String> {
    Database::open_active().map_or_else(|| Ok(Vec::new()), |database| database.summary())
}

/// Deletes each namespace in `namespaces` from the active environment's database. Nothing when
/// the database isn't open.
pub fn purge_range(namespaces: Range<&str>) {
    if let Some(database) = Database::open_active() {
        database.purge_range(namespaces);
    }
}

/// Entry count and total size per namespace of the database behind
/// `connection`.
///
/// # Errors
///
/// The engine refused the count, in its words.
pub fn summarize(connection: &sql::Connection) -> Result<Vec<NamespaceSummary>, SqlError> {
    collect_rows(connection, SUMMARY, &[], |row| {
        Ok(NamespaceSummary {
            namespace: String::from(row.text_at(0)?),
            entry_count: row.integer_at(1)? as u64,
            bytes: row.integer_at(2)? as u64,
        })
    })
}

/// Restarts the log of the database behind `connection`, at `location`,
/// after a write that filled it: the frames it wrote are folded into the
/// file and the log is truncated, rather than kept at its largest size until
/// a later checkpoint.
///
/// Best-effort: a reader holding the log keeps it from restarting, which is
/// logged.
#[cfg(native_cache)]
fn restart_log(connection: &sql::Connection, location: &str) {
    match connection.checkpoint() {
        Ok(true) => {}
        Ok(false) => log::debug!("cubecl cache: the log of {location} is in use; not restarted"),
        Err(err) => log::warn!("cubecl cache: unable to restart the log of {location}: {err}"),
    }
}

/// The two header bytes that say which journal mode wrote the file, and the
/// legacy value: a rollback journal, which is what a reader expects of a file
/// with no `-wal` beside it.
#[cfg(native_cache)]
const JOURNAL_MODE_BYTES: core::ops::Range<u64> = 18..20;
#[cfg(native_cache)]
const LEGACY_JOURNAL: [u8; 2] = [1, 1];

/// Whether the file at `path` has a rollback-journal header.
#[cfg(native_cache)]
fn is_standalone_file(path: &str) -> bool {
    use std::io::{Read, Seek, SeekFrom};

    let mut header = [0u8; 2];
    std::fs::File::open(path)
        .and_then(|mut file| {
            file.seek(SeekFrom::Start(JOURNAL_MODE_BYTES.start))?;
            file.read_exact(&mut header)
        })
        .is_ok_and(|()| header == LEGACY_JOURNAL)
}

/// Switches the database behind `connection` to a rollback journal, which
/// folds its log into the file and removes it, then closes the connection, so
/// that the file at `path` stands on its own and opens from a directory
/// nobody may write.
///
/// A file in WAL mode keeps saying so in its header after its last
/// connection closes, and `SQLite` then insists on building the `-shm` that
/// WAL recovery needs beside it: in a directory it may not write, the open
/// fails with "attempt to write a readonly database", which is exactly where
/// a shipped bundle lives.
///
/// # Assumptions
///
/// - Nothing else in the process holds the file open, or the journal mode can't change.
///
/// # Errors
///
/// When the journal mode does not change.
#[cfg(native_cache)]
pub fn make_standalone(connection: sql::Connection, path: &std::path::Path) -> Result<(), String> {
    let mut mode = String::new();
    connection
        .pragma("journal_mode = DELETE", &mut |row| {
            mode = row.text_at(0).map(String::from).unwrap_or_default();
        })
        .map_err(error)?;
    if !mode.eq_ignore_ascii_case("delete") {
        return Err(format!(
            "{} stayed in journal mode {mode:?}; another connection may hold it",
            path.display()
        ));
    }
    drop(connection);
    Ok(())
}

/// How long a statement waits on a lock another process holds before it
/// reports [`Insertion::Failed`]. Several processes sharing a cache root is
/// routine; the wait is yield-based, so it costs the browser nothing it
/// can't afford.
const BUSY_TIMEOUT: core::time::Duration = core::time::Duration::from_secs(5);

/// A connection to `database`, with the busy timeout and `synchronous` set.
///
/// `synchronous` is per-connection and both engines default it to `FULL`,
/// which fsyncs on every commit. `NORMAL` may lose the last commits on a
/// power cut, which for a cache costs a recompute. It is set on read-only
/// connections too, where it is a no-op, so that every connection this module
/// hands out is configured alike.
///
/// # Errors
///
/// The engine refused the connection or a setting, in its words.
pub fn connect(database: &sql::Database) -> Result<sql::Connection, SqlError> {
    let connection = database.connect()?;
    connection.busy_timeout(BUSY_TIMEOUT)?;
    connection.pragma("synchronous = NORMAL", &mut |_| {})?;
    Ok(connection)
}

fn origin_code(origin: Origin) -> i64 {
    match origin {
        Origin::Local => 0,
        Origin::Imported => 1,
    }
}

/// The inverse of [`origin_code`]. Only a local entry is `0`; anything else
/// was written by an import, the one other writer of the column.
fn origin_of_code(code: i64) -> Origin {
    match code {
        0 => Origin::Local,
        _ => Origin::Imported,
    }
}

fn error(error: SqlError) -> String {
    error.to_string()
}

/// What failed in `location` for `error`, why, and what to do.
fn explain(error: &SqlError, location: &str) -> String {
    let directory = std::path::Path::new(location)
        .parent()
        .map_or_else(|| location.to_string(), |dir| dir.display().to_string());
    match error {
        SqlError::Busy(_) => format!(
            "{error}: another connection to {location}, of this process or another, held it \
             past the {BUSY_TIMEOUT:?} busy timeout. It succeeds once that one finishes; if \
             none is running, moving {directory} aside with no process using it starts \
             afresh"
        ),
        SqlError::Corrupt(_) | SqlError::NotADatabase(_) => format!(
            "{error}: {location} is not a readable database. Moving {directory} aside with no \
             process using it starts afresh, rebuilding what it held"
        ),
        SqlError::Full(_) | SqlError::Io(_) => format!(
            "{error}: the disk under {location} refused it. Free space there, or check the \
             disk"
        ),
        SqlError::ReadOnly(_) => format!("{error}: {location} is open read-only"),
        SqlError::Other(_) => format!("{error} ({location})"),
    }
}

#[cfg(all(test, native_cache, not(miri)))]
mod medium_tests;

#[cfg(test)]
mod tests {
    use super::*;

    const LOCATION: &str = "/cache/building.db";

    #[test]
    fn a_damaged_file_is_explained_as_one_to_move_aside() {
        let explained = explain(&SqlError::Corrupt("malformed".to_string()), LOCATION);
        assert!(explained.contains("not a readable database"), "{explained}");
    }

    #[test]
    fn a_held_lock_is_explained_with_the_wait_and_the_way_out() {
        let explained = explain(&SqlError::Busy("database is locked".to_string()), LOCATION);
        assert!(explained.contains("busy timeout"), "{explained}");
    }

    #[test]
    fn a_full_disk_is_explained_as_one_to_free() {
        let explained = explain(&SqlError::Full("full".to_string()), LOCATION);
        assert!(explained.contains("Free space"), "{explained}");
    }

    #[test]
    fn a_read_only_file_is_explained_as_one() {
        let explained = explain(&SqlError::ReadOnly("readonly".to_string()), LOCATION);
        assert!(explained.contains("open read-only"), "{explained}");
    }

    #[test]
    fn any_other_refusal_is_explained_in_its_own_words() {
        let explained = explain(&SqlError::Other("no such table".to_string()), LOCATION);
        assert_eq!(explained, "no such table (/cache/building.db)");
    }
}
