use super::*;
use crate::future::block_on;
use crate::persistence::{DatabaseEntryKeeper, EntryKeeper, Namespace};
use alloc::vec;

/// The tables a database file holds, by name.
fn tables(location: &str) -> Vec<String> {
    let database = block_on(open_database_at(location)).unwrap();
    let connection = connect(&database).unwrap();
    collect_rows(
        &connection,
        "SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name",
        &[],
        |row| row.text_at(0).map(String::from),
    )
    .unwrap()
}

/// The database file of the active environment, as a keeper locates it.
fn active_location(root: &std::path::Path) -> String {
    crate::environment::set_root(root);
    location().unwrap()
}

/// The keeper of `namespace` in the active environment's database.
fn keeper(namespace: &str) -> DatabaseEntryKeeper {
    DatabaseEntryKeeper::open(&Namespace::from(namespace)).unwrap()
}

/// A database at `path` holding one local and one imported entry of `kernels`, left
/// standalone.
fn standalone_with_two_entries(path: &std::path::Path) {
    let written = Database::open_at(path, Access::ReadWrite).unwrap();
    written.insert("kernels", b"local", b"1", Origin::Local);
    written.insert("kernels", b"imported", b"22", Origin::Imported);
    written.into_standalone().unwrap();
}

/// A database written by another schema must be rebuilt, not misread.
///
/// The table is dropped rather than emptied, so a schema that renamed or
/// retyped a column still recovers. Emptying it would leave the old
/// columns in place and make every later statement fail forever.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn an_incompatible_schema_is_rebuilt() {
    let dir = tempfile::tempdir().unwrap();
    let location = active_location(dir.path());

    {
        let database = block_on(open_database_at(&location)).unwrap();
        let connection = connect(&database).unwrap();
        connection.execute(CREATE_META, &[]).unwrap();
        meta_set(&connection, SCHEMA_VERSION_KEY, "999").unwrap();
        connection
            .execute(
                "CREATE TABLE entries (store TEXT NOT NULL, key BLOB NOT NULL, \
                 value BLOB NOT NULL, PRIMARY KEY (store, key))",
                &[],
            )
            .unwrap();
        connection
            .execute("INSERT INTO entries VALUES ('old', X'01', X'02')", &[])
            .unwrap();
    }

    let keeper = keeper("old");
    assert_eq!(keeper.get(b"\x01"), None, "stale rows are gone");
    // The rebuilt table must be usable, which an emptied one would not be.
    assert_eq!(
        keeper.keep(b"key", Bytes::from_bytes_vec(vec![1]), Origin::Local),
        Insertion::Stored,
        "the rebuilt table accepts the current column layout"
    );
    assert_eq!(tables(&location), vec!["entries", "meta"]);
    let database = block_on(open_database_at(&location)).unwrap();
    let connection = connect(&database).unwrap();
    assert_eq!(
        meta_get(&connection, SCHEMA_VERSION_KEY).unwrap(),
        Some(SCHEMA_VERSION.to_string())
    );
}

/// A count the database refuses is an error, never an empty count: an
/// environment's summary must not read a broken file as an empty one.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_count_the_database_refuses_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let database = Database::open_at(&dir.path().join("broken.db"), Access::ReadWrite).unwrap();
    database
        .with_connection(|connection| connection.execute("DROP TABLE entries", &[]))
        .unwrap();

    assert!(database.summary().is_err());
}

/// A statement the batch fails stops it, and counts the whole batch failed.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_failed_statement_counts_the_batch_failed() {
    let dir = tempfile::tempdir().unwrap();
    let database = Database::open_at(&dir.path().join("broken.db"), Access::ReadWrite).unwrap();
    database
        .with_connection(|connection| connection.execute("DROP TABLE entries", &[]))
        .unwrap();
    let entry = || (Bytes::from_elems(vec![1u8]), Bytes::from_elems(vec![2u8]));
    let mut entries = [entry(), entry(), entry()].into_iter();

    let summary = database.insert_many("kernels", &mut entries, Origin::Local);

    assert_eq!(
        summary,
        InsertSummary {
            failed_count: 3,
            ..InsertSummary::default()
        }
    );
}

/// A commit the engine refuses fails the batch: nothing the transaction stored is durable,
/// so it counts failed, while a conflict stays a conflict.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_refused_commit_counts_what_it_stored_failed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("read-elsewhere.db");
    let database = Database::open_at(&path, Access::ReadWrite).unwrap();
    // Under a rollback journal a commit waits for every reader to finish, where under a log
    // it waits for none; with no timeout, it fails as soon as one is reading.
    let mut journal = String::new();
    database.with_connection(|connection| {
        connection
            .pragma("journal_mode = DELETE", &mut |row| {
                journal = row.text_at(0).unwrap().to_string();
            })
            .unwrap();
        connection.busy_timeout(core::time::Duration::ZERO).unwrap();
    });
    assert_eq!(journal, "delete", "the file should keep a rollback journal");
    database.insert("kernels", &[1], &[1], Origin::Local);
    let reader = ::rusqlite::Connection::open(&path).unwrap();
    reader.execute_batch("BEGIN").unwrap();
    reader
        .query_row("SELECT count(*) FROM entries", [], |_| Ok(()))
        .unwrap();
    let entry = |key: u8| (Bytes::from_elems(vec![key]), Bytes::from_elems(vec![2u8]));
    let mut entries = [entry(1), entry(2)].into_iter();

    let summary = database.insert_many("kernels", &mut entries, Origin::Local);

    assert_eq!(
        summary,
        InsertSummary {
            stored_count: 0,
            conflict_count: 1,
            failed_count: 1,
        }
    );
}

/// A file opened at its path, whichever environment is active, holds what
/// was written to it with where each entry came from.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_database_opened_at_its_path_keeps_each_origin() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("elsewhere.db");
    standalone_with_two_entries(&path);

    let read = Database::open_at(&path, Access::ReadOnly).unwrap();
    let mut entries = Vec::new();
    read.scan_with_origin("kernels", &mut |key, _, origin| {
        entries.push((key.to_vec(), origin));
    });
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        entries,
        vec![
            (b"imported".to_vec(), Origin::Imported),
            (b"local".to_vec(), Origin::Local),
        ]
    );
}

#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_summary_counts_each_namespace() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("elsewhere.db");
    standalone_with_two_entries(&path);

    let read = Database::open_at(&path, Access::ReadOnly).unwrap();
    assert_eq!(
        read.summary().unwrap(),
        vec![NamespaceSummary {
            namespace: "kernels".to_string(),
            entry_count: 2,
            bytes: 16,
        }]
    );
}

#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_written_file_is_not_standalone() {
    let dir = tempfile::tempdir().unwrap();
    let written = Database::open_at(&dir.path().join("written.db"), Access::ReadWrite).unwrap();
    written.insert("kernels", b"key", b"1", Origin::Local);
    assert!(!written.is_standalone());
}

/// Reading a file leaves it as it was: a standalone file read is still standalone.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_standalone_file_read_stays_standalone() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("standalone.db");
    standalone_with_two_entries(&path);

    let read = Database::open_at(&path, Access::ReadOnly).unwrap();
    assert_eq!(
        read.get("kernels", b"local"),
        Some(Bytes::from_bytes_vec(vec![b'1']))
    );
    drop(read);
    assert!(
        Database::open_at(&path, Access::ReadOnly)
            .unwrap()
            .is_standalone()
    );
}

#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_missing_file_opened_read_only_is_refused_and_not_created() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.db");
    assert!(Database::open_at(&missing, Access::ReadOnly).is_err());
    assert!(!missing.exists());
}

/// A read-only open never rebuilds what it reads, so it refuses a file of another schema.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_read_only_open_refuses_another_schema() {
    let dir = tempfile::tempdir().unwrap();
    let other_schema = dir.path().join("other-schema.db");
    {
        let database = block_on(open_database_at(other_schema.to_str().unwrap())).unwrap();
        let connection = connect(&database).unwrap();
        connection.execute(CREATE_META, &[]).unwrap();
        meta_set(&connection, SCHEMA_VERSION_KEY, "999").unwrap();
    }
    assert!(Database::open_at(&other_schema, Access::ReadOnly).is_err());
}

/// A read-only open refuses a file that is no environment, and creates nothing in it.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_read_only_open_refuses_a_foreign_file() {
    let dir = tempfile::tempdir().unwrap();
    let foreign = dir.path().join("foreign.db");
    {
        let database = block_on(open_database_at(foreign.to_str().unwrap())).unwrap();
        let connection = connect(&database).unwrap();
        connection
            .execute("CREATE TABLE notes (body TEXT)", &[])
            .unwrap();
    }
    assert!(Database::open_at(&foreign, Access::ReadOnly).is_err());
    assert_eq!(tables(foreign.to_str().unwrap()), vec!["notes"]);
}

/// A read-only handle on the active environment's file leaves its keepers able to write:
/// each handle is a connection of its own.
#[test_log::test]
#[cfg_attr(miri, ignore)]
#[serial_test::serial]
fn a_read_only_handle_leaves_the_active_environment_writable() {
    let dir = tempfile::tempdir().unwrap();
    let path = std::path::PathBuf::from(active_location(dir.path()));
    drop(Database::open_at(&path, Access::ReadWrite).unwrap());

    let _read = Database::open_at(&path, Access::ReadOnly).unwrap();
    assert_eq!(
        keeper("kernels").keep(
            b"while-read",
            Bytes::from_bytes_vec(b"1".to_vec()),
            Origin::Local
        ),
        Insertion::Stored
    );
}

/// A read-only handle promised never to write its file.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_read_only_handle_is_not_made_standalone() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("elsewhere.db");
    drop(Database::open_at(&path, Access::ReadWrite).unwrap());
    let read = Database::open_at(&path, Access::ReadOnly).unwrap();
    assert!(read.into_standalone().is_err());
}

/// An environment's database stays open behind its keepers, which would write the WAL
/// header back.
#[test_log::test]
#[cfg_attr(miri, ignore)]
#[serial_test::serial]
fn an_open_environments_file_is_not_made_standalone() {
    let dir = tempfile::tempdir().unwrap();
    let active = std::path::PathBuf::from(active_location(dir.path()));
    let _keeper = keeper("kernels");
    let written = Database::open_at(&active, Access::ReadWrite).unwrap();
    assert!(written.into_standalone().is_err());
}

/// A standalone file is still an environment: opened writable it takes writes.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_standalone_file_reopened_writable_takes_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("standalone.db");
    standalone_with_two_entries(&path);

    let reopened = Database::open_at(&path, Access::ReadWrite).unwrap();
    assert_eq!(
        reopened.insert("kernels", b"second", b"2", Origin::Local),
        Insertion::Stored
    );
}

/// Opening a standalone file writable puts it back in WAL mode.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_standalone_file_reopened_writable_is_no_longer_standalone() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("standalone.db");
    standalone_with_two_entries(&path);

    let reopened = Database::open_at(&path, Access::ReadWrite).unwrap();
    assert!(!reopened.is_standalone());
}

/// An opener dropped before it finished — a timeout, a panic — must
/// settle the registry: the location is free to open again, and whoever
/// was waiting on it is told rather than left waiting forever.
#[test_log::test]
#[serial_test::serial]
fn a_cancelled_open_releases_the_location() {
    let location = "cancelled.db";
    let (sender, receiver) = crate::future::channel::bounded(1);
    DATABASES
        .lock()
        .insert(location.to_string(), DatabaseState::Opening(vec![sender]));

    drop(Opener {
        location,
        result: Err("database initialization was cancelled".to_string()),
        cached: false,
    });

    assert!(!DATABASES.lock().contains_key(location));
    assert!(block_on(receiver.recv()).unwrap().is_err());
}

/// The version is written once and survives reopening; entries do too,
/// because a file already at this version is not rebuilt.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_current_file_keeps_its_entries() {
    let dir = tempfile::tempdir().unwrap();
    let location = active_location(dir.path());
    keeper("kept").keep(b"key", Bytes::from_bytes_vec(vec![7]), Origin::Local);

    // The registry hands the same database back; go around it to make
    // `migrate` run again on the file as it is on disk.
    let database = block_on(open_database_at(&location)).unwrap();
    migrate(&database).unwrap();

    assert_eq!(
        keeper("kept").get(b"key"),
        Some(Bytes::from_bytes_vec(vec![7]))
    );
}

/// Two independent connections to one file, which is what two processes
/// sharing a cache root come down to. Exactly one insert may win, and the
/// loser must be told which value is actually stored.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn concurrent_connections_agree_on_the_winner() {
    let dir = tempfile::tempdir().unwrap();
    active_location(dir.path());
    let first = keeper("namespace");
    let second = keeper("namespace");
    let bytes = |value: &[u8]| Bytes::from_bytes_vec(value.to_vec());
    first.keep(b"key", bytes(b"first"), Origin::Local);

    assert_eq!(
        second.keep(b"key", bytes(b"second"), Origin::Local),
        Insertion::Conflict(bytes(b"first"))
    );
}

#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_range_purge_takes_its_start_and_stops_before_its_end() {
    let dir = tempfile::tempdir().unwrap();
    let database = Database::open_at(&dir.path().join("range.db"), Access::ReadWrite).unwrap();
    for namespace in ["a/x", "b/", "b/y", "b0", "c/z"] {
        database.insert(namespace, b"key", b"value", Origin::Local);
    }

    database.purge_range("b/".."b0");

    assert_eq!(
        database.namespaces(),
        vec!["a/x".to_string(), "b0".to_string(), "c/z".to_string()]
    );
}

/// A replacement leaves the log it filled truncated, rather than at the
/// size the copy grew it to.
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_replacement_leaves_its_log_restarted() {
    let dir = tempfile::tempdir().unwrap();
    let source = Database::open_at(&dir.path().join("saved.db"), Access::ReadWrite).unwrap();
    let value = Bytes::from_bytes_vec(vec![7u8; 64 * 1024]);
    let mut entries = (0..40u32 * 16).map(|index| {
        (
            Bytes::from_bytes_vec(index.to_le_bytes().to_vec()),
            value.clone(),
        )
    });
    source.insert_many("kernels", &mut entries, Origin::Local);

    let path = dir.path().join("building.db");
    let target = Database::open_at(&path, Access::ReadWrite).unwrap();
    target.replace_with(Some(&source)).unwrap();

    let mut log = std::ffi::OsString::from(&path);
    log.push("-wal");
    assert_eq!(std::fs::metadata(&log).map_or(0, |log| log.len()), 0);
}

#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_replacement_copies_every_entry() {
    let dir = tempfile::tempdir().unwrap();
    let source = Database::open_at(&dir.path().join("saved.db"), Access::ReadWrite).unwrap();
    source.insert("kernels", b"key", b"1", Origin::Local);
    let target = Database::open_at(&dir.path().join("building.db"), Access::ReadWrite).unwrap();

    target.replace_with(Some(&source)).unwrap();

    assert_eq!(
        target.get("kernels", b"key"),
        Some(Bytes::from_elems(vec![b'1']))
    );
}

/// Replacing a database with itself would lock its connection twice.
#[test_log::test]
#[cfg_attr(miri, ignore)]
#[should_panic(expected = "another one's entries")]
fn a_replacement_with_itself_panics() {
    let dir = tempfile::tempdir().unwrap();
    let database = Database::open_at(&dir.path().join("self.db"), Access::ReadWrite).unwrap();
    let _ = database.replace_with(Some(&database));
}

/// A write another connection's lock keeps out fails naming the file, the lock and what to
/// do, rather than the engine's bare "database is locked".
#[test_log::test]
#[cfg_attr(miri, ignore)]
fn a_locked_write_names_the_file_the_cause_and_the_fix() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("building.db");
    let writer = Database::open_at(&path, Access::ReadWrite).unwrap();
    let holder = Database::open_at(&path, Access::ReadWrite).unwrap();
    holder.with_connection(|connection| {
        connection.execute("BEGIN IMMEDIATE", &[]).unwrap();
    });

    let Insertion::Failed(reason) = writer.insert("kernels", b"key", b"1", Origin::Local) else {
        panic!("the write should fail while another connection holds the lock");
    };
    for named in ["building.db", "(kernels)", "busy timeout", "moving"] {
        assert!(reason.contains(named), "{reason}");
    }
    holder.with_connection(|connection| connection.execute("ROLLBACK", &[]).unwrap());
}
