use alloc::string::{String, ToString};
use alloc::sync::Arc;

use super::database::describe;
use super::{Access, Database, EntryKeeper, InsertSummary, Insertion, Namespace, Origin};
use crate::bytes::Bytes;

/// One namespace of an environment's database file.
pub struct DatabaseEntryKeeper {
    database: Arc<Database>,
    namespace: String,
}

impl DatabaseEntryKeeper {
    /// The keeper of `namespace` in the active environment's database.
    ///
    /// # Errors
    ///
    /// When the active environment's database can't be opened.
    pub fn open(namespace: &Namespace) -> Result<Self, String> {
        Ok(Self::new(
            Arc::new(Database::try_open_active(Access::ReadWrite)?),
            namespace.as_str().to_string(),
        ))
    }

    /// The keeper of `namespace` in `database`, whichever file it was opened on: a saved
    /// environment's namespace, filled by a merge.
    pub fn new(database: Arc<Database>, namespace: String) -> Self {
        Self {
            database,
            namespace,
        }
    }
}

impl EntryKeeper for DatabaseEntryKeeper {
    fn get(&self, key: &[u8]) -> Option<Bytes> {
        self.database.get(&self.namespace, key)
    }

    fn keep(&self, key: &[u8], value: Bytes, origin: Origin) -> Insertion {
        self.database.insert(&self.namespace, key, &value, origin)
    }

    fn replace(&self, key: &[u8], value: Bytes, origin: Origin) -> Insertion {
        self.database.replace(&self.namespace, key, &value, origin)
    }

    fn keep_many(
        &self,
        entries: &mut dyn Iterator<Item = (Bytes, Bytes)>,
        origin: Origin,
    ) -> InsertSummary {
        self.database.insert_many(&self.namespace, entries, origin)
    }

    fn scan(&self, visit: &mut dyn FnMut(&[u8], &[u8])) {
        self.database.scan(&self.namespace, visit);
    }

    fn purge(&self) {
        self.database.purge_namespace(&self.namespace);
    }

    fn purge_key(&self, key: &[u8]) {
        self.database.purge_key(&self.namespace, key);
    }

    fn describe(&self) -> String {
        describe(self.database.location(), &self.namespace)
    }
}

impl core::fmt::Debug for DatabaseEntryKeeper {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("DatabaseEntryKeeper")
            .field("namespace", &self.namespace)
            .field("location", &self.database.location())
            .finish()
    }
}
