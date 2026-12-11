use alloc::string::ToString;

use super::super::SqlError;

/// One row a query returned, read for the visit it was handed to.
pub struct Row<'r>(&'r ::rusqlite::Row<'r>);

impl<'r> Row<'r> {
    /// The engine's row, wrapped.
    pub fn from_engine(row: &'r ::rusqlite::Row<'r>) -> Self {
        Self(row)
    }

    /// The text of column `index`, lent by the engine for the visit.
    ///
    /// # Errors
    ///
    /// The column holds no text.
    pub fn text_at(&self, index: usize) -> Result<&'r str, SqlError> {
        text_of(self.0, index)
    }

    /// The bytes of column `index`, lent by the engine for the visit.
    ///
    /// # Errors
    ///
    /// The column holds no bytes.
    pub fn blob_at(&self, index: usize) -> Result<&'r [u8], SqlError> {
        blob_of(self.0, index)
    }

    /// The integer of column `index`.
    ///
    /// # Errors
    ///
    /// The column holds no integer.
    pub fn integer_at(&self, index: usize) -> Result<i64, SqlError> {
        Ok(self.0.get(index)?)
    }
}

/// [`Row::text_at`].
fn text_of<'r>(row: &'r ::rusqlite::Row<'r>, index: usize) -> Result<&'r str, SqlError> {
    row.get_ref(index)?.as_str().map_err(column_error)
}

/// [`Row::blob_at`].
fn blob_of<'r>(row: &'r ::rusqlite::Row<'r>, index: usize) -> Result<&'r [u8], SqlError> {
    row.get_ref(index)?.as_blob().map_err(column_error)
}

/// A column that does not hold what it was read as.
fn column_error(error: ::rusqlite::types::FromSqlError) -> SqlError {
    SqlError::Other(error.to_string())
}
