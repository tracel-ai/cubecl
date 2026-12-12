use alloc::string::String;
use alloc::vec::Vec;

use super::super::SqlError;

/// One row a query returned, read for the visit it was handed to.
pub struct Row<'r>(&'r ::turso::Row);

impl<'r> Row<'r> {
    /// The engine's row, wrapped.
    pub fn from_engine(row: &'r ::turso::Row) -> Self {
        Self(row)
    }

    /// The text of column `index`, which the engine copies.
    ///
    /// # Errors
    ///
    /// The column holds no text.
    pub fn text_at(&self, index: usize) -> Result<String, SqlError> {
        self.0.get(index).map_err(SqlError::from)
    }

    /// The bytes of column `index`, which the engine copies.
    ///
    /// # Errors
    ///
    /// The column holds no bytes.
    pub fn blob_at(&self, index: usize) -> Result<Vec<u8>, SqlError> {
        self.0.get(index).map_err(SqlError::from)
    }

    /// The integer of column `index`.
    ///
    /// # Errors
    ///
    /// The column holds no integer.
    pub fn integer_at(&self, index: usize) -> Result<i64, SqlError> {
        self.0.get(index).map_err(SqlError::from)
    }
}
