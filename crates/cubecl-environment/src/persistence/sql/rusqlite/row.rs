use alloc::string::String;
use alloc::vec::Vec;

use super::super::SqlError;

/// One row a query returned, read for the visit it was handed to.
pub struct Row<'r>(&'r ::rusqlite::Row<'r>);

impl<'r> Row<'r> {
    /// The engine's row, wrapped.
    pub fn new(row: &'r ::rusqlite::Row<'r>) -> Self {
        Self(row)
    }

    /// The text of column `index`.
    ///
    /// # Errors
    ///
    /// The column holds no text.
    pub fn text_at(&self, index: usize) -> Result<String, SqlError> {
        Ok(self.0.get(index)?)
    }

    /// The bytes of column `index`.
    ///
    /// # Errors
    ///
    /// The column holds no bytes.
    pub fn blob_at(&self, index: usize) -> Result<Vec<u8>, SqlError> {
        Ok(self.0.get(index)?)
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
