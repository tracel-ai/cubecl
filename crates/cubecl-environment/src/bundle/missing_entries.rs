use alloc::string::String;
use alloc::vec::Vec;

use super::Bundle;
use crate::bytes::Bytes;
use crate::collections::HashSet;
use crate::persistence::Database;

/// The entries of an environment that another one lacks, so that a merge into it reads no value
/// it would then skip.
#[derive(Debug)]
pub struct MissingEntries<'a> {
    source: &'a Database,
    target: &'a Database,
}

impl<'a> MissingEntries<'a> {
    /// The entries of `source` whose key `target` does not hold.
    pub fn new(source: &'a Database, target: &'a Database) -> Self {
        Self { source, target }
    }
}

impl Bundle for MissingEntries<'_> {
    fn get(&self, namespace: &str, key: &[u8]) -> Option<Bytes> {
        match self.target.get(namespace, key) {
            Some(_) => None,
            None => self.source.get(namespace, key),
        }
    }

    fn scan(&self, namespace: &str, visit: &mut dyn FnMut(&[u8], &[u8])) {
        let held: HashSet<Vec<u8>> = self.target.keys(namespace).into_iter().collect();
        self.source
            .keys(namespace)
            .into_iter()
            .filter(|key| !held.contains(key))
            .for_each(|key| {
                if let Some(value) = self.source.get(namespace, &key) {
                    visit(&key, &value);
                }
            });
    }

    fn namespaces(&self) -> Vec<String> {
        self.source.namespaces()
    }

    fn describe(&self) -> String {
        Bundle::describe(self.source)
    }
}

#[cfg(test)]
mod medium_tests;
