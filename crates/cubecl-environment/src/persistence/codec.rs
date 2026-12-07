//! A store's keys and values, as the bytes a keeper holds.

use alloc::vec::Vec;

use serde::{Serialize, de::DeserializeOwned};

use crate::bytes::Bytes;

/// Serializes a key or a value to its stored representation, holding no spare capacity:
/// a keeper in memory holds the bytes as long as the entry.
///
/// Unlike [`decode`], this panics on failure rather than degrading. The two
/// are not symmetric: `decode` reads bytes from outside this process (a shared
/// database, an imported bundle) that a version skew or corruption can make
/// unreadable, which is a routine recompute. `encode` serializes a value the
/// caller just constructed with a derived `Serialize`, and writing CBOR into a
/// `Vec` has no I/O to fail on: a failure here is a broken `StoreKey`/
/// `StoreValue` impl, a bug to surface loudly, not a cache miss to swallow.
///
/// # Assumptions
///
/// - `T`'s `Serialize` does not fail.
///
/// # Panics
///
/// When serializing fails, which breaks the Assumption above.
pub fn encode<T: Serialize>(value: &T) -> Bytes {
    let mut bytes = Vec::new();
    ciborium::ser::into_writer(value, &mut bytes).expect("a store key or value should serialize");
    bytes.shrink_to_fit();
    Bytes::from_elems(bytes)
}

/// Deserializes a key or a value, reporting corrupted content instead of
/// failing: a cache entry we can't read is one we recompute.
pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Option<T> {
    ciborium::de::from_reader(bytes)
        .inspect_err(|err| log::warn!("Corrupted cache entry, ignoring it: {err}"))
        .ok()
}

/// A key and a value, deserialized, or `None` when either is corrupted.
pub fn decode_entry<K: DeserializeOwned, V: DeserializeOwned>(
    key: &[u8],
    value: &[u8],
) -> Option<(K, V)> {
    Some((decode::<K>(key)?, decode::<V>(value)?))
}
