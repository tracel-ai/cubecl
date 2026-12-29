//! What a merge reads of two databases on disk.

use super::*;
use crate::persistence::{Access, Origin};

/// A scan visits only the entries whose key the target lacks.
#[test]
fn a_scan_skips_the_keys_the_target_holds() {
    let dir = tempfile::tempdir().unwrap();
    let open = |name: &str| Database::open_at(&dir.path().join(name), Access::ReadWrite).unwrap();
    let (source, target) = (open("source.db"), open("target.db"));
    source.insert("kernels", b"held", b"theirs", Origin::Local);
    source.insert("kernels", b"missing", b"theirs", Origin::Local);
    target.insert("kernels", b"held", b"ours", Origin::Local);

    let mut visited = Vec::new();
    MissingEntries::new(&source, &target).scan("kernels", &mut |key, value| {
        visited.push((key.to_vec(), value.to_vec()));
    });

    assert_eq!(visited, [(b"missing".to_vec(), b"theirs".to_vec())]);
}
