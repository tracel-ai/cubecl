use super::super::{Bytes, Reader};
use super::*;
use std::io::Write;
use tempfile::TempDir;

/// A file of 64 bytes in a fresh directory.
fn weights() -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("weights");
    std::fs::File::create(&path)
        .unwrap()
        .write_all(&[7u8; 64])
        .unwrap();
    (dir, path)
}

#[test]
fn a_copy_out_of_unread_bytes_is_counted() {
    let (_dir, path) = weights();
    let reads = FileReads::new(&path);
    let view = Bytes::from_file(&path, 64, 0).view(0, 16).unwrap();

    view.copy_into(&mut Bytes::from_bytes_vec(std::vec![0u8; 16]));

    assert_eq!(reads.read_bytes(), 16);
}

#[test]
fn bytes_read_twice_are_counted_once() {
    let (_dir, path) = weights();
    let reads = FileReads::new(&path);
    let bytes = Bytes::from_file(&path, 64, 0);

    bytes.read(Reader::new()).unwrap();
    bytes.read(Reader::new()).unwrap();

    assert_eq!(reads.read_bytes(), 64);
}

#[test]
fn another_files_reads_are_not_counted() {
    let (dir, path) = weights();
    let reads = FileReads::new(&path);
    let other = dir.path().join("other");
    std::fs::write(&other, [1]).unwrap();

    Bytes::from_file(&other, 1, 0).read(Reader::new()).unwrap();

    assert_eq!(reads.read_bytes(), 0);
}
