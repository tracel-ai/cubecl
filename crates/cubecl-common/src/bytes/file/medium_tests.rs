use super::super::{
    AccessError, Bytes, FileReads, Reader, SplitPolicy, ViewError, native::MAX_ALIGN_BYTES,
};
use std::{io::Write, path::PathBuf, vec::Vec};
use tempfile::TempDir;

/// A file holding `len` bytes, each differing from its neighbors, in a fresh directory.
fn file_of_length(len: u8) -> (TempDir, PathBuf, Vec<u8>) {
    let content: Vec<u8> = (0..len).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test");
    std::fs::File::create(&path)
        .unwrap()
        .write_all(&content)
        .unwrap();
    (dir, path, content)
}

#[test_log::test]
fn a_no_copy_read_of_unread_file_bytes_is_refused() {
    let (_dir, path, content) = file_of_length(120);
    let bytes = Bytes::from_file(&path, content.len() as u64, 0);
    assert_eq!(
        bytes.read(Reader::new().no_copy()),
        Err(AccessError::WouldCopy)
    );
}

#[test_log::test]
fn the_length_and_capacity_read_no_file() {
    let (_dir, path, content) = file_of_length(120);
    let reads = FileReads::new(&path);
    let bytes = Bytes::from_file(&path, content.len() as u64, 0);
    assert_eq!(
        (bytes.len(), bytes.capacity(), reads.read_bytes()),
        (120, 120, 0)
    );
}

#[test_log::test]
fn a_no_copy_read_after_a_read_is_served() {
    let (_dir, path, content) = file_of_length(120);
    let bytes = Bytes::from_file(&path, content.len() as u64, 0);
    bytes.read(Reader::new()).unwrap();
    assert_eq!(bytes.read(Reader::new().no_copy()).unwrap(), &content[..]);
}

#[test_log::test]
fn file_bytes_read_the_file() {
    let (_dir, path, content) = file_of_length(250);
    assert_eq!(&Bytes::from_file(&path, 250, 0)[..], &content[..]);
}

#[test_log::test]
fn read_file_bytes_are_aligned_as_reported() {
    let (_dir, path, _) = file_of_length(250);
    let bytes = Bytes::from_file(&path, 250, 0);
    assert_eq!(bytes.as_ptr() as usize % bytes.align(), 0);
    assert_eq!(bytes.align(), MAX_ALIGN_BYTES);
}

#[test_log::test]
fn a_split_reads_each_half() {
    let (_dir, path, content) = file_of_length(250);
    let bytes = Bytes::from_file(&path, 250, 0);
    let (left, right) = bytes.split(40, SplitPolicy::Shared).unwrap();
    assert_eq!((&left[..], &right[..]), (&content[..40], &content[40..]));
}

#[test_log::test]
fn a_split_at_zero_leaves_the_left_half_empty() {
    let (_dir, path, content) = file_of_length(100);
    let bytes = Bytes::from_file(&path, 100, 0);
    let (left, right) = bytes.split(0, SplitPolicy::Shared).unwrap();
    assert_eq!((left.len(), &right[..]), (0, &content[..]));
}

#[test_log::test]
fn a_split_at_the_length_leaves_the_right_half_empty() {
    let (_dir, path, content) = file_of_length(100);
    let bytes = Bytes::from_file(&path, 100, 0);
    let (left, right) = bytes.split(100, SplitPolicy::Shared).unwrap();
    assert_eq!((&left[..], right.len()), (&content[..], 0));
}

/// Written bytes are no longer the file's, so the halves read them, not the file.
#[test_log::test]
fn a_split_after_a_write_keeps_the_write() {
    let (_dir, path, _) = file_of_length(100);
    let mut bytes = Bytes::from_file(&path, 100, 0);
    bytes[0] = 200;
    let (left, _) = bytes.split(50, SplitPolicy::Shared).unwrap();
    assert_eq!(left[0], 200);
}

#[test_log::test]
fn a_view_reads_its_window() {
    let (_dir, path, content) = file_of_length(100);
    let bytes = Bytes::from_file(&path, 100, 0);
    assert_eq!(&bytes.view(10, 20).unwrap()[..], &content[10..20]);
}

/// Read, the bytes in memory may be written, so no window of the file is offered for them.
#[test_log::test]
fn a_view_after_a_read_is_refused() {
    let (_dir, path, _) = file_of_length(100);
    let bytes = Bytes::from_file(&path, 100, 0);
    bytes.read(Reader::new()).unwrap();
    assert!(matches!(bytes.view(10, 20), Err(ViewError::Unsupported)));
}

/// Read, the bytes are copied rather than read from the file again.
#[test_log::test]
fn a_clone_after_a_read_reads_no_file() {
    let (dir, path, content) = file_of_length(100);
    let bytes = Bytes::from_file(&path, 100, 0);
    bytes.read(Reader::new()).unwrap();
    drop(dir);
    assert_eq!(&bytes.clone()[..], &content[..]);
}

#[test_log::test]
fn writing_a_clone_leaves_the_file_bytes_unchanged() {
    let (_dir, path, content) = file_of_length(250);
    let bytes = Bytes::from_file(&path, 250, 0);
    let mut clone = bytes.clone();
    clone[0] = 5;
    assert_eq!((&bytes[..], clone[0]), (&content[..], 5));
}

#[test_log::test]
fn whole_file_returns_path_for_unread_whole_file() {
    let (_dir, path, _) = file_of_length(100);
    let reads = FileReads::new(&path);
    let bytes = Bytes::from_file(&path, 100, 0);
    assert_eq!(bytes.whole_file(), Some(path.as_path()));
    assert_eq!(reads.read_bytes(), 0);
}

#[test_log::test]
fn whole_file_returns_none_for_partial_window() {
    let (_dir, path, _) = file_of_length(100);
    let shifted = Bytes::from_file(&path, 50, 10);
    let prefix = Bytes::from_file(&path, 50, 0);
    assert!(shifted.whole_file().is_none());
    assert!(prefix.whole_file().is_none());
}

#[test_log::test]
fn whole_file_returns_none_after_read() {
    let (_dir, path, _) = file_of_length(100);
    let bytes = Bytes::from_file(&path, 100, 0);
    bytes.read(Reader::new()).unwrap();
    assert!(bytes.whole_file().is_none());
}
