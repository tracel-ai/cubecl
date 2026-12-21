//! The bytes file-backed [`Bytes`](super::Bytes) read from their files, for a
//! caller that shows how far a lazy load has got.

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    vec::Vec,
};

/// Every count alive, which each read of a file is counted on.
static COUNTER: ReadCounter = ReadCounter {
    counted: Mutex::new(Vec::new()),
    alive: AtomicUsize::new(0),
};

/// The bytes read from one file through file-backed [`Bytes`](super::Bytes) while this is
/// alive.
///
/// A file-backed allocation reads its file only when it is first accessed — most often when
/// a runtime copies it to a device, on the runtime's own thread — so whoever made the
/// allocation does not see the read happen. This is how they learn how far it has got: make
/// one for the file before its bytes are read, then read [`read_bytes`](Self::read_bytes)
/// from any thread.
///
/// # Assumptions
///
/// - It is made before the reads it counts: a read racing its creation may go uncounted.
///
/// # Guarantees
///
/// - The file is matched by the path [`Bytes::from_file`](super::Bytes::from_file) or
///   [`OpenedFile::new`](super::OpenedFile::new) was given, compared as given and never
///   canonicalized.
/// - Two of one file each count every read of it.
pub struct FileReads {
    counted: Arc<FileReadCount>,
}

impl FileReads {
    /// Starts counting the reads of `path`, from zero.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let counted = Arc::new(FileReadCount {
            path: path.into(),
            read_bytes: AtomicU64::new(0),
        });
        COUNTER.register(&counted);
        Self { counted }
    }

    /// The bytes read from the file since this was made.
    pub fn read_bytes(&self) -> u64 {
        self.counted.read_bytes.load(Ordering::Relaxed)
    }
}

impl Drop for FileReads {
    fn drop(&mut self) {
        COUNTER.unregister();
    }
}

/// Counts `size` bytes read from `path` on every count of it.
pub fn count(path: &Path, size: u64) {
    COUNTER.count(path, size);
}

/// One file's count, shared by its [`FileReads`] and the counter.
struct FileReadCount {
    /// The path the reads are counted under.
    pub path: PathBuf,
    /// The bytes read so far.
    pub read_bytes: AtomicU64,
}

/// Counts each read on the counts of its file alive, and how many there are: a read with
/// none alive counts nothing, and skips the lock every other read of a file would take.
///
/// The orderings are `Relaxed` throughout: the lock orders the list of counts, and a count
/// is read on its own.
struct ReadCounter {
    /// Every count made, an Arrival Usage: each read visits all of them, a registration
    /// pushes one, and the dropped ones are retained out as one registers.
    counted: Mutex<Vec<Weak<FileReadCount>>>,
    /// How many counts are alive.
    alive: AtomicUsize,
}

impl ReadCounter {
    /// Counts `size` bytes read from `path` on every count of it alive.
    pub fn count(&self, path: &Path, size: u64) {
        if self.alive.load(Ordering::Relaxed) == 0 {
            return;
        }
        self.lock()
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|counted| counted.path == path)
            .for_each(|counted| {
                counted.read_bytes.fetch_add(size, Ordering::Relaxed);
            });
    }
}

impl ReadCounter {
    fn register(&self, counted: &Arc<FileReadCount>) {
        let mut all = self.lock();
        all.retain(|counted| counted.strong_count() > 0);
        all.push(Arc::downgrade(counted));
        self.alive.fetch_add(1, Ordering::Relaxed);
    }

    fn unregister(&self) {
        self.alive.fetch_sub(1, Ordering::Relaxed);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Weak<FileReadCount>>> {
        self.counted
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

#[cfg(all(test, not(miri)))]
mod medium_tests;
