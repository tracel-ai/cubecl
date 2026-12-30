use super::{
    AccessError, AccessPolicy, AllocationProperty, MemoryFacts, MemoryProvider,
    aligned::AlignedMemoryProvider, file_reads, held_file::HeldFile, initialized_mut,
    native::MAX_ALIGN_BYTES,
};
use alloc::boxed::Box;
use core::{alloc::Layout, mem::MaybeUninit};
use spin::Once;
use std::{
    fs::File,
    path::{Path, PathBuf},
    string::ToString,
    sync::Arc,
};

/// What a file allocation reads its bytes from.
///
/// Public only to appear in [`OpenedFile`](super::OpenedFile)'s field; the module is
/// private, so nothing outside the crate names it.
#[derive(Debug)]
pub enum FileSource {
    /// The file at a path, opened at each read: whatever file is there then.
    Path(PathBuf),
    /// A file opened once and held, beside the path it was opened at: a file
    /// later renamed over the path, or the path removed, leaves the bytes
    /// read from this one.
    Opened {
        /// Where the file was opened, which the reads are counted under.
        path: PathBuf,
        /// Read at positions, so the windows sharing it read concurrently.
        file: HeldFile,
    },
}

impl FileSource {
    /// The path the file was given at.
    pub fn path(&self) -> &Path {
        match self {
            Self::Path(path) | Self::Opened { path, .. } => path,
        }
    }

    /// The source's metadata while its path still names the file we read.
    fn metadata_at_path(&self) -> Option<std::fs::Metadata> {
        match self {
            Self::Path(path) => std::fs::metadata(path).ok(),
            Self::Opened { path, file } => file.metadata_at(path),
        }
    }

    /// Open or duplicate a handle to the underlying file.
    pub fn open_clone(&self) -> std::io::Result<File> {
        match self {
            Self::Path(path) => File::open(path),
            Self::Opened { file, .. } => file.try_clone(),
        }
    }
}

/// Bytes of a file, read into memory the first time something reads them.
///
/// The read lands in an allocation at [`MAX_ALIGN_BYTES`], behind a [`Once`] so concurrent
/// first reads read the file once; reading through [`Bytes`](super::Bytes) is therefore not
/// free the first time. Duplicating the provider gives each copy its own read.
pub struct FileMemoryProvider {
    source: Arc<FileSource>,
    /// Where in the file the bytes start.
    offset: u64,
    /// How many bytes there are, on the file.
    size: u64,
    /// `size` in memory, checked to fit at construction.
    len: usize,
    /// The bytes, once read; the file is no longer read from then.
    materialized: Once<AlignedMemoryProvider>,
}

impl FileMemoryProvider {
    /// The `size` bytes of `source` that start `offset` bytes in, read from
    /// it when first used.
    ///
    /// # Assumptions
    ///
    /// - `size` bytes fit in memory.
    ///
    /// # Panics
    ///
    /// When `size` does not fit in a `usize`, which breaks the Assumption above.
    pub fn new(source: Arc<FileSource>, size: u64, offset: u64) -> Self {
        Self {
            source,
            offset,
            size,
            len: usize::try_from(size).expect("a file window should fit in memory"),
            materialized: Once::new(),
        }
    }

    /// The file to open in place, when these bytes are still read from it and are the
    /// whole of the one at its path. If the path cannot be verified, the caller
    /// reads the bytes from the held file instead.
    ///
    /// Asked of this provider alone, not of every [`MemoryProvider`]: no other provider
    /// reads a file it could hand over.
    ///
    /// The path is checked when this is called, not when the caller opens
    /// it: a file renamed over the path between the two is the one opened.
    pub fn whole_file(&self) -> Option<&Path> {
        if self.materialized.is_completed() || self.offset != 0 {
            return None;
        }
        let metadata = self.source.metadata_at_path()?;
        (metadata.is_file() && metadata.len() == self.size).then(|| self.source.path())
    }

    /// The open file handle and `[offset, offset + len)` byte window backing these lazy bytes
    /// while they remain unread on disk; `None` once materialized into host memory.
    pub fn file_window(&self) -> Option<std::io::Result<(File, u64, u64)>> {
        if self.materialized.is_completed() {
            return None;
        }
        Some(
            self.source
                .open_clone()
                .map(|file| (file, self.offset, self.size)),
        )
    }
}

impl FileMemoryProvider {
    /// The bytes, read from the file the first time.
    ///
    /// A read `policy` forbids answers [`AccessError::WouldCopy`]; a failed read answers
    /// [`AccessError::Read`] and leaves the bytes unread, to be read again.
    fn materialized(&self, policy: AccessPolicy) -> Result<&AlignedMemoryProvider, AccessError> {
        if let Some(materialized) = self.materialized.get() {
            return Ok(materialized);
        }
        if !policy.copy_allowed() {
            return Err(AccessError::WouldCopy);
        }
        self.materialized.try_call_once(|| self.read())
    }

    /// The bytes, read from the file into memory at [`MAX_ALIGN_BYTES`].
    fn read(&self) -> Result<AlignedMemoryProvider, AccessError> {
        let layout = Layout::from_size_align(self.len, MAX_ALIGN_BYTES)
            .map_err(|error| AccessError::Read(error.to_string()))?;
        let mut buffer = AlignedMemoryProvider::zeroed(layout)
            .ok_or_else(|| AccessError::Read("out of host memory".to_string()))?;
        // SAFETY: the allocation is zeroed, so initialized, and the file read writes bytes.
        let memory = unsafe { initialized_mut(buffer.provide_mut(AccessPolicy::default())?) };
        self.read_into(memory)?;
        Ok(buffer)
    }

    /// Fills `buf` from the file, starting at the window's first byte, and counts the read.
    fn read_into(&self, buf: &mut [u8]) -> Result<(), AccessError> {
        read_at(&self.source, self.offset, buf)
            .map_err(|error| AccessError::Read(error.to_string()))?;
        file_reads::count(self.source.path(), buf.len() as u64);
        Ok(())
    }
}

impl MemoryProvider for FileMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        MemoryFacts {
            align_bytes: MAX_ALIGN_BYTES,
            capacity_bytes: self.len,
            property: AllocationProperty::File,
            // File contents are copied into a private allocation, never mapped.
            may_alias_mutable_storage: false,
            detach_align_bytes: None,
        }
    }

    fn provide(&self, policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        self.materialized(policy)?.provide(policy)
    }

    unsafe fn provide_mut(
        &mut self,
        policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        self.materialized(policy)?;
        let materialized = self
            .materialized
            .get_mut()
            .expect("the bytes should be read once `materialized` succeeded");
        // SAFETY: the caller writes only initialized bytes.
        unsafe { materialized.provide_mut(policy) }
    }

    fn split_at(
        &mut self,
        offset: usize,
    ) -> Result<(Box<dyn MemoryProvider>, Box<dyn MemoryProvider>), super::SplitError> {
        // Once read, the bytes in memory may have been written since, so the halves can't
        // read the file again.
        if self.materialized.is_completed() {
            return Err(super::SplitError::Unsupported);
        }
        let offset = offset as u64;
        let left = Self::new(self.source.clone(), offset, self.offset);
        let right = Self::new(
            self.source.clone(),
            self.size - offset,
            self.offset + offset,
        );
        Ok((Box::new(left), Box::new(right)))
    }

    fn view(&self, start: usize, end: usize) -> Option<Box<dyn MemoryProvider>> {
        // Once read, the bytes in memory may have been written since, so no window of the
        // file is offered; the caller shares the bytes to view them instead.
        if self.materialized.is_completed() {
            return None;
        }
        Some(Box::new(Self::new(
            self.source.clone(),
            (end - start) as u64,
            self.offset + start as u64,
        )))
    }

    fn duplicate(&self) -> Option<Box<dyn MemoryProvider>> {
        if self.materialized.is_completed() {
            return None;
        }
        Some(Box::new(Self::new(
            self.source.clone(),
            self.size,
            self.offset,
        )))
    }

    unsafe fn copy_into(&self, buf: &mut [u8]) {
        let Some(materialized) = self.materialized.get() else {
            return self
                .read_into(buf)
                .expect("the file should hold the bytes read from it");
        };
        // SAFETY: the caller's `buf` is no longer than the bytes, all of them initialized.
        unsafe { materialized.copy_into(buf) }
    }
}

/// Fills `buf` from `source`, starting `offset` bytes in.
fn read_at(source: &FileSource, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    match source {
        FileSource::Path(path) => HeldFile::from_file(File::open(path)?).read_exact_at(offset, buf),
        FileSource::Opened { file, .. } => file.read_exact_at(offset, buf),
    }
}

#[cfg(all(test, not(miri)))]
mod medium_tests;
