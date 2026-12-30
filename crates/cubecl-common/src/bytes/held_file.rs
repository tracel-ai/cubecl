use std::{
    fs::{File, Metadata},
    path::Path,
};

/// A file held open and read at positions: reads of it on several threads
/// at once each fill their own buffer from their own offset.
///
/// Public only to appear in [`FileSource`](super::file::FileSource)'s field;
/// the module is private, so nothing outside the crate names it.
#[derive(Debug)]
pub struct HeldFile {
    /// Read with positioned reads, which move no position shared by the
    /// readers.
    #[cfg(any(unix, windows))]
    file: File,
    /// Locked for each read, since a read on a platform without positioned
    /// reads seeks it.
    #[cfg(not(any(unix, windows)))]
    file: std::sync::Mutex<File>,
}

impl HeldFile {
    /// Hold `file` to read it at positions.
    pub fn from_file(file: File) -> Self {
        Self {
            #[cfg(any(unix, windows))]
            file,
            #[cfg(not(any(unix, windows)))]
            file: std::sync::Mutex::new(file),
        }
    }

    /// Fills `buf` from the file, starting `offset` bytes in.
    ///
    /// # Errors
    ///
    /// The file does not read, or ends before `buf` is full.
    pub fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        #[cfg(any(unix, windows))]
        return read_exact_at(&self.file, offset, buf);
        #[cfg(not(any(unix, windows)))]
        return read_exact_at(&mut self.locked(), offset, buf);
    }

    /// The held file's metadata while `path` still names it.
    #[cfg(unix)]
    pub fn metadata_at(&self, path: &Path) -> Option<Metadata> {
        use std::os::unix::fs::MetadataExt;

        let current = std::fs::metadata(path).ok()?;
        let held = self.file.metadata().ok()?;
        ((current.dev(), current.ino()) == (held.dev(), held.ino())).then_some(held)
    }

    /// The held file's metadata while `path` still names it.
    #[cfg(windows)]
    pub fn metadata_at(&self, path: &Path) -> Option<Metadata> {
        let current = File::open(path).ok()?;
        if file_id(&self.file)? != file_id(&current)? {
            return None;
        }
        self.file.metadata().ok()
    }

    /// Without a way to verify file identity, read from the held file.
    #[cfg(not(any(unix, windows)))]
    pub fn metadata_at(&self, _path: &Path) -> Option<Metadata> {
        None
    }

    /// A new handle to the same open file description.
    pub fn try_clone(&self) -> std::io::Result<File> {
        #[cfg(any(unix, windows))]
        return self.file.try_clone();
        #[cfg(not(any(unix, windows)))]
        return self.locked().try_clone();
    }
}

/// Use the full 128-bit identifier because a 64-bit file index can collide on `ReFS`.
#[cfg(windows)]
fn file_id(file: &File) -> Option<(u64, [u8; 16])> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ID_INFO, FileIdInfo, GetFileInformationByHandleEx,
    };

    let mut info = FILE_ID_INFO::default();
    // SAFETY: the borrowed file keeps the handle live and the buffer matches FileIdInfo.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileIdInfo,
            (&raw mut info).cast(),
            size_of::<FILE_ID_INFO>() as u32,
        )
    };
    // MS-FSCC 2.4.26 reserves an all-zero ID for filesystems without 128-bit IDs.
    let id = info.FileId.Identifier;
    (ok != 0 && id != [0; 16]).then_some((info.VolumeSerialNumber, id))
}

#[cfg(not(any(unix, windows)))]
impl HeldFile {
    /// The file, locked for one call: a call that panicked holding it left it as usable as
    /// any other.
    fn locked(&self) -> std::sync::MutexGuard<'_, File> {
        self.file
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Fills `buf` from `file`, starting `offset` bytes in, without moving a
/// position other readers of `file` share.
#[cfg(unix)]
fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

/// Fills `buf` from `file`, starting `offset` bytes in, each read naming
/// its own offset. A positioned read on Windows still moves the file's
/// position, which no read here relies on.
#[cfg(windows)]
fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut filled = 0;
    while filled < buf.len() {
        match file.seek_read(&mut buf[filled..], offset + filled as u64) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Fills `buf` from `file`, starting `offset` bytes in, by seeking it.
#[cfg(not(any(unix, windows)))]
fn read_exact_at(file: &mut File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(buf)
}
