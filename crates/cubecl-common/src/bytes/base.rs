use super::{
    AccessError, AccessPolicy, AllocationError, BufferAllocator, MemoryFacts, MemoryProvider,
    Reader, Writer,
    aligned::AlignedMemoryProvider,
    allocator::AllocatorMemoryProvider,
    initialized, initialized_mut,
    memory::Memory,
    native::{MAX_ALIGN_BYTES, NativeMemoryProvider},
    shared::{SharedMemoryProvider, SharedWindow},
};
use alloc::{boxed::Box, vec::Vec};
use core::{
    alloc::Layout,
    mem::MaybeUninit,
    ops::{Deref, DerefMut},
};

/// Bytes in memory a [`MemoryProvider`] serves: the native allocator's, a file's read on first
/// use, a device's staging buffer, bytes shared with other ones. Like a `Box<[u8]>`, but at
/// any alignment, with room past its length, and cloneable.
///
/// Lazy memory is read the first time the bytes are, through `Deref`, `Debug` or
/// [`read`](Self::read); [`len`](Self::len), [`capacity`](Self::capacity),
/// [`align`](Self::align), [`property`](Self::property) and
/// [`may_alias_mutable_storage`](Self::may_alias_mutable_storage) answer what the
/// provider's [`MemoryFacts`] say, and never read it.
///
/// # Assumptions
///
/// - Lazy memory that is read materializes: the file holds the window, the device answers.
///
/// # Guarantees
///
/// - Every byte below [`len`](Self::len) is initialized.
///
/// # Panics
///
/// `Deref`, `DerefMut`, `Clone`, `Debug`, `PartialEq` and `Serialize` panic when lazy memory
/// fails to materialize, which breaks the Assumption above; [`read`](Self::read),
/// [`write`](Self::write), [`split`](Self::split) and [`try_into_vec`](Self::try_into_vec)
/// answer an error instead.
///
/// # Examples
///
/// ```
/// use cubecl_common::bytes::{Bytes, Reader};
///
/// // Clones and views of shared bytes share their memory until one of them is written.
/// let shared = Bytes::from_elems(vec![1u8, 2, 3, 4]).into_shared();
/// let mut clone = shared.clone();
/// clone[0] = 9;
/// assert_eq!((shared[0], clone[0]), (1, 9));
/// assert_eq!(shared.view(1, 3).unwrap().read(Reader::new().no_copy()).unwrap(), &[2, 3]);
/// ```
pub struct Bytes {
    accessor: Accessor,
}

/// The kind of memory behind [`Bytes`], which a device's transfer is planned by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationProperty {
    /// A file, or memory mapped from one: a transfer stages it through pinned memory.
    File,
    /// Memory the native allocator gave out.
    Native,
    /// Pinned memory.
    Pinned,
    /// Memory still on a compute device, copied to host memory on first access (see
    /// [`Client::read_lazy`](https://docs.rs/cubecl-runtime)).
    Device,
    /// Memory of another kind, or of an unknown one.
    Other,
}

/// Why [`Bytes::split`] failed.
#[derive(Debug, Clone, Copy)]
pub enum SplitError {
    /// The offset is past the bytes' length.
    InvalidOffset,
    /// The memory can't be split as asked: a provider can't split it without a copy, or an
    /// owned copy could not be allocated.
    Unsupported,
    /// Lazy memory an owned split copies failed to materialize; [`Bytes::read`] of the bytes
    /// handed back says why.
    Unreadable,
}

/// Why [`Bytes::view`] failed.
#[derive(Debug, Clone, Copy)]
pub enum ViewError {
    /// The range is out of bounds.
    InvalidRange,
    /// The memory has no window that copies nothing.
    Unsupported,
}

/// How [`Bytes::split`] splits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitPolicy {
    /// Copies nothing: memory that splits in place, a file's not read yet or shared bytes'
    /// not written yet, does; any other is shared behind an [`Arc`](alloc::sync::Arc), and
    /// a half copies only when it is written. For halves that are read.
    Shared,
    /// Each half in memory of its own: memory a `Vec<u8>` can take over keeps the left half
    /// and copies the right one; any other, lazy memory included, is read and each half
    /// copied at the bytes' alignment. For halves that are written, which then copy
    /// nothing more.
    Owned,
}

impl Bytes {
    /// The bytes before `offset` and from it, as `policy` says.
    ///
    /// # Errors
    ///
    /// The bytes, back, with:
    ///
    /// - [`SplitError::InvalidOffset`] when `offset` is past [`len`](Self::len).
    /// - [`SplitError::Unsupported`] when an owned copy can't be allocated at the bytes'
    ///   alignment.
    /// - [`SplitError::Unreadable`] when lazy memory an owned split copies fails to
    ///   materialize.
    pub fn split(
        self,
        offset: usize,
        policy: SplitPolicy,
    ) -> Result<(Bytes, Bytes), (Bytes, SplitError)> {
        self.accessor.split(offset, policy)
    }

    /// The bytes `[start, end)`, sharing this memory rather than copying it, and
    /// independent of `&self`: they share it by reference count or a file of their own.
    ///
    /// # Errors
    ///
    /// - [`ViewError::InvalidRange`] when `start > end` or `end > len`.
    /// - [`ViewError::Unsupported`] when the memory can't be shared so, a plain heap
    ///   allocation for instance; [`into_shared`](Self::into_shared) bytes first to view them.
    pub fn view(&self, start: usize, end: usize) -> Result<Bytes, ViewError> {
        self.accessor.view(start, end)
    }

    /// The same bytes, shared behind an [`Arc`](alloc::sync::Arc): cloning them,
    /// [splitting](Self::split) and [viewing](Self::view) them copy nothing.
    ///
    /// # Guarantees
    ///
    /// - [`try_into_vec`](Self::try_into_vec) never succeeds on the result.
    /// - Writing the result copies its bytes first, leaving the bytes it shares unchanged.
    pub fn into_shared(self) -> Self {
        self.accessor.into_shared()
    }

    /// The `size` bytes of `file` that start `offset` bytes in, read from the file at its
    /// path when first used.
    ///
    /// # Assumptions
    ///
    /// - `size` bytes fit in memory.
    ///
    /// # Panics
    ///
    /// When `size` does not fit in a `usize`, which breaks the Assumption above.
    #[cfg(feature = "std")]
    pub fn from_file<P: Into<std::path::PathBuf>>(file: P, size: u64, offset: u64) -> Self {
        let source = super::file::FileSource::Path(file.into());
        let provider =
            super::file::FileMemoryProvider::new(alloc::sync::Arc::new(source), size, offset);
        Self {
            accessor: Accessor::from_whole_provider(Box::new(provider)),
        }
    }

    /// The `size` bytes of `file` that start `offset` bytes in, read when first used.
    ///
    /// # Assumptions
    ///
    /// - The file holds at least `offset + size` bytes when they are read.
    /// - `size` bytes fit in memory.
    ///
    /// # Panics
    ///
    /// When `size` does not fit in a `usize`, which breaks the Assumption above.
    #[cfg(feature = "std")]
    pub fn from_opened_file(file: &super::OpenedFile, size: u64, offset: u64) -> Self {
        let provider = super::file::FileMemoryProvider::new(file.source().clone(), size, offset);
        Self {
            accessor: Accessor::from_whole_provider(Box::new(provider)),
        }
    }

    /// The bytes of a [`bytes::Bytes`], read where they lie until written: data embedded in
    /// the binary, a memory-mapped file. `property` says what that memory is, and a device
    /// transfer is planned by it.
    #[cfg(feature = "shared-bytes")]
    pub fn from_shared(bytes: bytes::Bytes, property: AllocationProperty) -> Self {
        let provider = super::shared_bytes::SharedBytesMemoryProvider::new(bytes, property);
        Self {
            accessor: Accessor::from_whole_provider(Box::new(provider)),
        }
    }

    /// The bytes of a static slice.
    ///
    /// With the `shared-bytes` feature the static slice is adopted in place without copying
    /// until written. Without it, the bytes are copied into an allocation at 16-byte
    /// alignment as [`from_bytes_vec`](Self::from_bytes_vec) does.
    ///
    /// # Assumptions
    ///
    /// - `bytes.len()` rounded up to a multiple of 16 is at most `isize::MAX`.
    ///
    /// # Panics
    ///
    /// Without `shared-bytes`, when the rounded length is past `isize::MAX`, which breaks the
    /// Assumption above.
    pub fn from_static(bytes: &'static [u8]) -> Self {
        #[cfg(feature = "shared-bytes")]
        {
            Self::from_shared(bytes::Bytes::from_static(bytes), AllocationProperty::Other)
        }
        #[cfg(not(feature = "shared-bytes"))]
        {
            Self::from_bytes_vec(bytes.to_vec())
        }
    }

    /// How many bytes there are.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.accessor.len()
    }

    /// The bytes, read as `reader` allows.
    ///
    /// # Errors
    ///
    /// - [`AccessError::WouldCopy`] when reading would materialize lazy memory and `reader`
    ///   is [`no_copy`](Reader::no_copy).
    /// - [`AccessError::Read`] when materializing lazy memory fails.
    pub fn read(&self, reader: Reader) -> Result<&[u8], AccessError> {
        self.accessor.access(reader.policy())
    }

    /// The bytes, for writing as `writer` allows.
    ///
    /// # Errors
    ///
    /// - [`AccessError::WouldCopy`] when writing would copy shared or lazy memory and
    ///   `writer` is [`no_copy`](Writer::no_copy).
    /// - [`AccessError::Read`] when materializing lazy memory fails.
    pub fn write(&mut self, writer: Writer) -> Result<&mut [u8], AccessError> {
        self.accessor.access_mut(writer.policy())
    }

    /// Copies these bytes into `other`.
    ///
    /// # Assumptions
    ///
    /// - `other` is as long as these bytes.
    /// - Lazy memory materializes, of these bytes and of `other`.
    ///
    /// # Panics
    ///
    /// When `other`'s length differs, or lazy memory fails to materialize, which breaks the
    /// Assumptions above.
    pub fn copy_into(&self, other: &mut Self) {
        self.accessor.copy_into(&mut other.accessor);
    }

    /// The memory's [`property`](MemoryFacts::property).
    pub fn property(&self) -> AllocationProperty {
        self.accessor.facts().property
    }

    /// The memory's [`may_alias_mutable_storage`](MemoryFacts::may_alias_mutable_storage).
    pub fn may_alias_mutable_storage(&self) -> bool {
        self.accessor.facts().may_alias_mutable_storage
    }

    /// The first `len` bytes of `provider`'s memory, read lazily if it is lazy.
    ///
    /// # Safety
    ///
    /// - `len` is at most the provider's [`MemoryFacts::capacity_bytes`], which shrinks only
    ///   through [`try_detach`](MemoryProvider::try_detach).
    /// - [`provide`](MemoryProvider::provide) and
    ///   [`provide_mut`](MemoryProvider::provide_mut) serve one memory: its first `len`
    ///   bytes are initialized, what is written through `provide_mut` is served back as
    ///   written, and a materialization, a copy on write and
    ///   [`grow`](MemoryProvider::grow) keep every byte of it.
    /// - [`try_detach`](MemoryProvider::try_detach) meets its Guarantee, and the memory it
    ///   hands over is that memory, which the provider neither serves nor frees after:
    ///   [`try_into_vec`](Self::try_into_vec) has a `Vec` take it over and free it.
    /// - Every provider [`split_at`](MemoryProvider::split_at),
    ///   [`view`](MemoryProvider::view), [`duplicate`](MemoryProvider::duplicate) and
    ///   [`alloc_like`](MemoryProvider::alloc_like) return meets this section for the length
    ///   the bytes it serves take: `offset` and the rest for a split, `end - start` for a view,
    ///   `len` for a duplicate, and every length up to its capacity for an allocation, which
    ///   also meets the Guarantees of [`alloc_like`](MemoryProvider::alloc_like).
    pub unsafe fn from_provider(provider: Box<dyn MemoryProvider>, len: usize) -> Self {
        Self {
            accessor: Accessor {
                provider: provider.into(),
                len,
            },
        }
    }

    /// `size_bytes` zeroed bytes whose first byte is aligned to `align`, which may exceed what
    /// [`from_elems`](Self::from_elems) aligns to.
    ///
    /// # Errors
    ///
    /// [`AllocationError::OutOfMemory`] when `align` is not a power of two, or the host cannot
    /// allocate `size_bytes` at it.
    pub fn zeroed_aligned(size_bytes: usize, align: usize) -> Result<Self, AllocationError> {
        let layout =
            Layout::from_size_align(size_bytes, align).map_err(|_| AllocationError::OutOfMemory)?;
        let provider = AlignedMemoryProvider::zeroed(layout).ok_or(AllocationError::OutOfMemory)?;
        Ok(Self {
            accessor: Accessor::from_whole_provider(Box::new(provider)),
        })
    }

    /// `bytes`, copied into memory at 16 bytes, `u128`'s alignment, which a `Vec` of an
    /// element type at that alignment can take over.
    /// [`from_elems`](Self::from_elems) takes a `Vec<u8>` over without the copy, at
    /// alignment 1.
    ///
    /// # Assumptions
    ///
    /// - `bytes.len()` rounded up to a multiple of 16 is at most `isize::MAX`.
    ///
    /// # Panics
    ///
    /// When the rounded length is past `isize::MAX`, which breaks the Assumption above.
    pub fn from_bytes_vec(bytes: Vec<u8>) -> Self {
        Self {
            accessor: Accessor::from_bytes_vec(bytes),
        }
    }

    /// The bytes of `elems`, taking their memory over with its spare capacity, without a copy.
    pub fn from_elems<E>(elems: Vec<E>) -> Self
    where
        // NoUninit implies Copy
        E: bytemuck::NoUninit + Send + Sync,
    {
        Self {
            accessor: Accessor::from_elems(elems),
        }
    }

    /// Appends `bytes`, growing the memory as
    /// [`extend_from_byte_slice_aligned`](Self::extend_from_byte_slice_aligned) does at 16
    /// bytes, `u128`'s alignment.
    ///
    /// # Panics
    ///
    /// As [`extend_from_byte_slice_aligned`](Self::extend_from_byte_slice_aligned) does.
    pub fn extend_from_byte_slice(&mut self, bytes: &[u8]) {
        self.extend_from_byte_slice_aligned(bytes, MAX_ALIGN_BYTES)
    }

    /// The memory's [`capacity_bytes`](MemoryFacts::capacity_bytes).
    pub fn capacity(&self) -> usize {
        self.accessor.facts().capacity_bytes
    }

    /// The bytes as a `Vec` of `E`, taking their memory over, or the bytes back when that
    /// can't be done: memory the global allocator gave out at `E`'s alignment, of a whole
    /// number of `E`, whose bytes read as `E`. It reads lazy memory first, copying it in,
    /// before it decides whether the memory can be handed over; shared
    /// [`bytes::Bytes`](https://docs.rs/bytes) not written yet hand over a copy of their
    /// buffer.
    pub fn try_into_vec<E: bytemuck::CheckedBitPattern + bytemuck::NoUninit>(
        self,
    ) -> Result<Vec<E>, Self> {
        self.accessor.try_into_vec()
    }

    /// The memory's [`align_bytes`](MemoryFacts::align_bytes): the first byte is aligned to
    /// it at least.
    pub fn align(&self) -> usize {
        self.accessor.facts().align_bytes
    }

    /// Appends `bytes`, growing the memory to twice its capacity at least when it lacks room,
    /// at `align` at least.
    ///
    /// Memory the global allocator grows in place may keep its earlier, smaller alignment,
    /// which [`align`](Self::align) then reports. Memory that can't grow is copied into
    /// native memory.
    ///
    /// # Assumptions
    ///
    /// - `align` is a power of two.
    /// - Lazy memory materializes.
    /// - The extended length fits in a `usize`.
    ///
    /// # Panics
    ///
    /// When the memory has to grow at an `align` that is not a power of two, lazy memory
    /// fails to materialize, or the extended length overflows a `usize`, which breaks the
    /// Assumptions above.
    pub fn extend_from_byte_slice_aligned(&mut self, bytes: &[u8], align: usize) {
        self.accessor.extend(bytes, align);
    }

    /// The file path to open in place while these bytes are still unread from it
    /// and span the entire regular file currently at that path.
    ///
    /// # Guarantees
    ///
    /// - Returns `Some(path)` only without reading or materializing the bytes,
    ///   and only when these bytes begin at offset `0` and span the entire
    ///   regular file at `path`; returns `None` otherwise.
    /// - The path is checked when `whole_file` is called, not when the caller
    ///   opens it; a file replaced at `path` in between is not prevented.
    /// - For [`OpenedFile`](super::OpenedFile)-backed bytes, path identity is
    ///   verified only on Unix; other platforms return `None`.
    #[cfg(feature = "std")]
    pub fn whole_file(&self) -> Option<&std::path::Path> {
        self.accessor.whole_file()
    }

    /// The open file handle and `(offset, size)` byte window backing these lazy file bytes while
    /// they remain unread on disk; `None` for in-memory or already-materialized bytes.
    ///
    /// # Guarantees
    ///
    /// - Returns `Some(Ok((file, offset, size)))` only without reading or materializing the
    ///   bytes, and only while they remain backed by an unread file window on disk; returns
    ///   `None` for in-memory or already-materialized bytes.
    /// - `size` is the [`len`](Self::len) of the bytes, also after [`set_len`](Self::set_len)
    ///   shortens them.
    /// - Returns `Some(Err(err))` when the bytes are backed by an unread file window whose
    ///   underlying file descriptor could not be opened or duplicated.
    #[cfg(feature = "std")]
    pub fn file_window(&self) -> Option<std::io::Result<(std::fs::File, u64, u64)>> {
        self.accessor.file_window()
    }
}

impl Bytes {
    /// The bytes of a [`bytes::Bytes`], read where they lie until written, as
    /// [`from_shared`](Self::from_shared) makes them; the first write copies them into memory
    /// from `allocator` rather than the global allocator's.
    ///
    /// # Guarantees
    ///
    /// - [`try_into_vec`](Self::try_into_vec) never succeeds on the result, and never copies.
    #[cfg(feature = "shared-bytes")]
    pub fn from_shared_in(
        bytes: bytes::Bytes,
        property: AllocationProperty,
        allocator: &'static dyn BufferAllocator,
    ) -> Self {
        let provider =
            super::shared_bytes::SharedBytesMemoryProvider::new_in(bytes, property, allocator);
        Self {
            accessor: Accessor::from_whole_provider(Box::new(provider)),
        }
    }

    /// No bytes, with room for `capacity` bytes from `allocator` rounded up to a multiple of
    /// `align`, the first aligned to `align`.
    ///
    /// Clones, splits and growth of the result get their memory from `allocator` too: any
    /// alignment it gives, unlike the global allocator's 16-byte limit, though a large one may
    /// cost an arena padding.
    ///
    /// # Guarantees
    ///
    /// - [`try_into_vec`](Self::try_into_vec) never succeeds on the result: a `Vec` frees its
    ///   memory with the global allocator.
    /// - A capacity of zero allocates nothing.
    ///
    /// # Errors
    ///
    /// [`AllocationError::OutOfMemory`] when `allocator` has no memory for `capacity` bytes at
    /// `align`, `align` is not a power of two, or `capacity` is too large for a layout.
    pub fn with_capacity_in(
        allocator: &'static dyn BufferAllocator,
        capacity: usize,
        align: usize,
    ) -> Result<Self, AllocationError> {
        let provider = AllocatorMemoryProvider::with_capacity(allocator, capacity, align)?;
        Ok(Self {
            accessor: Accessor {
                provider: Memory::Allocator(provider),
                len: 0,
            },
        })
    }

    /// `len` zeroed bytes from `allocator`, as [`with_capacity_in`](Self::with_capacity_in).
    ///
    /// # Errors
    ///
    /// As [`with_capacity_in`](Self::with_capacity_in).
    pub fn zeroed_in(
        allocator: &'static dyn BufferAllocator,
        len: usize,
        align: usize,
    ) -> Result<Self, AllocationError> {
        let mut bytes = Self::with_capacity_in(allocator, len, align)?;
        bytes.spare_capacity_mut()[..len].fill(MaybeUninit::new(0));
        // SAFETY: the first `len` bytes were zeroed.
        unsafe { bytes.set_len(len) };
        Ok(bytes)
    }

    /// A copy of `data` in memory from `allocator`, as
    /// [`with_capacity_in`](Self::with_capacity_in).
    ///
    /// # Errors
    ///
    /// As [`with_capacity_in`](Self::with_capacity_in).
    pub fn from_slice_in(
        allocator: &'static dyn BufferAllocator,
        data: &[u8],
        align: usize,
    ) -> Result<Self, AllocationError> {
        let mut bytes = Self::with_capacity_in(allocator, data.len(), align)?;
        bytes.spare_capacity_mut()[..data.len()].write_copy_of_slice(data);
        // SAFETY: the first `data.len()` bytes were copied from `data`.
        unsafe { bytes.set_len(data.len()) };
        Ok(bytes)
    }

    /// No bytes, with room for `capacity` bytes from the global allocator rounded up to a
    /// multiple of `align`, the first aligned to `align`.
    ///
    /// Write the data into [`spare_capacity_mut`](Self::spare_capacity_mut), then call
    /// [`set_len`](Self::set_len). Unlike [`with_capacity_in`](Self::with_capacity_in), the
    /// memory is handed over to a `Vec` of elements at `align` by
    /// [`try_into_vec`](Self::try_into_vec), without a copy.
    ///
    /// # Errors
    ///
    /// - [`AllocationError::UnsupportedOperation`] when `align` is above 16 bytes, `u128`'s
    ///   alignment.
    /// - [`AllocationError::OutOfMemory`] when `align` is not a power of two, or `capacity` is
    ///   too large for a layout.
    ///
    /// The process aborts, as with `Vec`, when the global allocator has no memory.
    pub fn with_capacity(capacity: usize, align: usize) -> Result<Self, AllocationError> {
        if align > MAX_ALIGN_BYTES {
            return Err(AllocationError::UnsupportedOperation);
        }
        Ok(Self {
            accessor: Accessor {
                provider: Memory::global(capacity, align)?,
                len: 0,
            },
        })
    }

    /// The bytes of `f(0)`, `f(1)`, ..., `f(n - 1)`, in memory from `allocator` at `E`'s
    /// alignment, as [`with_capacity_in`](Self::with_capacity_in), each written once without
    /// zeroing the memory first.
    ///
    /// # Errors
    ///
    /// As [`with_capacity_in`](Self::with_capacity_in); a size that overflows a `usize` is
    /// [`AllocationError::OutOfMemory`].
    pub fn from_fn_in<E, F>(
        allocator: &'static dyn BufferAllocator,
        n: usize,
        f: F,
    ) -> Result<Self, AllocationError>
    where
        E: bytemuck::NoUninit,
        F: FnMut(usize) -> E,
    {
        let size = n
            .checked_mul(size_of::<E>())
            .ok_or(AllocationError::OutOfMemory)?;
        let mut bytes = Self::with_capacity_in(allocator, size, align_of::<E>())?;
        bytes.write_from_fn(n, f);
        Ok(bytes)
    }

    /// The bytes of `f(0)`, `f(1)`, ..., `f(n - 1)`, in memory from the global allocator: the
    /// bytes [`from_elems`](Self::from_elems) makes of the collected elements, without the
    /// intermediate `Vec`.
    ///
    /// # Panics
    ///
    /// When the size overflows a `usize`, or `E`'s alignment is above 16 bytes.
    pub fn from_fn<E, F>(n: usize, f: F) -> Self
    where
        E: bytemuck::NoUninit,
        F: FnMut(usize) -> E,
    {
        let size = n.checked_mul(size_of::<E>()).expect("size overflows usize");
        let mut bytes = Self::with_capacity(size, align_of::<E>())
            .unwrap_or_else(|err| panic!("failed to allocate {size} bytes: {err}"));
        bytes.write_from_fn(n, f);
        bytes
    }

    /// No bytes, with room for `capacity` bytes in the same memory as these: the same
    /// allocator, or the global allocator when this memory has none of its own to allocate
    /// from, a file's or a device's for instance, as [`with_capacity`](Self::with_capacity).
    ///
    /// Use it for the output of an operation, so that it stays in the memory of its input.
    ///
    /// # Errors
    ///
    /// [`AllocationError::OutOfMemory`] when the memory has no room for `capacity` bytes, or
    /// `align` is not a power of two. Global memory aligned above 16 bytes is zeroed memory of
    /// its own alignment.
    pub fn with_capacity_like(
        &self,
        capacity: usize,
        align: usize,
    ) -> Result<Self, AllocationError> {
        Ok(Self {
            accessor: Accessor {
                provider: self.accessor.provider.allocate_like(capacity, align)?,
                len: 0,
            },
        })
    }

    /// The bytes of `f(0)`, `f(1)`, ..., `f(n - 1)`, at `E`'s alignment in the same memory as
    /// these, as [`with_capacity_like`](Self::with_capacity_like). Global memory is handed
    /// over to a `Vec` without a copy, as [`from_fn`](Self::from_fn)'s is.
    ///
    /// # Errors
    ///
    /// As [`with_capacity_like`](Self::with_capacity_like); a size that overflows a `usize` is
    /// [`AllocationError::OutOfMemory`].
    pub fn from_fn_like<E, F>(&self, n: usize, f: F) -> Result<Self, AllocationError>
    where
        E: bytemuck::NoUninit,
        F: FnMut(usize) -> E,
    {
        let size = n
            .checked_mul(size_of::<E>())
            .ok_or(AllocationError::OutOfMemory)?;
        let mut bytes = self.with_capacity_like(size, align_of::<E>())?;
        bytes.write_from_fn(n, f);
        Ok(bytes)
    }

    /// The memory past the bytes, from [`len`](Self::len) to the
    /// [`capacity`](Self::capacity), none of it initialized as far as the bytes know.
    ///
    /// Write data here, then call [`set_len`](Self::set_len) to make it part of the bytes.
    /// Shared memory is copied first, lazy memory materialized.
    ///
    /// # Panics
    ///
    /// When the memory can't be written on the host.
    pub fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        let len = self.accessor.len;
        // SAFETY: the bytes past `len` are not part of the initialized bytes, so writing
        // uninitialized values there breaks nothing.
        let memory = unsafe { writable(&mut *self.accessor.provider) };
        &mut memory[len..]
    }

    /// Sets how many bytes there are.
    ///
    /// # Safety
    ///
    /// - `len` is at most [`capacity`](Self::capacity).
    /// - The first `len` bytes are initialized, by writes to
    ///   [`spare_capacity_mut`](Self::spare_capacity_mut) for instance.
    pub unsafe fn set_len(&mut self, len: usize) {
        debug_assert!(
            len <= self.capacity(),
            "the length should be at most the capacity"
        );
        self.accessor.len = len;
    }

    /// Writes `f(0)`, ..., `f(n - 1)` into the spare capacity, and adds them to the length.
    ///
    /// # Assumptions
    ///
    /// - The bytes are empty, so the elements start aligned, and their spare capacity holds `n`
    ///   elements.
    ///
    /// # Panics
    ///
    /// When the spare capacity is too small, which breaks the Assumption above.
    fn write_from_fn<E, F>(&mut self, n: usize, mut f: F)
    where
        E: bytemuck::NoUninit,
        F: FnMut(usize) -> E,
    {
        debug_assert_eq!(
            self.len(),
            0,
            "the elements should start at an aligned offset"
        );
        let spare = self.spare_capacity_mut();
        assert!(
            spare.len() >= n * size_of::<E>(),
            "the spare capacity should hold the elements"
        );
        let ptr = spare.as_mut_ptr().cast::<E>();
        debug_assert!(
            ptr.is_aligned(),
            "the memory should be aligned for the elements"
        );
        for i in 0..n {
            // SAFETY: the spare capacity holds `n` elements, and the pointer is aligned to `E`.
            // When `f` panics, the length is unchanged, and `E` is `Copy`, so nothing leaks.
            unsafe { ptr.add(i).write(f(i)) };
        }
        // SAFETY: the first `n * size_of::<E>()` bytes are now initialized.
        unsafe { self.set_len(n * size_of::<E>()) };
    }
}

impl Bytes {
    /// The memory the bytes lie in.
    pub(crate) fn memory(&self) -> &Memory {
        &self.accessor.provider
    }

    /// What the memory is, without reading it.
    pub(crate) fn facts(&self) -> MemoryFacts {
        self.accessor.facts()
    }
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.accessor.read()
    }
}

impl DerefMut for Bytes {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.accessor.read_mut()
    }
}

impl core::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Debug::fmt(&self.accessor, f)
    }
}

impl serde::Serialize for Bytes {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serde_bytes::serialize(&**self, serializer)
    }
}

impl<'de> serde::Deserialize<'de> for Bytes {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[cold]
        fn too_large<E: serde::de::Error>(len: usize, align: usize) -> E {
            // max_length = largest multiple of align that is <= isize::MAX
            // align is a power of 2, hence a multiple has the lower bits unset. Mask them off to find the largest multiple
            let max_length = (isize::MAX as usize) & !(align - 1);
            E::custom(core::format_args!(
                "length too large: {len}. Expected at most {max_length} bytes"
            ))
        }

        // TODO: we can possibly avoid one copy here by deserializing into an existing, correctly aligned, slice of bytes.
        // We might not be able to predict the length of the data, hence it's far more convenient to let `Vec` handle the growth and re-allocations.
        let data: Vec<u8> = serde_bytes::deserialize(deserializer)?;
        // When deserializing, we over-align the data. This saves us from having to encode the alignment (which is platform-dependent in any case).
        // If we had more context information here, we could enforce some (smaller) alignment per data type. But this information is only available
        // in `TensorData`. Moreover it depends on the Deserializer there whether the datatype or data comes first.
        let len = data.len();
        let accessor = Accessor::from_elems(data)
            .aligned_at_least(MAX_ALIGN_BYTES)
            .map_err(|_| too_large(len, MAX_ALIGN_BYTES))?;
        Ok(Self { accessor })
    }
}

impl Clone for Bytes {
    fn clone(&self) -> Self {
        Self {
            accessor: self.accessor.duplicate(),
        }
    }
}

impl PartialEq for Bytes {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for Bytes {}

/// The memory of a [`Bytes`]: its provider, and how many of its bytes are initialized.
/// Reads and writes them as an [`AccessPolicy`] allows, and splits, grows and hands them
/// over.
struct Accessor {
    provider: Memory,
    /// How many bytes, from the first, are initialized.
    len: usize,
}

impl Accessor {
    /// All of `provider`'s memory, initialized.
    pub fn from_whole_provider(provider: Box<dyn MemoryProvider>) -> Self {
        Self {
            len: provider.facts().capacity_bytes,
            provider: provider.into(),
        }
    }

    /// The bytes of `elems`, their memory taken over.
    pub fn from_elems<E: bytemuck::NoUninit + Send + Sync>(elems: Vec<E>) -> Self {
        let len = core::mem::size_of_val(elems.as_slice());
        Self {
            provider: Memory::Native(NativeMemoryProvider::from_elems(elems)),
            len,
        }
    }

    /// `bytes` at [`MAX_ALIGN_BYTES`]: a `Vec<u8>` is laid out at alignment 1, so they are
    /// copied.
    pub fn from_bytes_vec(bytes: Vec<u8>) -> Self {
        Self::from_elems(bytes)
            .aligned_at_least(MAX_ALIGN_BYTES)
            .expect("bytes in memory should fit a layout at MAX_ALIGN_BYTES")
    }

    /// The same bytes, copied when the memory's first byte is aligned to less than `align`.
    pub fn aligned_at_least(self, align: usize) -> Result<Self, AllocationError> {
        if self.facts().align_bytes >= align {
            return Ok(self);
        }
        Self::copy_of(self.read(), align)
    }

    /// The initialized bytes, reached as `policy` allows.
    pub fn access(&self, policy: AccessPolicy) -> Result<&[u8], AccessError> {
        let memory = self.provider.provide(policy)?;
        // SAFETY: the first `len` bytes are initialized.
        Ok(unsafe { initialized(&memory[..self.len]) })
    }

    /// The initialized bytes, reached for writing as `policy` allows.
    pub fn access_mut(&mut self, policy: AccessPolicy) -> Result<&mut [u8], AccessError> {
        // SAFETY: only initialized bytes are lent, so only initialized bytes are written.
        let memory = unsafe { self.provider.provide_mut(policy) }?;
        // SAFETY: the first `len` bytes are initialized.
        Ok(unsafe { initialized_mut(&mut memory[..self.len]) })
    }

    /// The initialized bytes, for writing, materialized or copied if they have to be.
    pub fn read_mut(&mut self) -> &mut [u8] {
        self.access_mut(AccessPolicy::allow_copy())
            .expect("the bytes should be writable on the host")
    }

    /// [`Bytes::split`].
    pub fn split(
        self,
        offset: usize,
        policy: SplitPolicy,
    ) -> Result<(Bytes, Bytes), (Bytes, SplitError)> {
        if offset > self.len {
            return Err((self.into_bytes(), SplitError::InvalidOffset));
        }
        match policy {
            SplitPolicy::Shared => Ok(self.split_shared_at(offset)),
            SplitPolicy::Owned => self.split_owned_at(offset),
        }
    }

    /// [`Bytes::view`].
    pub fn view(&self, start: usize, end: usize) -> Result<Bytes, ViewError> {
        if start > end || end > self.len {
            return Err(ViewError::InvalidRange);
        }
        let provider = self
            .provider
            .view(start, end)
            .ok_or(ViewError::Unsupported)?;
        Ok(Self {
            provider: provider.into(),
            len: end - start,
        }
        .into_bytes())
    }

    /// [`Bytes::into_shared`].
    pub fn into_shared(self) -> Bytes {
        Self::shared(SharedWindow::from_bytes(self.into_bytes())).into_bytes()
    }

    /// The same bytes, sharing the memory when the provider can, copied otherwise.
    pub fn duplicate(&self) -> Self {
        match self.provider.duplicate() {
            Some(provider) => Self {
                provider: provider.into(),
                len: self.len,
            },
            // The copy stays in the same memory, the same arena for instance.
            None => self
                .copy_like(self.read())
                .unwrap_or_else(|err| panic!("failed to clone {} bytes: {err}", self.len)),
        }
    }

    /// [`Bytes::copy_into`].
    pub fn copy_into(&self, other: &mut Self) {
        assert_eq!(
            other.len, self.len,
            "the bytes copied into should be as long as the bytes copied"
        );
        let buf = other.read_mut();
        // SAFETY: `buf` is `self.len` bytes long, all of them initialized here.
        unsafe { self.provider.copy_into(buf) }
    }

    /// [`Bytes::extend_from_byte_slice_aligned`].
    pub fn extend(&mut self, bytes: &[u8], align: usize) {
        self.reserve(bytes.len(), align);
        let start = self.len;
        // SAFETY: only the initialized bytes of `bytes` are written.
        let memory = unsafe { writable(&mut *self.provider) };
        memory[start..start + bytes.len()].write_copy_of_slice(bytes);
        self.len = start + bytes.len();
    }

    /// [`Bytes::try_into_vec`].
    pub fn try_into_vec<E: bytemuck::CheckedBitPattern + bytemuck::NoUninit>(
        mut self,
    ) -> Result<Vec<E>, Bytes> {
        let Ok(memory) = self.access(AccessPolicy::allow_copy()) else {
            return Err(self.into_bytes());
        };
        let Ok(elems) = bytemuck::checked::try_cast_slice::<u8, E>(memory) else {
            return Err(self.into_bytes());
        };
        let length = elems.len();
        let facts = self.facts();
        let Some(capacity) = facts.capacity_bytes.checked_div(size_of::<E>()) else {
            return Err(self.into_bytes());
        };
        // `Vec` frees its memory with the layout of `capacity` elements of `E`: the memory
        // must have been given out with that layout.
        if capacity * size_of::<E>() != facts.capacity_bytes
            || facts.detach_align_bytes != Some(align_of::<E>())
        {
            return Err(self.into_bytes());
        }
        let Some(ptr) = self.provider.try_detach() else {
            return Err(self.into_bytes());
        };
        // SAFETY:
        // - the global allocator gave `ptr` out with a layout of `capacity_bytes` at
        //   `align_of::<E>()`, as the provider's facts report and the caller of
        //   `Bytes::from_provider` vouched for, which is the layout of `capacity` elements
        //   of `E`;
        // - `length` elements of `E` were read from the initialized bytes.
        Ok(unsafe { Vec::from_raw_parts(ptr.as_ptr().cast(), length, capacity) })
    }
}

impl Accessor {
    fn len(&self) -> usize {
        self.len
    }

    fn facts(&self) -> MemoryFacts {
        self.provider.facts()
    }

    /// The initialized bytes, materialized if they are lazy.
    fn read(&self) -> &[u8] {
        self.access(AccessPolicy::allow_copy())
            .expect("the bytes should be readable on the host")
    }

    /// [`Bytes::whole_file`].
    #[cfg(feature = "std")]
    fn whole_file(&self) -> Option<&std::path::Path> {
        // The provider knows its window, not the length, which `Bytes::set_len` may shorten.
        if self.len != self.facts().capacity_bytes {
            return None;
        }
        let provider: &dyn core::any::Any = &*self.provider;
        provider
            .downcast_ref::<super::file::FileMemoryProvider>()?
            .whole_file()
    }

    /// [`Bytes::file_window`].
    #[cfg(feature = "std")]
    fn file_window(&self) -> Option<std::io::Result<(std::fs::File, u64, u64)>> {
        let provider: &dyn core::any::Any = &*self.provider;
        let window = provider
            .downcast_ref::<super::file::FileMemoryProvider>()?
            .file_window()?;
        // The provider knows its window, not the length, which `Bytes::set_len` may shorten.
        Some(window.map(|(file, offset, size)| (file, offset, size.min(self.len as u64))))
    }

    /// A copy of `data` in the global allocator, its first byte aligned to `align`.
    fn copy_of(data: &[u8], align: usize) -> Result<Self, AllocationError> {
        Ok(Self {
            provider: Memory::copy_global(data, align)?,
            len: data.len(),
        })
    }

    /// A copy of `data` in the same memory as these bytes, at their alignment.
    fn copy_like(&self, data: &[u8]) -> Result<Self, AllocationError> {
        Ok(Self {
            provider: self.provider.copy_like(data, self.facts().align_bytes)?,
            len: data.len(),
        })
    }

    /// The bytes of `window`, shared.
    fn shared(window: SharedWindow) -> Self {
        Self {
            len: window.len_bytes,
            provider: Memory::Other(Box::new(SharedMemoryProvider::new(window))),
        }
    }

    /// These bytes, as [`Bytes`].
    fn into_bytes(self) -> Bytes {
        Bytes { accessor: self }
    }

    /// Splits in place, or shares the bytes behind an [`Arc`](alloc::sync::Arc): copies
    /// nothing.
    fn split_shared_at(mut self, offset: usize) -> (Bytes, Bytes) {
        let right_len = self.len - offset;
        match self.provider.split_at(offset) {
            Ok((left, right)) => (
                Self {
                    provider: left.into(),
                    len: offset,
                }
                .into_bytes(),
                Self {
                    provider: right.into(),
                    len: right_len,
                }
                .into_bytes(),
            ),
            Err(_) => self.shared_halves_at(offset),
        }
    }

    /// Hands the memory over to a `Vec` to split, or copies each half.
    fn split_owned_at(self, offset: usize) -> Result<(Bytes, Bytes), (Bytes, SplitError)> {
        self.try_into_vec::<u8>().map_or_else(
            |bytes| bytes.accessor.copy_halves_at(offset),
            |vec| Ok(halves_of(vec, offset)),
        )
    }

    /// The bytes shared behind an [`Arc`](alloc::sync::Arc), as two windows split at
    /// `offset`.
    fn shared_halves_at(self, offset: usize) -> (Bytes, Bytes) {
        let window = SharedWindow::from_bytes(self.into_bytes());
        let left = window.window(0, offset);
        let right = window.window(offset, window.len_bytes);
        (
            Self::shared(left).into_bytes(),
            Self::shared(right).into_bytes(),
        )
    }

    /// Each half copied into memory of its own, at the bytes' alignment, in the same memory
    /// as the bytes: the same arena for instance.
    fn copy_halves_at(self, offset: usize) -> Result<(Bytes, Bytes), (Bytes, SplitError)> {
        let Ok(data) = self.access(AccessPolicy::allow_copy()) else {
            return Err((self.into_bytes(), SplitError::Unreadable));
        };
        match (
            self.copy_like(&data[..offset]),
            self.copy_like(&data[offset..]),
        ) {
            (Ok(left), Ok(right)) => Ok((left.into_bytes(), right.into_bytes())),
            // The memory has no room for the copies.
            _ => Err((self.into_bytes(), SplitError::Unsupported)),
        }
    }

    /// Makes room for `additional` bytes past the length, at `align` at least: growing the
    /// memory to twice its capacity at least, or moving it into new memory like it when it
    /// can't grow.
    fn reserve(&mut self, additional: usize, align: usize) {
        let capacity = self.facts().capacity_bytes;
        if additional <= capacity - self.len {
            return;
        }
        let required = self
            .len
            .checked_add(additional)
            .expect("the extended length should fit in a usize");
        let grown = required
            .max(capacity * 2)
            .max(align)
            .next_multiple_of(align);
        if self.provider.grow(grown, align).is_err() {
            self.reallocate(grown, align);
        }
    }

    /// Moves the bytes into new memory like theirs, the same arena for instance, of `capacity`
    /// bytes at `align`.
    ///
    /// # Panics
    ///
    /// When `align` is not a power of two, or the memory has no room for `capacity` bytes at
    /// it.
    fn reallocate(&mut self, capacity: usize, align: usize) {
        let mut provider = self
            .provider
            .allocate_like(capacity, align)
            .unwrap_or_else(|err| {
                panic!(
                    "a grown allocation's layout should be valid, and its memory have room for \
                     {capacity} bytes: {err}"
                )
            });
        // SAFETY: only the initialized bytes below `len` are written.
        let memory = unsafe { writable(&mut *provider) };
        memory[..self.len].write_copy_of_slice(self.read());
        self.provider = provider;
    }
}

impl core::fmt::Debug for Accessor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let data = self.read();
        let preview = core::fmt::from_fn(|f| match data.len() > PREVIEW_COUNT {
            true => f
                .debug_list()
                .entries(&data[..PREVIEW_COUNT])
                .entry(&"...")
                .finish(),
            false => f.debug_list().entries(data).finish(),
        });
        f.debug_struct("Bytes")
            .field("data", &preview)
            .field("len", &self.len)
            .finish()
    }
}

/// The whole memory of `provider`, for writing, copied first if it has to be.
///
/// # Safety
///
/// The caller writes only initialized bytes into the memory.
unsafe fn writable(provider: &mut dyn MemoryProvider) -> &mut [MaybeUninit<u8>] {
    // SAFETY: the caller writes only initialized bytes.
    unsafe { provider.provide_mut(AccessPolicy::allow_copy()) }
        .expect("the bytes should be writable on the host")
}

/// How many bytes `Debug` lists before it elides the rest.
const PREVIEW_COUNT: usize = 3;

/// `vec`'s bytes before `offset`, in its memory, and from it, copied into memory of their
/// own.
fn halves_of(mut vec: Vec<u8>, offset: usize) -> (Bytes, Bytes) {
    let right = vec.split_off(offset);
    (Bytes::from_elems(vec), Bytes::from_elems(right))
}

// The type is no-std; its tests need std (test_log, std collections).
#[cfg(all(test, feature = "std"))]
mod tests {
    use super::super::unreadable::UnreadableMemoryProvider;
    use super::{AllocationError, Bytes, SplitError, SplitPolicy, ViewError};
    use alloc::{vec, vec::Vec};

    #[test]
    fn zeroed_aligned_bytes_are_zeroed_and_aligned() {
        let bytes = Bytes::zeroed_aligned(3 * 4096, 64 * 1024).unwrap();
        assert_eq!(bytes.len(), 3 * 4096);
        assert_eq!(bytes.as_ptr() as usize % (64 * 1024), 0);
        assert!(bytes.iter().all(|&byte| byte == 0));
    }

    #[test]
    fn a_copy_of_zeroed_aligned_bytes_keeps_their_alignment() {
        let mut bytes = Bytes::zeroed_aligned(2 * 4096, 64 * 1024).unwrap();
        bytes[1] = 7;
        let copy = bytes.clone();
        assert_eq!(copy.as_ptr() as usize % (64 * 1024), 0);
        assert_eq!(&copy[..], &bytes[..]);
    }

    #[test]
    fn extending_zeroed_aligned_bytes_keeps_their_alignment() {
        let mut bytes = Bytes::zeroed_aligned(17, 64 * 1024).unwrap();
        bytes[16] = 7;
        bytes.extend_from_byte_slice(&[9]);
        assert_eq!(bytes.as_ptr() as usize % (64 * 1024), 0);
        assert_eq!(&bytes[16..], &[7, 9]);
    }

    #[test]
    fn zeroed_aligned_bytes_split_into_owned_halves() {
        let mut bytes = Bytes::zeroed_aligned(2 * 4096, 64 * 1024).unwrap();
        bytes[4096] = 7;
        let (_, second) = bytes.split(4096, SplitPolicy::Owned).unwrap();
        assert_eq!(second[0], 7);
    }

    #[test]
    fn zeroed_aligned_bytes_may_be_empty() {
        let bytes = Bytes::zeroed_aligned(0, 64 * 1024).unwrap();
        assert!(bytes.is_empty());
        assert_eq!(bytes.as_ptr() as usize % (64 * 1024), 0);
    }

    #[test]
    fn zeroed_aligned_bytes_refuse_an_alignment_off_a_power_of_two() {
        assert_eq!(
            Bytes::zeroed_aligned(16, 3).unwrap_err(),
            AllocationError::OutOfMemory
        );
    }

    const _CONST_ASSERTS: fn() = || {
        fn test_send<T: Send>() {}
        fn test_sync<T: Sync>() {}
        test_send::<Bytes>();
        test_sync::<Bytes>();
    };

    #[test_log::test]
    fn serialized_bytes_deserialize_equal() {
        for bytes in [
            Bytes::from_elems::<i32>(vec![]),
            Bytes::from_elems(vec![0xdead, 0xbeaf]),
        ] {
            let serialized = rmp_serde::to_vec(&bytes).expect("bytes should serialize");
            let deserialized: Bytes =
                rmp_serde::from_slice(&serialized).expect("serialized bytes should deserialize");
            assert_eq!(bytes, deserialized);
        }
    }

    #[test_log::test]
    fn whole_file_returns_none_for_heap_bytes() {
        let bytes = Bytes::from_elems(vec![1u8, 2, 3, 4]);
        assert!(bytes.whole_file().is_none());
    }

    #[test_log::test]
    fn from_static_reads_the_static_bytes() {
        static DATA: &[u8] = &[1, 2, 3, 4];
        let bytes = Bytes::from_static(DATA);
        assert_eq!(&bytes[..], DATA);
    }

    #[test_log::test]
    fn writing_from_static_bytes_does_not_affect_clones() {
        static DATA: &[u8] = &[1, 2, 3, 4];
        let bytes = Bytes::from_static(DATA);
        let mut clone = bytes.clone();
        clone[0] = 9;
        assert_eq!((&bytes[..], &clone[..]), (DATA, &[9, 2, 3, 4][..]));
    }

    #[test_log::test]
    fn a_vec_of_zero_sized_elements_is_refused() {
        let bytes = Bytes::from_elems::<u8>(vec![0, 1, 2, 3]);
        assert!(bytes.try_into_vec::<[u8; 0]>().is_err());
    }

    #[test_log::test]
    fn a_capacity_of_no_whole_number_of_elements_is_refused() {
        let mut elems = Vec::with_capacity(6);
        elems.extend_from_slice(&[0u8, 1, 2, 3]);
        let capacity = elems.capacity();
        let bytes = Bytes::from_elems(elems);
        // A `Vec` asked for 6 most likely holds 6; one that rounded up to a multiple of 4
        // leaves nothing to refuse.
        if capacity % 4 != 0 {
            assert!(bytes.try_into_vec::<[u8; 4]>().is_err());
        }
    }

    #[test_log::test]
    fn a_vec_of_another_alignment_is_refused() {
        let bytes = Bytes::from_elems::<u8>(vec![0, 1, 2, 3]);
        assert!(bytes.try_into_vec::<u16>().is_err());
    }

    #[test_log::test]
    fn a_length_of_no_whole_number_of_elements_is_refused() {
        let bytes = Bytes::from_elems::<u8>(vec![0, 1, 2, 3]);
        assert!(bytes.try_into_vec::<[u8; 3]>().is_err());
    }

    #[test_log::test]
    fn a_vec_of_the_same_alignment_takes_the_memory_over() {
        let bytes = Bytes::from_elems::<u8>(vec![0, 1, 2, 3]);
        let vec = bytes
            .try_into_vec::<[u8; 2]>()
            .expect("elements of the bytes' alignment should take the memory over");
        assert_eq!(vec, &[[0, 1], [2, 3]]);
    }

    #[test_log::test]
    fn from_bytes_vec_bytes_turn_into_a_vec_at_max_align() {
        for _ in 0..64 {
            let bytes = Bytes::from_bytes_vec(vec![0u8; 16]);
            let vec: Vec<u128> = bytes
                .try_into_vec::<u128>()
                .expect("bytes at MAX_ALIGN_BYTES should turn into a Vec<u128>");
            assert_eq!(vec.len(), 1);
        }
    }

    #[test_log::test]
    fn extending_appends_the_bytes() {
        let mut bytes = Bytes::from_elems(vec![42u8; 4]);
        bytes.extend_from_byte_slice(&[0, 1, 2, 3]);
        assert_eq!(bytes[..], [42, 42, 42, 42, 0, 1, 2, 3][..]);
    }

    #[test_log::test]
    fn extending_keeps_an_alignment_a_vec_takes_over() {
        let mut bytes = Bytes::from_elems(vec![42u128]);
        let appended = 7u128.to_ne_bytes();
        bytes.extend_from_byte_slice(&appended);
        let vec = bytes.try_into_vec::<u128>().unwrap();
        assert_eq!(vec, [42u128, 7]);
    }

    #[test_log::test]
    fn many_small_extensions_grow_the_memory() {
        let mut bytes = Bytes::from_elems::<u8>(vec![]);
        for i in 0u8..=255 {
            bytes.extend_from_byte_slice(&[i]);
        }
        assert_eq!(bytes.len(), 256);
        assert_eq!((bytes[0], bytes[255]), (0, 255));
    }

    #[test_log::test]
    #[should_panic(expected = "layout should be valid")]
    fn an_extension_off_a_power_of_two_panics() {
        Bytes::from_elems::<u8>(vec![]).extend_from_byte_slice_aligned(&[1], 3);
    }

    #[test_log::test]
    fn a_shared_split_holds_each_half() {
        let bytes = Bytes::from_elems(vec![0u8, 1, 2, 3, 4, 5, 6, 7]);
        let (left, right) = bytes.split(4, SplitPolicy::Shared).unwrap();
        assert_eq!(
            (&left[..], &right[..]),
            (&[0, 1, 2, 3][..], &[4, 5, 6, 7][..])
        );
    }

    #[test_log::test]
    fn a_split_at_zero_leaves_the_left_half_empty() {
        let bytes = Bytes::from_elems(vec![10u8, 20, 30, 40]);
        let (left, right) = bytes.split(0, SplitPolicy::Shared).unwrap();
        assert_eq!((left.len(), &right[..]), (0, &[10, 20, 30, 40][..]));
    }

    #[test_log::test]
    fn a_split_at_the_length_leaves_the_right_half_empty() {
        let bytes = Bytes::from_elems(vec![10u8, 20, 30, 40]);
        let (left, right) = bytes.split(4, SplitPolicy::Owned).unwrap();
        assert_eq!((&left[..], right.len()), (&[10, 20, 30, 40][..], 0));
    }

    #[test_log::test]
    fn a_split_past_the_length_is_refused() {
        let bytes = Bytes::from_elems(vec![10u8, 20, 30, 40]);
        let refused = bytes.split(5, SplitPolicy::Shared).unwrap_err();
        assert!(matches!(refused, (_, SplitError::InvalidOffset)));
    }

    /// Lazy memory an owned split copies and that fails to read is an error, not a panic.
    #[test_log::test]
    fn an_owned_split_of_unreadable_bytes_hands_them_back() {
        let split = UnreadableMemoryProvider::bytes().split(2, SplitPolicy::Owned);
        assert!(matches!(split, Err((_, SplitError::Unreadable))));
    }

    /// An owned split copies, so each half is written in place.
    #[test_log::test]
    fn native_memory_aligned_above_one_splits_owned() {
        let bytes = Bytes::from_elems(vec![0u32, 1, 2, 3]);
        let (mut left, mut right) = bytes.split(8, SplitPolicy::Owned).unwrap();
        left[0] = 9;
        right[0] = 8;
        assert_eq!(&left[..], &[9, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(&right[..], &[8, 0, 0, 0, 3, 0, 0, 0]);
    }

    /// A plain heap allocation has no window, so a view is refused rather than copied.
    #[test_log::test]
    fn a_view_of_heap_memory_is_refused() {
        let bytes = Bytes::from_elems(vec![0u8, 1, 2, 3, 4, 5, 6, 7]);
        assert!(matches!(bytes.view(2, 5), Err(ViewError::Unsupported)));
    }

    #[test_log::test]
    fn a_view_past_the_length_is_refused() {
        let bytes = Bytes::from_elems(vec![10u8, 20, 30, 40]);
        assert!(matches!(bytes.view(0, 5), Err(ViewError::InvalidRange)));
    }

    #[test_log::test]
    fn a_view_ending_before_its_start_is_refused() {
        let bytes = Bytes::from_elems(vec![10u8, 20, 30, 40]);
        assert!(matches!(bytes.view(3, 1), Err(ViewError::InvalidRange)));
    }

    #[test_log::test]
    fn copy_into_copies_the_bytes() {
        let source = Bytes::from_elems(vec![1u8, 2, 3]);
        let mut target = Bytes::from_elems(vec![0u8; 3]);
        source.copy_into(&mut target);
        assert_eq!(&target[..], &[1, 2, 3]);
    }

    /// Spare capacity is not initialized, so a longer target would read past the bytes.
    #[test_log::test]
    #[should_panic(expected = "as long as the bytes copied")]
    fn copy_into_longer_bytes_panics() {
        let mut elems = Vec::with_capacity(64);
        elems.push(1u8);
        let source = Bytes::from_elems(elems);
        let mut target = Bytes::from_elems(vec![0u8; 32]);
        source.copy_into(&mut target);
    }
}
