use alloc::sync::Arc;
use cubecl_common::{device::ServiceId, device_handle::DeviceHandle};
use cubecl_environment::{stream::StreamId, sync::Mutex};
use cubecl_zspace::{Shape, Strides};

use crate::{
    memory_management::{
        ManagedMemoryBinding, ManagedMemoryHandle, ManagedMemoryId, WeakMemoryBinding,
    },
    server::{CopyDescriptor, IoError, PeerAccess, Server, ServerError, TensorMapBinding},
};
use cubecl_environment::backtrace::BackTrace;

/// How two handles' bytes relate within one allocation. Handles over different allocations are
/// [`Disjoint`](Overlap::Disjoint), even two imports of the same host memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overlap {
    /// No byte of one allocation in common.
    Disjoint,
    /// The same bytes.
    Same,
    /// Some bytes in common, but not all.
    Partial,
}

/// Server handle containing the [memory handle](crate::server::Handle).
pub struct Handle {
    /// Memory handle.
    pub memory: ManagedMemoryHandle,
    /// The service whose memory this handle addresses. A client checks it
    /// before handing the handle to its device: memory coordinates mean
    /// nothing on another device, and reading them there is not an error
    /// but garbage.
    pub service: ServiceId,
    /// Memory offset in bytes.
    pub offset_start: Option<u64>,
    /// Memory offset in bytes.
    pub offset_end: Option<u64>,
    /// The stream where the data was created.
    pub stream: StreamId,
    /// Length of the underlying buffer ignoring offsets
    pub size: u64,
    /// The address kernels on other devices bind this memory at, once the
    /// owning client [shared](crate::client::Client::share_with_peers) it.
    pub peer: Option<PeerMemory>,
    /// Shared by this handle and its clones, and by nothing else: the
    /// runtime's own references go through `memory` or a binding, so what
    /// [`can_mut`](Self::can_mut) counts does not depend on how far the
    /// device thread has got.
    holders: Arc<()>,
}

/// Memory one device lets kernels on the other devices of its runtime bind.
///
/// It holds the address the owning device resolved for the allocation, and a
/// binding that keeps the allocation in place there: a bound allocation is
/// never freed, handed out again or relocated, so the address stays valid for
/// as long as any clone lives.
///
/// Nothing orders the accesses. A kernel on another device reads whatever the
/// memory holds when it runs, and its writes land whenever they land. Callers
/// order them by synchronizing the devices, or by handing off inside the
/// kernels through system-scope atomics.
///
/// Failures cross over through it. The owner marks it when work that should
/// have written the memory failed, so a peer kernel reading it does not run on
/// stale bytes, and a peer kernel that failed to write it marks it and taints
/// the buffer on its owner, so a read there fails on the cause.
#[derive(Clone)]
pub struct PeerMemory {
    inner: Arc<PeerMemoryInner>,
}

struct PeerMemoryInner {
    /// Keeps the allocation in place on its device.
    pin: ManagedMemoryBinding,
    /// The device address of the allocation's first byte.
    address: u64,
    /// The device that owns the memory, which a peer's failure is reported to.
    owner: DeviceHandle<dyn Server>,
    /// The failure the memory carries, as far as peers are concerned.
    failure: Mutex<Option<ServerError>>,
}

impl PeerMemory {
    /// Memory at `address` on `owner`, held in place by `pin`.
    ///
    /// Only the owning client builds one, from the address its device
    /// resolved: a kernel dereferences the address as it is.
    pub(crate) fn new(
        pin: ManagedMemoryBinding,
        address: u64,
        owner: DeviceHandle<dyn Server>,
    ) -> Self {
        Self {
            inner: Arc::new(PeerMemoryInner {
                pin,
                address,
                owner,
                failure: Mutex::new(None),
            }),
        }
    }

    /// The device address of the allocation's first byte.
    pub fn address(&self) -> u64 {
        self.inner.address
    }

    /// The device that owns the memory.
    pub fn owner(&self) -> &DeviceHandle<dyn Server> {
        &self.inner.owner
    }

    /// The failure of the work that should have written the memory last, if it failed.
    pub fn failure(&self) -> Option<ServerError> {
        self.inner.failure.lock().clone()
    }

    /// The work that should have written the memory failed with `error`.
    pub fn fail(&self, error: ServerError) {
        *self.inner.failure.lock() = Some(error);
    }

    /// Work writing the memory was enqueued. Whether it carried a failure until now.
    pub fn repair(&self) -> bool {
        self.inner.failure.lock().take().is_some()
    }

    /// Whether this is the memory `binding` names.
    fn names(&self, binding: &BufferBinding) -> bool {
        self.inner.pin.id() == binding.memory.id()
    }
}

impl core::fmt::Debug for PeerMemory {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PeerMemory")
            .field("address", &format_args!("{:#x}", self.inner.address))
            .finish()
    }
}

impl core::fmt::Debug for Handle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Handle")
            .field("id", &self.memory)
            .field("service", &self.service)
            .field("offset_start", &self.offset_start)
            .field("offset_end", &self.offset_end)
            .field("stream", &self.stream)
            .field("size", &self.size)
            .field("peer", &self.peer)
            .finish()
    }
}

impl Clone for Handle {
    fn clone(&self) -> Self {
        Self {
            memory: self.memory.clone(),
            service: self.service,
            offset_start: self.offset_start,
            offset_end: self.offset_end,
            stream: self.stream,
            size: self.size,
            peer: self.peer.clone(),
            holders: self.holders.clone(),
        }
    }
}

impl Handle {
    /// Creates a new handle of the given size, with holders of its own:
    /// handles already over `id` do not count toward its
    /// [`can_mut`](Self::can_mut), nor it toward theirs.
    pub fn from_memory(
        id: ManagedMemoryHandle,
        service: ServiceId,
        stream: StreamId,
        size: u64,
    ) -> Self {
        Self {
            memory: id,
            service,
            offset_start: None,
            offset_end: None,
            stream,
            size,
            peer: None,
            holders: Arc::new(()),
        }
    }
    /// Creates a new handle of the given size.
    pub fn new(service: ServiceId, stream: StreamId, size: u64) -> Self {
        Self {
            memory: ManagedMemoryHandle::new(),
            service,
            offset_start: None,
            offset_end: None,
            stream,
            size,
            peer: None,
            holders: Arc::new(()),
        }
    }
    /// Checks whether the handle can be mutated in-place without affecting other computation.
    pub fn can_mut(&self) -> bool {
        Arc::strong_count(&self.holders) == 1
    }

    /// Returns the [`BufferBinding`] corresponding to the current handle.
    pub fn binding(self) -> BufferBinding {
        self.to_binding()
    }

    /// The [`BufferBinding`] for this handle, which stays where it is (see
    /// [`ManagedMemoryHandle::to_binding`]).
    #[doc(hidden)]
    pub fn to_binding(&self) -> BufferBinding {
        BufferBinding {
            memory: self.memory.to_binding(),
            service: self.service,
            offset_start: self.offset_start,
            offset_end: self.offset_end,
            stream: self.stream,
            size: self.size,
            peer: self.peer.clone(),
        }
    }

    /// Add to the current offset in bytes.
    pub fn offset_start(mut self, offset: u64) -> Self {
        if let Some(val) = &mut self.offset_start {
            *val += offset;
        } else {
            self.offset_start = Some(offset);
        }

        self
    }
    /// Add to the current offset in bytes.
    pub fn offset_end(mut self, offset: u64) -> Self {
        if let Some(val) = &mut self.offset_end {
            *val += offset;
        } else {
            self.offset_end = Some(offset);
        }

        self
    }

    /// Convert the [handle](Handle) into a [binding](Binding) with shape and stride metadata.
    pub fn copy_descriptor(
        self,
        shape: Shape,
        strides: Strides,
        elem_size: usize,
    ) -> CopyDescriptor {
        CopyDescriptor {
            shape,
            strides,
            elem_size,
            handle: self.binding(),
        }
    }
    /// How this handle's bytes relate to `other`'s, within one allocation.
    pub fn overlap(&self, other: &Self) -> Overlap {
        let bytes = |handle: &Self| {
            handle.offset_start.unwrap_or(0)..handle.size - handle.offset_end.unwrap_or(0)
        };
        let mine = bytes(self);
        let theirs = bytes(other);
        if self.memory.descriptor().id() != other.memory.descriptor().id()
            || mine.end <= theirs.start
            || theirs.end <= mine.start
        {
            Overlap::Disjoint
        } else if mine == theirs {
            Overlap::Same
        } else {
            Overlap::Partial
        }
    }
    /// Get the size of the handle, in bytes, accounting for offsets
    pub fn size_in_used(&self) -> u64 {
        self.size - self.offset_start.unwrap_or(0) - self.offset_end.unwrap_or(0)
    }
    /// Get the total size of the handle, in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }
}

/// A resource passed to a kernel function
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum KernelResource {
    /// Buffer resource
    Buffer(BufferBinding),
    /// Tensor map resource for CUDA
    TensorMap(TensorMapBinding),
    /// Memory shared with the other devices of the runtime, passed to a `Peer`
    /// parameter. The client binds it as a [`Buffer`](Self::Buffer) on the
    /// device it lives on, so a server only ever sees memory of another device
    /// here, bound at its address there.
    Peer(PeerBinding),
}

impl KernelResource {
    /// The buffer of this device the resource binds, or `None` for memory
    /// of another device.
    pub fn local_binding(&self) -> Option<&BufferBinding> {
        match self {
            KernelResource::Buffer(binding) => Some(binding),
            KernelResource::TensorMap(map) => Some(&map.binding),
            KernelResource::Peer(_) => None,
        }
    }
}

/// A buffer of another device, as a kernel binds it.
#[derive(Clone, Debug)]
pub struct PeerBinding {
    /// The buffer on its own device. Holding it keeps the memory in place
    /// until the server drops it, once the kernel binding it completed.
    binding: BufferBinding,
    /// The device address of the bound bytes, offsets applied.
    address: u64,
    required_access: PeerAccess,
}

impl PeerBinding {
    /// `binding` at the address its owner shared, or `None` when it was
    /// never shared, or the shared memory is not the memory it names.
    pub fn new(binding: BufferBinding, required_access: PeerAccess) -> Option<Self> {
        let peer = binding.peer.as_ref()?;
        if !peer.names(&binding) {
            return None;
        }
        let address = peer.address() + binding.offset_start.unwrap_or(0);
        Some(Self {
            binding,
            address,
            required_access,
        })
    }

    /// Access required by the kernel parameter's declared element type.
    pub fn required_access(&self) -> PeerAccess {
        self.required_access
    }

    /// The buffer on its own device.
    pub fn binding(&self) -> &BufferBinding {
        &self.binding
    }

    /// The memory shared with peers the buffer lives in.
    pub fn memory(&self) -> &PeerMemory {
        self.binding
            .peer
            .as_ref()
            .expect("a peer binding is built from shared memory")
    }

    /// The buffer on its own device, which keeps the memory in place.
    pub fn into_binding(self) -> BufferBinding {
        self.binding
    }

    /// The device address of the bound bytes, offsets applied.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// The bytes bound.
    pub fn size(&self) -> u64 {
        self.binding.size_in_used()
    }
}

/// A buffer binding represents a [Handle] that is bound to managed memory.
///
/// The memory used is known by the compute server.
/// A buffer binding is only valid after being initlized with [`super::Server::initialize_bindings`]
///
/// # Notes
///
/// A buffer binding is detached from a [`Handle`], meaning that is won't affect [`Handle::can_mut`].
#[derive(Clone, Debug)]
pub struct BufferBinding {
    /// The id of the handle the binding is bound to.
    pub memory: ManagedMemoryBinding,
    /// The service whose memory this binding addresses; see [`Handle::service`].
    pub service: ServiceId,
    /// Memory offset in bytes.
    pub offset_start: Option<u64>,
    /// Memory offset in bytes.
    pub offset_end: Option<u64>,
    /// The stream where the data was created.
    pub stream: StreamId,
    /// Length of the underlying buffer ignoring offsets
    pub size: u64,
    /// See [`Handle::peer`].
    pub peer: Option<PeerMemory>,
}

/// A [`BufferBinding`] that does not keep its memory reserved: what a record
/// of a buffer holds when holding the buffer would change what its pool may
/// reuse.
#[derive(Clone, Debug)]
pub struct WeakBufferBinding {
    memory: WeakMemoryBinding,
    service: ServiceId,
    offset_start: Option<u64>,
    offset_end: Option<u64>,
    stream: StreamId,
    size: u64,
}

impl WeakBufferBinding {
    /// The binding back, while its memory is allocated (see
    /// [`WeakMemoryBinding::upgrade`]).
    pub fn upgrade(&self) -> Option<BufferBinding> {
        Some(BufferBinding {
            memory: self.memory.upgrade()?,
            service: self.service,
            offset_start: self.offset_start,
            offset_end: self.offset_end,
            stream: self.stream,
            size: self.size,
            peer: None,
        })
    }
}

impl BufferBinding {
    /// Whether the device may write this memory.
    ///
    /// # Errors
    ///
    /// [`IoError::HostMemoryRefused`] for [imported](crate::client::Client::import_host_memory)
    /// host memory, which the device only reads.
    pub fn ensure_device_writable(&self) -> Result<(), IoError> {
        match self.memory.descriptor().is_device_writable() {
            true => Ok(()),
            false => Err(IoError::HostMemoryRefused {
                reason: "imported host memory is read-only on the device".into(),
                backtrace: BackTrace::capture(),
            }),
        }
    }

    /// Whether a peer, a collective or a transfer between devices may hold this memory.
    ///
    /// # Errors
    ///
    /// [`IoError::HostMemoryRefused`] for [imported](crate::client::Client::import_host_memory)
    /// host memory: the work of another stream may still read it after the bindings keeping it
    /// imported are released.
    pub fn ensure_shareable(&self) -> Result<(), IoError> {
        match self.memory.descriptor().is_shareable() {
            true => Ok(()),
            false => Err(IoError::HostMemoryRefused {
                reason:
                    "imported host memory stays on its device: import it on each device instead"
                        .into(),
                backtrace: BackTrace::capture(),
            }),
        }
    }

    /// This binding, without keeping its memory reserved.
    pub fn downgrade(&self) -> WeakBufferBinding {
        WeakBufferBinding {
            memory: self.memory.downgrade(),
            service: self.service,
            offset_start: self.offset_start,
            offset_end: self.offset_end,
            stream: self.stream,
            size: self.size,
        }
    }

    /// Get the size of the handle, in bytes, accounting for offsets
    pub fn size_in_used(&self) -> u64 {
        self.size - self.offset_start.unwrap_or(0) - self.offset_end.unwrap_or(0)
    }

    /// The byte range of the allocation this binding names: what the offsets
    /// leave of the buffer. This is the region the taint bookkeeping claims
    /// when work writing through this binding fails, and releases when work
    /// writing through it lands.
    pub fn range(&self) -> core::ops::Range<u64> {
        self.offset_start.unwrap_or(0)..self.size - self.offset_end.unwrap_or(0)
    }

    /// The identity a claim on this binding is stored under: the allocation
    /// and the byte range of it, exactly as [`range`](Self::range) computes
    /// it.
    ///
    /// Anything that deduplicates or compares claims — a capture's write set,
    /// above all — must key by this and nothing coarser. Two tensors carved
    /// from one batched allocation share a memory id and nothing else; keyed
    /// by the id alone, one sibling's claim swallows the others'.
    pub fn claim_key(&self) -> (ManagedMemoryId, u64, u64) {
        let range = self.range();
        (self.memory.id(), range.start, range.end)
    }
    /// Get the total size of the handle, in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_common::device::DeviceId;

    fn handle() -> Handle {
        Handle::new(
            ServiceId::of::<()>(DeviceId::new(0, 0)),
            StreamId { value: 0 },
            8,
        )
    }

    #[test]
    fn runtime_references_do_not_count_toward_can_mut() {
        let handle = handle();
        // What an allocation queued on the device thread and its pool hold.
        let _held = (
            handle.memory.clone(),
            handle.memory.clone(),
            handle.clone().binding(),
        );
        assert!(handle.can_mut());
    }

    #[test]
    fn a_clone_counts_toward_can_mut_while_it_lives() {
        let handle = handle();
        let clone = handle.clone();
        assert!(!handle.can_mut() && !clone.can_mut());
        drop(clone);
        assert!(handle.can_mut());
    }

    #[test]
    fn from_memory_does_not_share_holders() {
        let handle = handle();
        let other = Handle::from_memory(
            handle.memory.clone(),
            handle.service,
            handle.stream,
            handle.size,
        );
        assert!(handle.can_mut() && other.can_mut());
    }
}
