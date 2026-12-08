//! Aliasing and access attributes on a GPU kernel's buffer parameters.

use crate::{
    prelude::{AddressSpace, BufferIOAttr, Context, CubePointerType, Op, Operation, Ptr},
    shared::llvm_module::EntryFunction,
};
use cubecl_core::ir::{
    dialect::{atomic::AtomicLoadOp, base::OperationPtrExt},
    interfaces::side_effects::{MemoryEffect, MemoryEffectsOp, MemoryLocation},
};
use pliron::{
    graph::walkers::{IRNode, WALKCONFIG_PREORDER_FORWARD, uninterruptible::immutable::walk_op},
    op::op_cast,
    r#type::Typed,
};

/// Marks the read-only buffer parameters `noalias` and `readonly`, wherever no cube writes them
/// within the launch; the metadata gets both. A read-only pointer that overlaps no other binding
/// is what lets NVPTX load through the non-coherent cache and AMDGPU prove a uniform load is not
/// clobbered and make it a scalar load.
///
/// A buffer the kernel writes is promised nothing. One unit may write it and others read it past
/// a barrier that makes global writes visible ([`sync_storage`], [`sync_system`],
/// [`sync_plane_storage`]); `noalias` would tell the backend no other unit wrote it, so it would
/// hand each reader a value loaded before the barrier, the writer its own.
///
/// A kernel whose atomics read global memory reads what another cube wrote within the launch, a
/// turn handed on through a counter ([`AtomicReads`]). A buffer an atomic reads may be written by
/// someone between the kernel's own accesses, so it is promised nothing either: with the
/// attributes, AMDGPU makes a read after the acquire a scalar load, served from a cache the
/// acquire does not invalidate.
///
/// [`sync_storage`]: cubecl_core::frontend::synchronization::sync_storage
/// [`sync_system`]: cubecl_core::frontend::synchronization::sync_system
/// [`sync_plane_storage`]: cubecl_core::frontend::synchronization::sync_plane_storage
///
/// A `Peer` buffer, in memory shared with the other devices, may be written by a kernel on
/// another device while this one runs, so it is promised nothing: a read-only one loaded through
/// the non-coherent cache, or hoisted above the acquire, would read what the buffer held before
/// the peer's writes landed. The kernel's other read-only buffers keep their promises.
///
/// A tensor map is a binding like any other, so it never overlaps another binding either. Its
/// parameter is the map itself, passed by value, so it is no buffer and gets no attribute.
///
/// `entry`'s parameters are the bindings in binding order, `peers` and `tensor_maps` among them,
/// followed by
/// `metadata_params` metadata parameters. An LLVM without one of the two attributes gets the
/// other alone.
pub(crate) fn annotate_buffer_params(
    entry: &EntryFunction<'_>,
    io: &[BufferIOAttr],
    atomic_reads: &AtomicReads,
    peers: &[usize],
    tensor_maps: &[usize],
    metadata_params: u32,
) {
    let (buffers, metadata) = entry.split_params(metadata_params);
    let buffers = buffers.enumerate().map(|(binding, param)| {
        let promise = if tensor_maps.contains(&binding) || peers.contains(&binding) {
            Promise::Nothing
        } else {
            Promise::of_buffer(io.get(binding).copied(), binding, atomic_reads)
        };
        (param, promise)
    });
    let metadata = metadata.map(|param| (param, Promise::DistinctReadOnly));

    for (param, promise) in buffers.chain(metadata) {
        if !entry.param_is_pointer(param) {
            continue;
        }
        match promise {
            Promise::Nothing => {}
            Promise::DistinctReadOnly => {
                let _ = entry.add_param_attribute(param, "noalias", 0);
                let _ = entry.add_param_attribute(param, "readonly", 0);
            }
        }
    }
}

/// The global buffers a kernel's atomics read: a load, a read-modify-write or a compare-exchange
/// whose value is used, each of which observes what another cube stored. An atomic store, or an
/// `atomic_add` whose result is dropped, observes nothing, and a shared or local atomic only what
/// its own cube stored.
#[derive(Debug, Default, Clone, PartialEq)]
pub enum AtomicReads {
    /// No atomic reads global memory: no cube reads what another wrote within the launch.
    #[default]
    None,
    /// The bindings the atomics read, each named by its pointer's address space.
    Bindings(Vec<usize>),
    /// Some atomic reads through a value that is not a pointer, so any buffer may be one.
    Unattributed,
}

impl AtomicReads {
    /// Read off the cube dialect under `root`, before it is lowered, while every pointer's type
    /// still names the binding it addresses.
    pub(crate) fn of(ctx: &Context, root: Ptr<Operation>) -> Self {
        let mut reads = Self::None;
        walk_op(
            ctx,
            &mut reads,
            &WALKCONFIG_PREORDER_FORWARD,
            root,
            |ctx, reads, node| {
                let IRNode::Operation(op) = node else {
                    return;
                };
                // A value nobody reads cannot hand a turn on.
                if !op.deref(ctx).results().any(|result| result.is_used(ctx)) {
                    return;
                }
                let op = op.dyn_op(ctx);
                if op.get_opid().dialect != AtomicLoadOp::get_opid_static().dialect {
                    return;
                }
                let Some(effects) = op_cast::<dyn MemoryEffectsOp>(op.as_ref()) else {
                    return;
                };
                for effect in effects.memory_effects(ctx) {
                    if let MemoryEffect::Read(MemoryLocation::Pointer(ptr, _)) = effect {
                        reads.add(ptr.get_type(ctx).deref(ctx).downcast_ref());
                    }
                }
            },
        );
        reads
    }

    fn add(&mut self, pointer: Option<&CubePointerType>) {
        let binding = match pointer {
            Some(CubePointerType {
                address_space: AddressSpace::Global(binding),
                ..
            }) => *binding,
            Some(_) => return,
            None => {
                *self = Self::Unattributed;
                return;
            }
        };
        match self {
            Self::None => *self = Self::Bindings(vec![binding]),
            Self::Bindings(bindings) if !bindings.contains(&binding) => bindings.push(binding),
            Self::Bindings(_) | Self::Unattributed => {}
        }
    }
}

/// What one buffer parameter is promised.
#[derive(Debug, PartialEq)]
enum Promise {
    /// Neither attribute: some unit may write it within the launch.
    Nothing,
    /// `noalias` and `readonly`.
    DistinctReadOnly,
}

impl Promise {
    /// The promise for the buffer of access mode `io` at `binding`, in a kernel whose atomics
    /// read `atomic_reads`. A buffer with no recorded mode is taken as read and written.
    fn of_buffer(io: Option<BufferIOAttr>, binding: usize, atomic_reads: &AtomicReads) -> Self {
        let read_by_an_atomic = match atomic_reads {
            AtomicReads::None => false,
            AtomicReads::Bindings(read) => read.contains(&binding),
            AtomicReads::Unattributed => true,
        };
        match io.unwrap_or(BufferIOAttr::ReadWrite) {
            BufferIOAttr::ReadOnly if !read_by_an_atomic => Self::DistinctReadOnly,
            _ => Self::Nothing,
        }
    }
}
