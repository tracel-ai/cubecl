//! The memory of other devices one launch binds, and what the launch's outcome
//! means for it, a refusal of memory the launch may not write included.
//!
//! A launch's own write scope settles the buffers of its device. Memory of
//! another device is settled here instead, on the allocation's
//! [`WriteFailureRecord`], which its owner reads before its own reads and
//! launches, and a peer kernel before it reads. Nothing is sent to the owner,
//! which may be waiting on this device.

use crate::kernel::BufferIOAttr;
use crate::memory_management::{RecordReader, WriteFailureRecord};
use crate::server::{BufferBinding, IoError, KernelArguments, ServerError};
use crate::stream::{WriteScoped, failed_writing};
use alloc::vec::Vec;
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::stream::StreamId;

/// The memory of other devices one launch reads and writes.
///
/// Empty, and allocation-free, for a launch that binds none.
#[derive(Debug, Default)]
pub struct PeerLaunch {
    read: Vec<BufferBinding>,
    written: Vec<BufferBinding>,
}

impl PeerLaunch {
    /// The peer memory `bindings` reads and writes, by the compiled kernel's
    /// answer `io` when it kept one and the caller's declaration otherwise.
    pub fn new(bindings: &KernelArguments, io: Option<&[BufferIOAttr]>) -> Self {
        Self {
            read: bindings
                .peers_read(io)
                .map(|peer| peer.binding().clone())
                .collect(),
            written: bindings
                .peers_written(io)
                .map(|peer| peer.binding().clone())
                .collect(),
        }
    }

    /// The failure a peer input carries: work on its owner that should have
    /// written it failed. The launch must not run, as it would not with a
    /// failed input of its own device.
    pub fn input_failure(&self) -> Option<ServerError> {
        self.read
            .iter()
            .find_map(|binding| record(binding).failure(binding.range(), RecordReader::Peer))
    }

    /// The launch did not run, or failed, with `error`: the ranges of peer
    /// memory it was going to write carry the failure, for its owner and the
    /// other peers.
    pub fn failed(&self, error: &ServerError) {
        for binding in &self.written {
            record(binding).fail(binding.range(), error.clone());
        }
    }

    /// `written`, the buffers of this device the launch writes, when the launch writes no memory
    /// the device may not write, such as imported host memory, per `io`, the compiled kernel's
    /// answer.
    ///
    /// Otherwise `None`: the launch fails before it runs with [`IoError::HostMemoryRefused`],
    /// which `written`, the memory it may not write and the peer memory it was going to write all
    /// carry.
    pub fn refuse_forbidden_writes<S: WriteScoped>(
        &self,
        server: &mut S,
        stream: StreamId,
        bindings: &KernelArguments,
        io: Option<&[BufferIOAttr]>,
        mut written: Vec<BufferBinding>,
    ) -> Option<Vec<BufferBinding>> {
        let permitted_count = written.len();
        written.extend(bindings.forbidden_writes(io).cloned());
        if written.len() == permitted_count {
            return Some(written);
        }
        let error = ServerError::from(IoError::HostMemoryRefused {
            reason: "the kernel may write imported host memory, which is read-only".into(),
            backtrace: BackTrace::capture(),
        });
        self.failed(&error);
        failed_writing(server, stream, written, error);
        None
    }

    /// The launch was enqueued: the ranges of peer memory it writes no longer
    /// carry a failure an earlier writer left, here or on its owner.
    pub fn enqueued(&self) {
        for binding in &self.written {
            record(binding).written(binding.range());
        }
    }
}

fn record(binding: &BufferBinding) -> &WriteFailureRecord {
    binding
        .memory
        .descriptor()
        .write_failures()
        .expect("a peer binding should be built from shared memory")
}
