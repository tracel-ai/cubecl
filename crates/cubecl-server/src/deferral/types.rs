//! Passive records and classifications for deferred launch batching.

use alloc::vec::Vec;
use core::time::Duration;
use std::sync::mpsc::Sender;

use cubecl_common::bytes::Bytes;
use cubecl_environment::{future::DynFut, stream::StreamId};

use super::SharedKernel;
use crate::compiler::ArtifactId;
use crate::server::{BufferBinding, CopyDescriptor, CubeCount, KernelArguments, ServerError};

/// How many launches wait before they resolve without a call asking for their work.
pub const MAX_PENDING_LAUNCH_COUNT: usize = 16;

/// How long a waiter stays parked before the launches resolve without the streams still expected.
pub const PARK_DELAY: Duration = Duration::from_millis(5);

/// Why waiting launches resolve, which decides the streams the next batch expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    /// Every expected stream parked: the next batch expects every stream this one answered.
    Expected,
    /// The first waiter waited [`PARK_DELAY`]: the next batch expects only the streams that
    /// parked, so a stream that went quiet is not waited for again.
    Delayed,
    /// A call that observes work, or the bound on held launches: the next batch expects every
    /// stream this one answered.
    Forced,
}

/// A read or a sync waiting for launches to resolve, and where its answer goes.
#[derive(Debug)]
pub struct ParkedWaiter {
    /// The stream that asked.
    pub stream: StreamId,
    /// What it asked for.
    pub wait: ParkedWait,
}

/// What a parked waiter asked for, with the channel its answer goes through.
#[derive(Debug)]
pub enum ParkedWait {
    /// A read of `descriptors`.
    Read {
        descriptors: Vec<CopyDescriptor>,
        answer: Sender<DynFut<Result<Vec<Bytes>, ServerError>>>,
    },
    /// A sync, with the claim check of `handles`.
    Sync {
        handles: Vec<BufferBinding>,
        answer: Sender<DynFut<Result<(), ServerError>>>,
    },
}

impl ParkedWaiter {
    /// The buffers the waiter reads or checks.
    pub fn bindings(&self) -> impl Iterator<Item = &BufferBinding> {
        let (read, checked) = match &self.wait {
            ParkedWait::Read { descriptors, .. } => (descriptors.as_slice(), [].as_slice()),
            ParkedWait::Sync { handles, .. } => ([].as_slice(), handles.as_slice()),
        };
        read.iter()
            .map(|descriptor| &descriptor.handle)
            .chain(checked)
    }
}

/// One launch, as it arrived, waiting for its kernel.
#[derive(Debug)]
pub struct PendingLaunch<V> {
    /// The kernel, also queued in the loader.
    pub kernel: SharedKernel,
    /// The artifact the launch runs.
    pub id: ArtifactId<V>,
    /// The cubes it runs over.
    pub count: CubeCount,
    /// Its buffers and scalars.
    pub bindings: KernelArguments,
    /// The stream it was issued on.
    pub stream: StreamId,
}

/// How full the deferrer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backlog {
    /// No launch waits.
    Empty,
    /// Launches wait, fewer than the current launch bound.
    Waiting,
    /// At least the current launch bound of launches wait.
    Full,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::Handle;
    use alloc::vec;
    use cubecl_common::device::{DeviceId, ServiceId};
    use std::sync::mpsc;

    fn handle() -> Handle {
        Handle::new(
            ServiceId::of::<()>(DeviceId::new(0, 0)),
            StreamId::current(),
            64,
        )
    }

    #[test]
    fn parked_read_bindings_yields_descriptor_handles() {
        let first = handle();
        let second = handle();
        let (answer, _) = mpsc::channel();
        let waiter = ParkedWaiter {
            stream: StreamId::current(),
            wait: ParkedWait::Read {
                descriptors: vec![
                    CopyDescriptor::new(first.to_binding(), [4].into(), [1].into(), 1),
                    CopyDescriptor::new(second.to_binding(), [4].into(), [1].into(), 1),
                ],
                answer,
            },
        };

        let ids: Vec<_> = waiter
            .bindings()
            .map(|binding| binding.memory.id())
            .collect();
        assert_eq!(
            ids,
            [
                first.to_binding().memory.id(),
                second.to_binding().memory.id()
            ]
        );
    }

    #[test]
    fn parked_sync_bindings_yields_checked_handles() {
        let first = handle();
        let second = handle();
        let (answer, _) = mpsc::channel();
        let waiter = ParkedWaiter {
            stream: StreamId::current(),
            wait: ParkedWait::Sync {
                handles: vec![first.to_binding(), second.to_binding()],
                answer,
            },
        };

        let ids: Vec<_> = waiter
            .bindings()
            .map(|binding| binding.memory.id())
            .collect();
        assert_eq!(
            ids,
            [
                first.to_binding().memory.id(),
                second.to_binding().memory.id()
            ]
        );
    }
}
