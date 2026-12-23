use cubecl_environment::stream::StreamId;
use cubecl_server::{
    memory_management::{
        Cleanup, ErrorGraph,
        relocation::{
            DeviceRelocator, RelocationCopier, RelocationNeed, RelocationReason, RelocationScope,
            StorageCopy,
        },
    },
    server::{IoError, ServerError},
};

use crate::{storage::CountingStorage, stream::DescribedStreams};

/// The relocation of a described card's memory, from one of its streams. No stream records a
/// graph, so no need is ever [`RelocationNeed::Recording`].
pub struct DescribedRelocator<'a> {
    streams: &'a mut DescribedStreams,
    stream_id: StreamId,
    failures: &'a mut ErrorGraph,
}

impl<'a> DescribedRelocator<'a> {
    pub fn new(
        streams: &'a mut DescribedStreams,
        stream_id: StreamId,
        failures: &'a mut ErrorGraph,
    ) -> Self {
        Self {
            streams,
            stream_id,
            failures,
        }
    }
}

impl DescribedRelocator<'_> {
    /// The need of the stream's memory, under the pressure of every stream's bytes.
    fn stream_need(&mut self) -> RelocationNeed {
        let need = self.streams.stream(self.stream_id).memory.relocation_need();
        need.resolve(|| {
            self.streams
                .all()
                .map(|stream| stream.memory.bytes_allocated())
                .sum()
        })
    }
}

impl DeviceRelocator for DescribedRelocator<'_> {
    fn relocation_need(&mut self, scope: RelocationScope) -> RelocationNeed {
        match scope {
            RelocationScope::Stream => self.stream_need(),
            RelocationScope::Device => RelocationNeed::of_device(
                self.streams
                    .all()
                    .map(|stream| stream.memory.relocation_need()),
            ),
        }
    }

    fn relocate_memory(&mut self, scope: RelocationScope, reason: RelocationReason) {
        let stream_ids = match scope {
            RelocationScope::Stream => vec![self.stream_id],
            RelocationScope::Device => self.streams.ids().collect(),
        };
        for stream_id in stream_ids {
            self.streams
                .stream(stream_id)
                .memory
                .relocate(&mut IdleCopier, reason, self.failures);
        }
    }

    fn cleanup_memory(&mut self) {
        self.streams
            .stream(self.stream_id)
            .memory
            .cleanup(Cleanup::Explicit, self.failures);
    }
}

/// Copies nothing: a described card holds no bytes.
struct IdleCopier;

// SAFETY: nothing runs on a described card and its storages hold no bytes, so there is no work a
// wait could miss and no copy that could race.
unsafe impl RelocationCopier<CountingStorage> for IdleCopier {
    fn wait_device(&mut self) -> Result<(), ServerError> {
        Ok(())
    }

    unsafe fn copy(
        &mut self,
        _storage: &mut CountingStorage,
        _copy: &StorageCopy,
    ) -> Result<(), IoError> {
        Ok(())
    }

    fn wait_copies(&mut self) -> Result<(), ServerError> {
        Ok(())
    }
}
