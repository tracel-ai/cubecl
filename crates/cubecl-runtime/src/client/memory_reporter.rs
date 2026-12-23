use super::Client;
use crate::memory_management::{MemoryRecord, MemoryReport, MemoryScope};
use alloc::vec::Vec;
use cubecl_common::device_handle::CallResultExt;

/// Reports what a client's device memory holds, and records it.
pub struct MemoryReporter<'a> {
    client: &'a Client,
}

impl<'a> MemoryReporter<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// Every pool of the streams `scope` names.
    pub fn report(&self, scope: MemoryScope) -> MemoryReport {
        let stream_id = self.client.stream_id();
        self.client
            .device()
            .submit_blocking(move |server| {
                let streams = match scope {
                    MemoryScope::Device => server.stream_ids(),
                    MemoryScope::CurrentStream => Vec::from([stream_id]),
                };
                MemoryReport {
                    streams: streams
                        .into_iter()
                        .filter_map(|id| server.memory_report(id))
                        .collect(),
                }
            })
            .unwrap_or_resume()
    }

    /// Bytes the device has left for this client's stream, as its server answers.
    pub fn available(&self) -> Option<u64> {
        let stream_id = self.client.stream_id();
        self.client
            .device()
            .submit_blocking(move |server| server.memory_available(stream_id))
            .unwrap_or_resume()
    }

    /// The most bytes the device held at once since the last take, as its server answers.
    pub fn take_peak_bytes(&self) -> Option<u64> {
        self.client
            .device()
            .submit_blocking(|server| server.take_memory_peak_bytes())
            .unwrap_or_resume()
    }

    /// The device's report written to the environment's records under `label`, when the
    /// environment records.
    pub fn record(&self, label: &str) {
        if !cubecl_environment::records::enabled() {
            return;
        }
        let record = MemoryRecord {
            label: label.into(),
            report: self.report(MemoryScope::Device),
        };
        cubecl_environment::records::write(
            cubecl_environment::records::RecordEffect::Observed,
            &record,
        );
    }
}
