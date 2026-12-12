use super::Client;
use crate::{
    logging::{
        CollectivePath, Communication, ExecutionId, ExecutionKind, ExecutionPlace,
        ReportedExecution, StreamRole, WaitTarget,
    },
    server::{Collective, CommunicationTiming, ComputeWait, Server, ServerError},
};
use alloc::string::String;
use cubecl_common::device::{DeviceId, ServiceId};

/// Issues a client's communications to the installed observer: a collective, this device's
/// part of one, and its compute stream's wait for them.
pub struct CommunicationIssuer<'a> {
    client: &'a Client,
}

impl<'a> CommunicationIssuer<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// Issues `collective` over `members`, `bytes` each, for its parts to name as their parent.
    /// Every member runs the client's runtime.
    pub fn issue_collective(
        &self,
        collective: Collective,
        members: &[DeviceId],
        bytes: u64,
        path: CollectivePath,
    ) -> Option<ExecutionId> {
        let service = self.client.service_id();
        let communication = crate::logging::issue(|| {
            ExecutionKind::Communication(Communication::Collective {
                operation: collective,
                members: members
                    .iter()
                    .map(|device| ServiceId {
                        device: *device,
                        ..service
                    })
                    .collect(),
                bytes,
                path,
            })
        })?;
        Some(communication.id())
    }

    /// Issues this device's part of the communication open on this thread, on `stream`, and the
    /// compute stream's wait for it when that is `Now`. Returns where the server sends their
    /// windows, while the observer times communications.
    pub fn issue_part(&self, stream: StreamRole, wait: ComputeWait) -> Option<CommunicationTiming> {
        let part = crate::logging::issue(|| ExecutionKind::Part {
            place: ExecutionPlace {
                service: self.client.service_id(),
                stream,
            },
        })?;
        if !part.times_communications() {
            return None;
        }
        let mut timing = CommunicationTiming::default();
        part.deliver_unread(timing.part_window());
        if let ComputeWait::Now = wait {
            self.issue_wait(WaitTarget::Part(part.id()), &mut timing);
        }
        Some(timing)
    }

    /// Issues the compute stream reaching the point where it needs `awaits`, with its window in
    /// `timing`.
    pub fn issue_wait(&self, awaits: WaitTarget, timing: &mut CommunicationTiming) {
        let wait = crate::logging::issue(|| ExecutionKind::Wait {
            place: ExecutionPlace {
                service: self.client.service_id(),
                stream: StreamRole::Compute(self.client.stream_id()),
            },
            awaits,
        });
        // The wait's own answer decides, which may not be the one the caller
        // checked before issuing it.
        if let Some(wait) = wait.filter(ReportedExecution::times_communications) {
            wait.deliver_unread(timing.wait_window());
        }
    }

    /// Queues `part` on the client's device, timed by `timing` when the observer times it, and
    /// logs its failure as `describe` words it.
    ///
    /// A failure is logged rather than unwrapped: a panic on the device thread would answer the
    /// next call that waits on this device, and the buffers the part writes carry the failure.
    pub fn submit_part(
        &self,
        timing: Option<CommunicationTiming>,
        part: impl FnOnce(&mut dyn Server) -> Result<(), ServerError> + Send + 'static,
        describe: impl FnOnce(ServerError) -> String + Send + 'static,
    ) {
        self.client.device().submit(move |server| {
            timing
                .into_iter()
                .for_each(|timing| server.time_next_communication(timing));
            part(server).unwrap_or_else(|err| log::error!("{}", describe(err)));
        });
    }
}
