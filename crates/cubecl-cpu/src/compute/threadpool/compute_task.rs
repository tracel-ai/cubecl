use std::sync::Arc;

use cubecl_llvm::{PlironData, PlironEngine};

use crate::compute::threadpool::{ThreadTask, completion_counter::CompletionCounter};

pub struct ComputeTask {
    pub pliron_engine: PlironEngine,
    pub pliron_data: Option<PlironData>,
    pub next_counter_step: u64,
    pub completion: Arc<CompletionCounter>,
}

impl ThreadTask for ComputeTask {
    fn is_ready(&self) -> bool {
        self.completion.completed() >= self.next_counter_step
    }
}

impl ComputeTask {
    pub fn compute(&mut self) {
        let mut data = self
            .pliron_data
            .take()
            .expect("a compute task should execute once with its data present");
        self.pliron_engine.run_kernel(&mut data);
        // Release `SharedData::keepalive` bindings before signaling completion so
        // `LaunchProgress::wait` observes every keepalive binding already dropped.
        drop(data);
        self.completion.complete_unit();
    }
}
