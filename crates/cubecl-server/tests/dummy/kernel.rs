use cubecl_server::{compiler::CompilationError, id::KernelId, storage::BytesResource};

/// The `DummyKernel` trait should be implemented for every supported operation
pub trait DummyKernel: Sync + Send + 'static + core::fmt::Debug {
    fn compute(&self, resources: &mut [&mut BytesResource]);

    fn id(&self) -> KernelId;

    fn name(&self) -> &'static str {
        core::any::type_name::<Self>()
    }

    /// The compilation failure this kernel reports instead of compiling, `None` for
    /// kernels that compile fine. Stands in for a backend refusing a kernel.
    fn compilation_error(&self) -> Option<CompilationError> {
        None
    }
}

/// Contains the algorithm for element-wise addition
#[derive(Debug)]
pub struct DummyElementwiseAddition;

impl DummyKernel for DummyElementwiseAddition {
    fn compute(&self, inputs: &mut [&mut BytesResource]) {
        // Notice how the kernel is responsible for determining which inputs
        // are read-only and which are writable.
        let [lhs, rhs, out, ..] = inputs else {
            panic!("expected at least 3 resources");
        };
        let lhs = lhs.read();
        let rhs = rhs.read();
        let out = out.write();

        let size = lhs.len();

        for i in 0..size {
            out[i] = lhs[i] + rhs[i];
        }
    }

    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
    }
}
