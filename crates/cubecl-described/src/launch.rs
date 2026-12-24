use cubecl_environment::backtrace::BackTrace;
use cubecl_ir::DeviceProperties;
use cubecl_server::{
    kernel::CubeKernel,
    server::{CubeCount, IoError, KernelArguments, KernelResource, LaunchError, ServerError},
    validation::{validate_cube_dim, validate_units},
};

use crate::card::CardRuntime;

/// Checks a launch against a card, before anything is compiled.
pub struct LaunchChecker<'a> {
    properties: &'a DeviceProperties,
    runtime: CardRuntime,
}

impl<'a> LaunchChecker<'a> {
    pub fn new(properties: &'a DeviceProperties, runtime: CardRuntime) -> Self {
        Self {
            properties,
            runtime,
        }
    }

    /// Refuses arguments that cannot be launched, a grid or a cube past the card's, a tensor
    /// map the card's runtime takes none of, and a write to imported host memory.
    pub fn check(
        &self,
        kernel: &dyn CubeKernel,
        count: &CubeCount,
        bindings: &KernelArguments,
    ) -> Result<(), ServerError> {
        bindings.check_arguments()?;
        self.check_grid(kernel, count)?;
        self.check_tensor_maps(bindings)?;
        // No kernel is compiled to answer what it writes, so the caller's declaration stands.
        match bindings
            .forbidden_writes(Some(&bindings.declared_io))
            .next()
        {
            None => Ok(()),
            Some(_) => Err(IoError::HostMemoryRefused {
                reason: "the kernel may write imported host memory, which is read-only".into(),
                backtrace: BackTrace::capture(),
            }
            .into()),
        }
    }
}

impl LaunchChecker<'_> {
    /// Refuses a cube or grid past the card's limits.
    fn check_grid(&self, kernel: &dyn CubeKernel, count: &CubeCount) -> Result<(), LaunchError> {
        let id = kernel.id();
        validate_cube_dim(self.properties, &id)?;
        validate_units(self.properties, &id)?;

        let (x, y, z) = self.properties.hardware.max_cube_count;
        match count {
            CubeCount::Static(a, b, c) if *a > x || *b > y || *c > z => Err(LaunchError::Unknown {
                reason: format!(
                    "`{}` asks for {a}x{b}x{c} cubes, past the card's {x}x{y}x{z}",
                    kernel.name()
                ),
                backtrace: BackTrace::capture(),
            }),
            _ => Ok(()),
        }
    }

    fn check_tensor_maps(&self, bindings: &KernelArguments) -> Result<(), LaunchError> {
        let mut resources = bindings.resources.iter();
        let is_served = self.runtime == CardRuntime::Cuda
            || !resources.any(|resource| matches!(resource, KernelResource::TensorMap(_)));
        is_served.then_some(()).ok_or_else(|| LaunchError::Unknown {
            reason: "only a CUDA card takes a tensor map".into(),
            backtrace: BackTrace::capture(),
        })
    }
}
