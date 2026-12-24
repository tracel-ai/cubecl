use cubecl_environment::backtrace::BackTrace;
use cubecl_ir::DeviceProperties;
use cubecl_server::{
    kernel::CubeKernel,
    server::{CubeCount, IoError, KernelArguments, LaunchError, ServerError},
    validation::{validate_cube_dim, validate_units},
};

/// Checks a launch against a card, before anything is compiled.
pub struct LaunchChecker<'a> {
    properties: &'a DeviceProperties,
}

impl<'a> LaunchChecker<'a> {
    pub fn new(properties: &'a DeviceProperties) -> Self {
        Self { properties }
    }

    /// Refuses arguments that cannot be launched, a grid or a cube past the card's, and a
    /// write to imported host memory.
    pub fn check(
        &self,
        kernel: &dyn CubeKernel,
        count: &CubeCount,
        bindings: &KernelArguments,
    ) -> Result<(), ServerError> {
        bindings.check_arguments()?;
        self.check_grid(kernel, count)?;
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
}
