//! A card of any vendor as one value, for a caller that names cards without running any.

use crate::{
    DeviceProperties, TargetProperties,
    devices::{
        Codegen,
        cuda::CudaDeviceReport,
        hip::{HipDeviceReport, HipDeviceReportError},
        metal::MetalDeviceReport,
    },
    nvidia::CudaToolkitVersion,
};

/// What a card's driver says about it, with the choices its properties depend on.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CardReport {
    /// An AMD card, on HIP.
    Hip {
        report: HipDeviceReport,
        codegen: Codegen,
    },
    /// An NVIDIA card, on CUDA.
    Cuda {
        report: CudaDeviceReport,
        codegen: Codegen,
        toolkit: CudaToolkitVersion,
    },
    /// An Apple card, on the native Metal runtime.
    Metal { report: MetalDeviceReport },
}

impl CardReport {
    /// What the card offers to kernels.
    ///
    /// # Errors
    ///
    /// [`HipDeviceReportError`] when a HIP report describes no card kernels can be generated
    /// for.
    pub fn to_device_properties(&self) -> Result<DeviceProperties, HipDeviceReportError> {
        match self {
            Self::Hip { report, codegen } => report.device_properties(*codegen),
            Self::Cuda {
                report,
                codegen,
                toolkit,
            } => Ok(report.device_properties(*codegen, *toolkit)),
            Self::Metal { report } => Ok(report.device_properties()),
        }
    }

    /// The target properties of the kernels compiled for the card.
    pub fn to_target_properties(&self) -> TargetProperties {
        match self {
            Self::Hip { report, codegen } => report.target_properties(*codegen),
            Self::Cuda { .. } => CudaDeviceReport::target_properties(),
            Self::Metal { .. } => MetalDeviceReport::target_properties(),
        }
    }
}
