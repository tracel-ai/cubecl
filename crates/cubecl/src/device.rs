//! A device of any runtime, and the runtime it belongs to.
//!
//! Each runtime keeps its own device type — a value, nothing more, and
//! `cubecl-runtime` owns them all. This module puts one enum over them, so a
//! caller names a device without naming a runtime, and turns that device into
//! a [`Client`](crate::client::Client). Every variant is there whether or not the
//! build links the runtime, which is what keeps a stored id meaning the same
//! thing everywhere; reaching for a client of a runtime this build left out is
//! what fails.

use cubecl_core::client::Client;
use cubecl_core::device::Device as DeviceIdentity;
use cubecl_core::device_handle::ServiceCloseError;
use cubecl_core::zspace::{Shape, Strides};
#[cfg(any(any_runtime, feature = "described"))]
use cubecl_runtime::runtime::Runtime;

pub use cubecl_core::device::DeviceId;
pub use cubecl_runtime::device::{
    AmdDevice, CpuDevice, CudaDevice, DescribedDevice, MetalDevice, WgpuBackend, WgpuDevice,
    WgpuDeviceKind,
};

pub use cubecl_runtime::runtime::{
    DeviceDescription, DeviceKind, DevicePower, DeviceTemperature, DeviceUtilization,
    UtilizationUnavailable,
};

/// A device of any runtime.
///
/// A value names both the runtime and the device on it. A value can name a
/// runtime the build does not link — the enum is the same in every build — and
/// it is reaching for a client that then fails.
///
/// ```no_run
/// # #[cfg(feature = "wgpu")]
/// # fn main() {
/// use cubecl::Device;
///
/// let client = Device::default().client();
/// println!("running on {}", client.name());
/// # }
/// # #[cfg(not(feature = "wgpu"))]
/// # fn main() {}
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Device {
    /// A device of the CUDA runtime.
    Cuda(CudaDevice),
    /// A device of the HIP runtime.
    Hip(AmdDevice),
    /// A device of the native Metal runtime.
    Metal(MetalDevice),
    /// A device of the wgpu runtime, on its default compiler.
    Wgpu(WgpuDevice),
    /// The device of the CPU runtime.
    Cpu(CpuDevice),
    /// A card known from its report, which runs no kernel. Never the default and never
    /// enumerated.
    Described(DescribedDevice),
}

/// Which runtime a [`Device`] belongs to.
///
/// The discriminants are fixed per runtime rather than assigned by whichever
/// runtimes a build enables, so a [`DeviceId`] means the same thing in every
/// build that can read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
#[non_exhaustive]
pub enum RuntimeId {
    /// The CUDA runtime.
    Cuda = 0,
    /// The HIP runtime.
    Hip = 1,
    /// The native Metal runtime.
    Metal = 2,
    /// The wgpu runtime.
    Wgpu = 3,
    /// The CPU runtime.
    Cpu = 4,
    /// The runtime of described cards.
    Described = 5,
}

/// A runtime's own device types get the low five bits of a [`DeviceId`]'s type
/// id, the runtime itself the three above them. That split is what lets one id
/// name a device across every runtime, and it stays inside one byte on purpose:
/// a caller that nests these ids in an encoding of its own — burn's dispatch
/// backend does — still has the high byte to spend.
///
/// Five bits is room for 32 device types per runtime, against the six the
/// widest runtime here declares.
const RUNTIME_TYPE_ID_MASK: u16 = 0x001F;
const RUNTIME_TYPE_ID_SHIFT: u32 = 5;
/// The runtime tag, once shifted down: three bits, room for eight runtimes.
const RUNTIME_MASK: u16 = 0x0007;

impl TryFrom<u16> for RuntimeId {
    type Error = u16;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Cuda),
            1 => Ok(Self::Hip),
            2 => Ok(Self::Metal),
            3 => Ok(Self::Wgpu),
            4 => Ok(Self::Cpu),
            5 => Ok(Self::Described),
            other => Err(other),
        }
    }
}

impl RuntimeId {
    /// The bits of a [`DeviceId`]'s type id neither a runtime nor its device
    /// types claim: the high byte, which is a caller nesting these ids in an
    /// encoding of its own to spend. Read them off an id before handing it to
    /// a runtime, and put them back on what comes out.
    pub const OUTER_MASK: u16 = !(RUNTIME_TYPE_ID_MASK | (RUNTIME_MASK << RUNTIME_TYPE_ID_SHIFT));

    /// The runtime a [`DeviceId`] in [`Device`]'s encoding names, or the raw
    /// tag when it names none this crate knows.
    ///
    /// Reads the three tag bits alone, so an id carrying a caller's own bits
    /// in the high byte names the same runtime as one without them.
    pub fn of_device_id(device_id: DeviceId) -> Result<Self, u16> {
        Self::try_from((device_id.type_id >> RUNTIME_TYPE_ID_SHIFT) & RUNTIME_MASK)
    }

    /// Strip the runtime tag off a [`DeviceId`] in [`Device`]'s encoding,
    /// leaving the id the runtime itself hands out — the low five bits, and
    /// nothing of the high byte a caller may have spent on its own encoding.
    pub fn strip(device_id: DeviceId) -> DeviceId {
        DeviceId::new(device_id.type_id & RUNTIME_TYPE_ID_MASK, device_id.index_id)
    }

    /// Stamp this runtime onto an id the runtime itself handed out.
    ///
    /// Only the three tag bits are written, so whatever `device_id` holds in
    /// the high byte survives the round trip.
    pub fn stamp(self, device_id: DeviceId) -> DeviceId {
        let tag = ((self as u16) & RUNTIME_MASK) << RUNTIME_TYPE_ID_SHIFT;
        DeviceId::new(
            (device_id.type_id & !(RUNTIME_MASK << RUNTIME_TYPE_ID_SHIFT)) | tag,
            device_id.index_id,
        )
    }
}

/// Why naming a device did not produce one.
///
/// The two cases ask different things of the caller: one is a build to rebuild,
/// the other a machine to ask something else of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceUnavailable {
    /// The build does not link this runtime. Turn on its `cubecl` feature.
    NotLinked(RuntimeId),
    /// The runtime is linked, and this machine has none of the device asked
    /// for — only `available` of that kind.
    NoSuchDevice {
        /// The runtime that was asked.
        runtime: RuntimeId,
        /// How many devices of the asked-for kind it does have.
        available: usize,
    },
}

impl core::fmt::Display for DeviceUnavailable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::NotLinked(runtime) => write!(
                f,
                "this build does not link the {runtime:?} runtime: turn on its `cubecl` feature"
            ),
            Self::NoSuchDevice { runtime, available } => write!(
                f,
                "the {runtime:?} runtime has no such device on this machine, \
                 which has {available} of that kind"
            ),
        }
    }
}

impl core::error::Error for DeviceUnavailable {}

/// Naming one device rather than taking [`Device::default`].
///
/// Each asks the runtime whether the machine really has what was named, so a
/// device that would only fail at the client call is an error here instead.
/// They are in every build: a runtime this one left out is
/// [`DeviceUnavailable::NotLinked`], not a function that went missing.
///
/// ```no_run
/// use cubecl::Device;
///
/// # fn main() -> Result<(), Box<dyn core::error::Error>> {
/// // The second GPU if there is one, otherwise whatever this machine has.
/// let device = Device::cuda(1).or_else(|_| Device::cpu())?;
/// let client = device.client();
/// # Ok(())
/// # }
/// ```
impl Device {
    /// A new device standing for the card of `report`, distinct from every other one.
    ///
    /// # Errors
    ///
    /// [`DescribeError`](cubecl_described::DescribeError) when the report describes no card, or
    /// the process described as many cards as an id can number.
    #[cfg(feature = "described")]
    pub fn described(
        report: cubecl_described::CardReport,
    ) -> Result<Self, cubecl_described::DescribeError> {
        cubecl_described::DescribedRuntime::describe(report).map(Self::Described)
    }

    /// [`described`](Self::described) for a card with `free_bytes` of its memory free.
    ///
    /// # Errors
    ///
    /// As [`described`](Self::described).
    #[cfg(feature = "described")]
    pub fn described_with_free_bytes(
        report: cubecl_described::CardReport,
        free_bytes: u64,
    ) -> Result<Self, cubecl_described::DescribeError> {
        cubecl_described::DescribedRuntime::describe_with_free_bytes(report, free_bytes)
            .map(Self::Described)
    }

    /// [`described`](Self::described) for a card whose `throughputs` are known, as
    /// [`describe_with_throughputs`](cubecl_described::DescribedRuntime::describe_with_throughputs).
    ///
    /// # Errors
    ///
    /// As [`described`](Self::described).
    #[cfg(feature = "described")]
    pub fn described_with_throughputs(
        report: cubecl_described::CardReport,
        free_bytes: Option<u64>,
        throughputs: impl IntoIterator<
            Item = (
                cubecl_runtime::throughput::ThroughputKey,
                cubecl_runtime::throughput::ThroughputValue,
            ),
        >,
    ) -> Result<Self, cubecl_described::DescribeError> {
        cubecl_described::DescribedRuntime::describe_with_throughputs(
            report,
            free_bytes,
            throughputs,
        )
        .map(Self::Described)
    }

    /// Devices for cards described together, as
    /// [`describe_group`](cubecl_described::DescribedRuntime::describe_group).
    ///
    /// # Errors
    ///
    /// As [`described`](Self::described).
    #[cfg(feature = "described")]
    pub fn described_group(
        group: cubecl_described::CardGroup,
    ) -> Result<alloc::vec::Vec<Self>, cubecl_described::DescribeError> {
        let devices = cubecl_described::DescribedRuntime::describe_group(group)?;
        Ok(devices.into_iter().map(Self::Described).collect())
    }

    /// The CPU device.
    pub fn cpu() -> Result<Self, DeviceUnavailable> {
        Self::named(RuntimeId::Cpu, Self::Cpu(CpuDevice))
    }

    /// The CUDA device at `index`, counting the GPUs CUDA reports.
    pub fn cuda(index: usize) -> Result<Self, DeviceUnavailable> {
        Self::named(RuntimeId::Cuda, Self::Cuda(CudaDevice::new(index)))
    }

    /// The `ROCm` device at `index`, counting the GPUs HIP reports.
    pub fn rocm(index: usize) -> Result<Self, DeviceUnavailable> {
        Self::named(RuntimeId::Hip, Self::Hip(AmdDevice::new(index)))
    }

    /// The native Metal device `kind` names.
    ///
    /// The Metal runtime proper. Reaching Metal through wgpu's MSL backend is
    /// [`Device::wgpu`] instead, and hands back a wgpu device.
    pub fn metal(kind: MetalDevice) -> Result<Self, DeviceUnavailable> {
        match kind {
            // Registered from outside, so enumeration cannot see it.
            MetalDevice::Existing(_) => Self::linked(RuntimeId::Metal, Self::Metal(kind)),
            kind => Self::named(RuntimeId::Metal, Self::Metal(kind)),
        }
    }

    /// The device `kind` names, on whichever graphics API this machine offers.
    ///
    /// The portable one: which API it comes up on — and so which shader
    /// compiler it is fed — is the runtime's to settle, best first, from the
    /// enabled features and what the machine has. Naming the API instead is
    /// [`vulkan`](Self::vulkan) and its siblings.
    pub fn wgpu(kind: WgpuDeviceKind) -> Result<Self, DeviceUnavailable> {
        Self::wgpu_device(WgpuDevice::new(kind))
    }

    /// The Vulkan device `kind` names — and so `SPIR-V`, where the build and
    /// the adapter allow it.
    ///
    /// Naming a graphics API is a promise the machine has to keep: this fails
    /// where the device is not reachable on Vulkan, rather than quietly
    /// coming up on something else. The same device on two APIs is two
    /// devices, each with an id and a client of its own.
    ///
    /// ```no_run
    /// use cubecl::{Device, device::WgpuDeviceKind};
    ///
    /// # fn main() -> Result<(), Box<dyn core::error::Error>> {
    /// let client = Device::vulkan(WgpuDeviceKind::default())?.client();
    /// # Ok(())
    /// # }
    /// ```
    pub fn vulkan(kind: WgpuDeviceKind) -> Result<Self, DeviceUnavailable> {
        Self::wgpu_device(WgpuDevice::new(kind).on(WgpuBackend::Vulkan))
    }

    /// The `DirectX` 12 device `kind` names. See [`vulkan`](Self::vulkan) for
    /// what naming an API promises.
    pub fn dx12(kind: WgpuDeviceKind) -> Result<Self, DeviceUnavailable> {
        Self::wgpu_device(WgpuDevice::new(kind).on(WgpuBackend::Dx12))
    }

    /// The `OpenGL` device `kind` names. See [`vulkan`](Self::vulkan) for what
    /// naming an API promises.
    pub fn gl(kind: WgpuDeviceKind) -> Result<Self, DeviceUnavailable> {
        Self::wgpu_device(WgpuDevice::new(kind).on(WgpuBackend::Gl))
    }

    /// The `WebGPU` device `kind` names — the browser's own. See
    /// [`vulkan`](Self::vulkan) for what naming an API promises.
    pub fn webgpu(kind: WgpuDeviceKind) -> Result<Self, DeviceUnavailable> {
        Self::wgpu_device(WgpuDevice::new(kind).on(WgpuBackend::WebGpu))
    }

    /// The device `kind` names on Metal's own API, reached through wgpu — and
    /// so MSL, where the build allows it.
    ///
    /// Not the native Metal runtime, which is [`Device::metal`] and a
    /// different device altogether.
    pub fn metal_msl(kind: WgpuDeviceKind) -> Result<Self, DeviceUnavailable> {
        Self::wgpu_device(WgpuDevice::new(kind).on(WgpuBackend::Metal))
    }

    /// This device on `backend`, where the machine has it there.
    ///
    /// For the caller holding a device already and wanting it on a particular
    /// API. Only the API named is asked: where the device came up by default
    /// says nothing about whether this one has it.
    pub fn on(self, backend: WgpuBackend) -> Result<Self, DeviceUnavailable> {
        match self {
            Self::Wgpu(device) => Self::wgpu_device(device.on(backend)),
            other => Err(DeviceUnavailable::NoSuchDevice {
                runtime: other.runtime(),
                available: 0,
            }),
        }
    }

    /// `device` where this build links wgpu and the machine has it, on the
    /// graphics API it names.
    fn wgpu_device(device: WgpuDevice) -> Result<Self, DeviceUnavailable> {
        match device.kind {
            // Registered from outside, so enumeration cannot see it.
            WgpuDeviceKind::Existing(_) => Self::linked(RuntimeId::Wgpu, Self::Wgpu(device)),
            _ => Self::named(RuntimeId::Wgpu, Self::Wgpu(device)),
        }
    }

    /// `device` where this build links `runtime` and the machine has it.
    ///
    /// Asks the runtime whether it has this very device, so an index past the
    /// end of what the machine has is a miss here rather than a device that
    /// fails at the client call.
    fn named(runtime: RuntimeId, device: Self) -> Result<Self, DeviceUnavailable> {
        let device = Self::linked(runtime, device)?;

        match runtime.find_device(RuntimeId::strip(device.to_id())) {
            Ok(()) => Ok(device),
            Err(available) => Err(DeviceUnavailable::NoSuchDevice { runtime, available }),
        }
    }

    /// `device` where this build links `runtime`, without asking the machine.
    fn linked(runtime: RuntimeId, device: Self) -> Result<Self, DeviceUnavailable> {
        match runtime.is_linked() {
            true => Ok(device),
            false => Err(DeviceUnavailable::NotLinked(runtime)),
        }
    }

    /// The compute client of this device, initialized on first use.
    ///
    /// # Panics
    ///
    /// Where this build does not link the device's runtime.
    pub fn client(&self) -> Client {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref device) => cubecl_cuda::CudaRuntime::client(device),
            #[cfg(feature = "hip")]
            Self::Hip(ref device) => cubecl_hip::HipRuntime::client(device),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal(ref device) => cubecl_metal::MetalRuntime::client(device),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(ref device) => <cubecl_wgpu::WgpuRuntime>::client(device),
            #[cfg(feature = "cpu")]
            Self::Cpu(ref device) => cubecl_cpu::CpuRuntime::client(device),
            #[cfg(feature = "described")]
            Self::Described(ref device) => cubecl_described::DescribedRuntime::client(device),
            #[allow(unreachable_patterns)]
            ref other => panic!("{other:?} belongs to a runtime this build does not link"),
        }
    }

    /// Release what the process holds on this device. See [`Runtime::release`].
    ///
    /// # Assumptions
    ///
    /// Nothing holds a client of the device, a tensor's included.
    ///
    /// # Guarantees
    ///
    /// On success, the device's server has dropped. The next client starts the device anew.
    ///
    /// # Errors
    ///
    /// When the device's runner does not reach the release in time. The server may still be
    /// serving.
    ///
    /// # Panics
    ///
    /// Where this build does not link the device's runtime.
    pub fn release(&self) -> Result<(), ServiceCloseError> {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref device) => cubecl_cuda::CudaRuntime::release(device),
            #[cfg(feature = "hip")]
            Self::Hip(ref device) => cubecl_hip::HipRuntime::release(device),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal(ref device) => cubecl_metal::MetalRuntime::release(device),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(ref device) => <cubecl_wgpu::WgpuRuntime>::release(device),
            #[cfg(feature = "cpu")]
            Self::Cpu(ref device) => cubecl_cpu::CpuRuntime::release(device),
            #[cfg(feature = "described")]
            Self::Described(ref device) => cubecl_described::DescribedRuntime::release(device),
            #[allow(unreachable_patterns)]
            ref other => panic!("{other:?} belongs to a runtime this build does not link"),
        }
    }

    /// Whether a tensor with `shape` and `strides` can be read as it lies, or
    /// has to be made contiguous first. A property of the runtime, which is why
    /// it is asked of the device rather than of the client.
    ///
    /// # Panics
    ///
    /// Where this build does not link the device's runtime.
    #[cfg_attr(not(any(any_runtime, feature = "described")), allow(unused_variables))]
    pub fn can_read_tensor(&self, shape: &Shape, strides: &Strides) -> bool {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => cubecl_cuda::CudaRuntime::can_read_tensor(shape, strides),
            #[cfg(feature = "hip")]
            Self::Hip(_) => cubecl_hip::HipRuntime::can_read_tensor(shape, strides),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal(_) => cubecl_metal::MetalRuntime::can_read_tensor(shape, strides),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(_) => <cubecl_wgpu::WgpuRuntime>::can_read_tensor(shape, strides),
            #[cfg(feature = "cpu")]
            Self::Cpu(_) => cubecl_cpu::CpuRuntime::can_read_tensor(shape, strides),
            #[cfg(feature = "described")]
            Self::Described(_) => {
                cubecl_described::DescribedRuntime::can_read_tensor(shape, strides)
            }
            #[allow(unreachable_patterns)]
            ref other => panic!("{other:?} belongs to a runtime this build does not link"),
        }
    }

    /// The ids of every device sharing `device_id`'s runtime and device type —
    /// and for a wgpu device, its graphics API, the same adapter on another
    /// being another device.
    ///
    /// Takes and returns ids in [`Device`]'s own encoding, so a caller holding
    /// one id can ask what else is on that device's runtime without unpacking
    /// the runtime itself. Whatever `device_id` spends the high byte on comes
    /// back on every id, untouched.
    pub fn enumerate(device_id: DeviceId) -> alloc::vec::Vec<DeviceId> {
        let Ok(runtime) = RuntimeId::of_device_id(device_id) else {
            return alloc::vec::Vec::new();
        };
        let outer = device_id.type_id & RuntimeId::OUTER_MASK;

        runtime
            .enumerate_devices_like(RuntimeId::strip(device_id))
            .into_iter()
            .map(|id| runtime.stamp(DeviceId::new(id.type_id | outer, id.index_id)))
            .collect()
    }

    /// Every device of every runtime this build links.
    ///
    /// What a caller listing "the devices" wants, now that one type covers them
    /// all — a runtime with no hardware present contributes nothing.
    pub fn enumerate_all() -> alloc::vec::Vec<Self> {
        #[allow(unused_mut)]
        let mut devices = alloc::vec::Vec::new();

        #[cfg(feature = "cuda")]
        devices.extend(
            cubecl_cuda::CudaRuntime::enumerate_all_devices()
                .into_iter()
                .map(|id| Self::Cuda(DeviceIdentity::from_id(id))),
        );
        #[cfg(feature = "hip")]
        devices.extend(
            cubecl_hip::HipRuntime::enumerate_all_devices()
                .into_iter()
                .map(|id| Self::Hip(DeviceIdentity::from_id(id))),
        );
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        devices.extend(
            cubecl_metal::MetalRuntime::enumerate_all_devices()
                .into_iter()
                .map(|id| Self::Metal(DeviceIdentity::from_id(id))),
        );
        #[cfg(feature = "wgpu")]
        devices.extend(
            <cubecl_wgpu::WgpuRuntime>::enumerate_all_devices()
                .into_iter()
                .map(|id| Self::Wgpu(DeviceIdentity::from_id(id))),
        );
        #[cfg(feature = "cpu")]
        devices.extend(
            cubecl_cpu::CpuRuntime::enumerate_all_devices()
                .into_iter()
                .map(|id| Self::Cpu(DeviceIdentity::from_id(id))),
        );

        devices
    }

    /// The runtime this device belongs to.
    pub fn runtime(&self) -> RuntimeId {
        match *self {
            Self::Cuda(_) => RuntimeId::Cuda,
            Self::Hip(_) => RuntimeId::Hip,
            Self::Metal(_) => RuntimeId::Metal,
            Self::Wgpu(_) => RuntimeId::Wgpu,
            Self::Cpu(_) => RuntimeId::Cpu,
            Self::Described(_) => RuntimeId::Described,
        }
    }

    /// How busy this device is, by the counter its card's driver or its platform keeps: NVML
    /// for an NVIDIA card, `gpu_busy_percent` for an AMD one and the idle residency of an Intel
    /// one on Linux, the GPU engine counters Task Manager reads on Windows, the accelerator's
    /// statistics in the I/O Registry on macOS, and the processor times for the CPU.
    ///
    /// The card decides which counter answers, not the runtime, so an NVIDIA card reads the same
    /// through CUDA as through wgpu. Asking creates the device's client, and a card's counter is
    /// opened the first time it is asked and kept for the life of the process.
    ///
    /// The Intel, Windows and CPU counters measure the time between two readings. A reading
    /// covers the time since the card was last asked, by any caller, and the first is
    /// [`UtilizationUnavailable::NoPreviousReading`].
    ///
    /// ```no_run
    /// use cubecl::Device;
    ///
    /// match Device::default().utilization() {
    ///     Ok(utilization) => println!("{}% busy", utilization.busy_percent),
    ///     Err(reason) => println!("no reading: {reason}"),
    /// }
    /// ```
    pub fn utilization(&self) -> Result<DeviceUtilization, UtilizationUnavailable> {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref device) => cubecl_cuda::CudaRuntime::utilization(device),
            #[cfg(feature = "hip")]
            Self::Hip(ref device) => cubecl_hip::HipRuntime::utilization(device),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal(ref device) => cubecl_metal::MetalRuntime::utilization(device),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(ref device) => <cubecl_wgpu::WgpuRuntime>::utilization(device),
            #[cfg(feature = "cpu")]
            Self::Cpu(ref device) => cubecl_cpu::CpuRuntime::utilization(device),
            Self::Described(_) => Err(UtilizationUnavailable::RuntimeReadsNoCounter),
            // Unlike `client`, a reason rather than a panic: watching a device must never take
            // the process down.
            #[allow(unreachable_patterns)]
            _ => Err(UtilizationUnavailable::RuntimeNotLinked),
        }
    }

    /// The current temperature of this device. Creates a client if needed.
    ///
    /// Returns a [`NoSuchReading`](UtilizationUnavailable::NoSuchReading) error on devices
    /// that don't report temperature.
    ///
    /// ```no_run
    /// use cubecl::Device;
    ///
    /// if let Ok(temperature) = Device::default().temperature() {
    ///     println!("{} °C", temperature.celsius);
    /// }
    /// ```
    pub fn temperature(&self) -> Result<DeviceTemperature, UtilizationUnavailable> {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref device) => cubecl_cuda::CudaRuntime::temperature(device),
            #[cfg(feature = "hip")]
            Self::Hip(ref device) => cubecl_hip::HipRuntime::temperature(device),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal(ref device) => cubecl_metal::MetalRuntime::temperature(device),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(ref device) => <cubecl_wgpu::WgpuRuntime>::temperature(device),
            #[cfg(feature = "cpu")]
            Self::Cpu(ref device) => cubecl_cpu::CpuRuntime::temperature(device),
            Self::Described(_) => Err(UtilizationUnavailable::RuntimeReadsNoCounter),
            #[allow(unreachable_patterns)]
            _ => Err(UtilizationUnavailable::RuntimeNotLinked),
        }
    }

    /// The power usage of this device, in Watt. Creates a client if needed.
    ///
    /// Returns a [`NoSuchReading`](UtilizationUnavailable::NoSuchReading) error on devices
    /// that don't report their power usage.
    ///
    /// ```no_run
    /// use cubecl::Device;
    ///
    /// if let Ok(power) = Device::default().power() {
    ///     println!("{} W", power.watts);
    /// }
    /// ```
    pub fn power(&self) -> Result<DevicePower, UtilizationUnavailable> {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref device) => cubecl_cuda::CudaRuntime::power(device),
            #[cfg(feature = "hip")]
            Self::Hip(ref device) => cubecl_hip::HipRuntime::power(device),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal(ref device) => cubecl_metal::MetalRuntime::power(device),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(ref device) => <cubecl_wgpu::WgpuRuntime>::power(device),
            #[cfg(feature = "cpu")]
            Self::Cpu(ref device) => cubecl_cpu::CpuRuntime::power(device),
            Self::Described(_) => Err(UtilizationUnavailable::RuntimeReadsNoCounter),
            #[allow(unreachable_patterns)]
            _ => Err(UtilizationUnavailable::RuntimeNotLinked),
        }
    }

    /// Description of this device (name, kind, memory, card, architecture, driver) read from
    /// the driver without starting a server on it, so it costs no context and no device memory.
    ///
    /// Returns `None` when the machine has no such device, the device is the runtime's "you
    /// choose" device, the runtime describes nothing without a server, or the build does not
    /// link the runtime.
    ///
    /// ```no_run
    /// use cubecl::Device;
    ///
    /// for device in Device::enumerate_all() {
    ///     if let Some(description) = device.description() {
    ///         println!("{} ({:?})", description.name, description.kind);
    ///     }
    /// }
    /// ```
    pub fn description(&self) -> Option<DeviceDescription> {
        match *self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ref device) => cubecl_cuda::CudaRuntime::description(device),
            #[cfg(feature = "hip")]
            Self::Hip(ref device) => cubecl_hip::HipRuntime::description(device),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal(ref device) => cubecl_metal::MetalRuntime::description(device),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(ref device) => <cubecl_wgpu::WgpuRuntime>::description(device),
            #[cfg(feature = "cpu")]
            Self::Cpu(ref device) => cubecl_cpu::CpuRuntime::description(device),
            #[cfg(feature = "described")]
            Self::Described(ref device) => cubecl_described::DescribedRuntime::description(device),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// The device a [`DeviceId`] in this type's encoding names.
    ///
    /// # Panics
    ///
    /// Where `device_id` names no runtime at all. An id only travels between
    /// builds of the same application, so this is a build mismatch rather than
    /// input to validate.
    pub fn from_id(device_id: DeviceId) -> Self {
        let runtime = RuntimeId::of_device_id(device_id);
        let inner = RuntimeId::strip(device_id);

        match runtime {
            Ok(RuntimeId::Cuda) => Self::Cuda(cubecl_core::device::Device::from_id(inner)),
            Ok(RuntimeId::Hip) => Self::Hip(cubecl_core::device::Device::from_id(inner)),
            Ok(RuntimeId::Metal) => Self::Metal(cubecl_core::device::Device::from_id(inner)),
            Ok(RuntimeId::Wgpu) => Self::Wgpu(cubecl_core::device::Device::from_id(inner)),
            Ok(RuntimeId::Cpu) => Self::Cpu(cubecl_core::device::Device::from_id(inner)),
            Ok(RuntimeId::Described) => {
                Self::Described(cubecl_core::device::Device::from_id(inner))
            }
            Err(other) => {
                panic!("device id {device_id} names the runtime tag {other}, which no runtime has")
            }
        }
    }

    /// This device's id, with its runtime stamped in the tag bits so ids from
    /// two runtimes cannot collide.
    pub fn to_id(&self) -> DeviceId {
        use cubecl_core::device::Device as _;

        let inner = match *self {
            Self::Cuda(ref device) => device.to_id(),
            Self::Hip(ref device) => device.to_id(),
            Self::Metal(ref device) => device.to_id(),
            Self::Wgpu(ref device) => device.to_id(),
            Self::Cpu(ref device) => device.to_id(),
            Self::Described(ref device) => device.to_id(),
        };

        self.runtime().stamp(inner)
    }
}

/// The runtimes this build links, most capable first.
///
/// A caller who did not choose wants a discrete accelerator over the portable
/// path over the CPU, which is not the order the features are declared in.
#[cfg(any_runtime)]
const LINKED: &[RuntimeId] = &[
    #[cfg(feature = "cuda")]
    RuntimeId::Cuda,
    #[cfg(feature = "hip")]
    RuntimeId::Hip,
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    RuntimeId::Metal,
    #[cfg(feature = "wgpu")]
    RuntimeId::Wgpu,
    #[cfg(feature = "cpu")]
    RuntimeId::Cpu,
];

impl RuntimeId {
    /// Whether this build links this runtime at all.
    fn is_linked(self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda => true,
            #[cfg(feature = "hip")]
            Self::Hip => true,
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal => true,
            #[cfg(feature = "wgpu")]
            Self::Wgpu => true,
            #[cfg(feature = "cpu")]
            Self::Cpu => true,
            #[cfg(feature = "described")]
            Self::Described => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// The devices of `device_id`'s own kind, in this runtime's own encoding —
    /// the id [`RuntimeId::strip`] leaves behind.
    #[cfg_attr(not(any_runtime), allow(unused_variables))]
    fn enumerate_devices_like(self, device_id: DeviceId) -> alloc::vec::Vec<DeviceId> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda => cubecl_cuda::CudaRuntime::enumerate_devices_like(device_id),
            #[cfg(feature = "hip")]
            Self::Hip => cubecl_hip::HipRuntime::enumerate_devices_like(device_id),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal => cubecl_metal::MetalRuntime::enumerate_devices_like(device_id),
            #[cfg(feature = "wgpu")]
            Self::Wgpu => <cubecl_wgpu::WgpuRuntime>::enumerate_devices_like(device_id),
            #[cfg(feature = "cpu")]
            Self::Cpu => cubecl_cpu::CpuRuntime::enumerate_devices_like(device_id),
            #[allow(unreachable_patterns)]
            _ => alloc::vec::Vec::new(),
        }
    }

    /// Whether this machine has the device `device_id` names, in this
    /// runtime's own encoding — the id [`RuntimeId::strip`] leaves behind.
    /// Where it does not, how many of that kind it has instead.
    #[cfg_attr(not(any_runtime), allow(unused_variables))]
    fn find_device(self, device_id: DeviceId) -> Result<(), usize> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda => cubecl_cuda::CudaRuntime::find_device(device_id),
            #[cfg(feature = "hip")]
            Self::Hip => cubecl_hip::HipRuntime::find_device(device_id),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal => cubecl_metal::MetalRuntime::find_device(device_id),
            #[cfg(feature = "wgpu")]
            Self::Wgpu => <cubecl_wgpu::WgpuRuntime>::find_device(device_id),
            #[cfg(feature = "cpu")]
            Self::Cpu => cubecl_cpu::CpuRuntime::find_device(device_id),
            #[allow(unreachable_patterns)]
            _ => Err(0),
        }
    }

    /// Whether this machine has hardware worth choosing this runtime for.
    ///
    /// Each runtime answers for itself — zero devices rather than a failure
    /// when its driver is missing, and no claim on a machine where all it has
    /// is a software fallback.
    #[cfg(any_runtime)]
    fn is_available(self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda => cubecl_cuda::CudaRuntime::is_available(),
            #[cfg(feature = "hip")]
            Self::Hip => cubecl_hip::HipRuntime::is_available(),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Self::Metal => cubecl_metal::MetalRuntime::is_available(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu => <cubecl_wgpu::WgpuRuntime>::is_available(),
            #[cfg(feature = "cpu")]
            Self::Cpu => cubecl_cpu::CpuRuntime::is_available(),
            // A card nobody has is never the one chosen for a caller.
            Self::Described => false,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// This runtime's own default device — which of its devices is best is the
    /// runtime's business, not this crate's.
    #[cfg(any_runtime)]
    fn default_device(self) -> Device {
        match self {
            Self::Cuda => Device::Cuda(Default::default()),
            Self::Hip => Device::Hip(Default::default()),
            Self::Metal => Device::Metal(Default::default()),
            Self::Wgpu => Device::Wgpu(Default::default()),
            Self::Cpu => Device::Cpu(Default::default()),
            Self::Described => Device::Described(Default::default()),
        }
    }
}

/// No answer yet. No real id can collide with it: [`Device::to_id`] writes a
/// runtime tag of 5 or less into bits 5 to 7, and this has all three set.
#[cfg(any_runtime)]
const UNPROBED: u32 = u32::MAX;

/// What [`Device::default`] settled on, packed as its [`DeviceId`].
///
/// Two threads racing here both run the same walk and store the same answer,
/// so the only cost of losing the race is having done the work twice.
#[cfg(any_runtime)]
static DEFAULT_DEVICE: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(UNPROBED);

/// The default device of the most capable runtime with hardware to run on.
///
/// Walks the runtimes this build links, most capable first, and takes the
/// first that reports a device — so a binary that links both CUDA and wgpu
/// lands on wgpu when it turns out there is no NVIDIA card, rather than
/// naming a device it cannot reach.
///
/// The last runtime in that order is taken without asking. There is nothing
/// left to fall back to, so its answer cannot change the outcome, and a build
/// that links one runtime — the usual one — probes nothing at all. Where a
/// probe does run, its result is kept for the life of the process: a device
/// appearing or disappearing later goes unnoticed.
#[cfg(any_runtime)]
impl Default for Device {
    fn default() -> Self {
        use core::sync::atomic::Ordering;

        let cached = DEFAULT_DEVICE.load(Ordering::Relaxed);
        if cached != UNPROBED {
            return Self::from_id(DeviceId::new((cached >> 16) as u16, cached as u16));
        }

        let device = Self::probe_default();
        let id = device.to_id();
        DEFAULT_DEVICE.store(
            ((id.type_id as u32) << 16) | id.index_id as u32,
            Ordering::Relaxed,
        );

        device
    }
}

#[cfg(any_runtime)]
impl Device {
    /// The walk [`Device::default`] caches the answer to.
    fn probe_default() -> Self {
        let (last, rest) = LINKED
            .split_last()
            .expect("`any_runtime` is set, so this build links at least one runtime");

        for runtime in rest {
            if runtime.is_available() {
                return runtime.default_device();
            }
        }

        last.default_device()
    }
}

/// A build that links no runtime has nothing to probe, so its default names the
/// CPU's device, the walk's last stop. Like any device of a runtime the build
/// left out, it is a value only: asking it for a client fails.
#[cfg(not(any_runtime))]
impl Default for Device {
    fn default() -> Self {
        Self::Cpu(CpuDevice)
    }
}

/// What lets this stand in wherever a runtime's own device type did: burn's
/// backends take a device through this trait, and are handed this one.
///
/// An identity needs no runtime, so a crate that names devices without
/// running anything builds without one.
impl DeviceIdentity for Device {
    fn from_id(device_id: DeviceId) -> Self {
        Self::from_id(device_id)
    }

    fn to_id(&self) -> DeviceId {
        Self::to_id(self)
    }
}

impl From<CudaDevice> for Device {
    fn from(device: CudaDevice) -> Self {
        Self::Cuda(device)
    }
}
impl From<AmdDevice> for Device {
    fn from(device: AmdDevice) -> Self {
        Self::Hip(device)
    }
}
impl From<MetalDevice> for Device {
    fn from(device: MetalDevice) -> Self {
        Self::Metal(device)
    }
}
impl From<WgpuDevice> for Device {
    fn from(device: WgpuDevice) -> Self {
        Self::Wgpu(device)
    }
}
impl From<DescribedDevice> for Device {
    fn from(device: DescribedDevice) -> Self {
        Self::Described(device)
    }
}
impl From<CpuDevice> for Device {
    fn from(device: CpuDevice) -> Self {
        Self::Cpu(device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The id has to survive the trip in both directions, or a device stored by
    /// id comes back as a different device — on a different runtime, even.
    #[test]
    fn a_device_id_round_trips_through_its_runtime() {
        let device = Device::Wgpu(WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(1)));

        let restored = Device::from_id(device.to_id());

        assert_eq!(device, restored);
    }

    /// The runtime rides in the three bits above the device type, which is
    /// what keeps two runtimes' devices from colliding on one id.
    #[test]
    fn a_device_id_names_its_runtime() {
        let device = Device::Wgpu(WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(1)));

        let id = device.to_id();

        assert_eq!(RuntimeId::of_device_id(id), Ok(device.runtime()));
    }

    /// The high byte is a nesting caller's to spend, so an id carrying one
    /// still names its runtime and still restores its device.
    #[test]
    fn a_nested_high_byte_does_not_change_what_an_id_names() {
        let device = Device::Wgpu(WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(1)));
        let id = device.to_id();

        let nested = DeviceId::new(id.type_id | 0xAB00, id.index_id);

        assert_eq!(RuntimeId::of_device_id(nested), Ok(device.runtime()));
        assert_eq!(RuntimeId::strip(nested), RuntimeId::strip(id));
        assert_eq!(Device::from_id(nested), device);
    }

    /// And stamping a runtime on writes the tag bits alone, so the high byte
    /// comes back out of a round trip untouched.
    #[test]
    fn stamping_a_runtime_leaves_the_high_byte_alone() {
        let inner = DeviceId::new(0x03, 7);

        let stamped = RuntimeId::Cpu.stamp(DeviceId::new(inner.type_id | 0xAB00, inner.index_id));

        assert_eq!(stamped.type_id & RuntimeId::OUTER_MASK, 0xAB00);
        assert_eq!(RuntimeId::of_device_id(stamped), Ok(RuntimeId::Cpu));
        assert_eq!(RuntimeId::strip(stamped), inner);
    }
}

#[cfg(all(test, feature = "described"))]
mod described_tests {
    use super::*;

    #[test]
    fn a_described_card_is_never_listed_with_the_devices() {
        let device = Device::described(cubecl_described::CardReport::Metal {
            report: cubecl_ir::devices::metal::MetalDeviceReport {
                name: "Apple M5".into(),
                supports_apple7: true,
                supports_apple10: true,
                supports_metal4: true,
                unified_memory: true,
                max_buffer_bytes: 8 << 30,
                recommended_max_working_set_bytes: 11 << 30,
                max_shared_memory_bytes: 32 << 10,
                max_cube_dim: (1024, 1024, 1024),
                core_count: None,
                physical: None,
            },
        })
        .expect("the report should describe a card");

        assert_eq!(Device::from_id(device.to_id()), device);
        assert!(!Device::enumerate_all().contains(&device));
        assert_ne!(Device::default(), device);
    }
}

#[cfg(all(test, any_runtime))]
mod default_tests {
    use super::*;

    /// Where this machine has hardware for any linked runtime, the walk has to
    /// land on one of them, or the client call right after it fails on a device
    /// nothing can reach. A build whose runtimes are all absent has no better
    /// answer to give, and still has to give one.
    #[test]
    fn the_default_device_is_one_this_machine_has() {
        let device = Device::default();

        if LINKED.iter().any(|runtime| runtime.is_available()) {
            assert!(
                device.runtime().is_available(),
                "{device:?} was chosen over a runtime this machine can actually run"
            );
        }
    }

    /// Through the device trait it is the same device as through its own
    /// methods, or a caller keyed on ids — burn — sees a different one.
    #[test]
    fn the_device_trait_agrees_with_the_inherent_methods() {
        fn round_trip<D: DeviceIdentity>(device: &D) -> D {
            D::from_id(device.to_id())
        }

        let device = Device::Wgpu(WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(1)));

        assert_eq!(DeviceIdentity::to_id(&device), device.to_id());
        assert_eq!(round_trip(&device), device);
    }

    /// The second call reads the cache rather than walking again, so it has to
    /// decode back to the same device.
    #[test]
    fn the_cached_default_decodes_back_to_the_same_device() {
        let first = Device::default();
        let second = Device::default();

        assert_eq!(first, second);
        assert_eq!(first.to_id(), second.to_id());
    }

    /// The sentinel has to be a value no real device can encode to, or the
    /// first device to hit it would be re-probed on every call.
    #[test]
    fn no_device_encodes_to_the_unprobed_sentinel() {
        for runtime in LINKED {
            let id = runtime.default_device().to_id();

            let encoded = ((id.type_id as u32) << 16) | id.index_id as u32;

            assert_ne!(encoded, UNPROBED);
        }
    }
}

#[cfg(test)]
mod named_tests {
    use super::*;

    /// A runtime this build left out is an error the caller can read, not a
    /// constructor that went missing from the API.
    #[test]
    fn an_unlinked_runtime_says_so() {
        for runtime in [
            RuntimeId::Cuda,
            RuntimeId::Hip,
            RuntimeId::Metal,
            RuntimeId::Wgpu,
            RuntimeId::Cpu,
            RuntimeId::Described,
        ] {
            if runtime.is_linked() {
                continue;
            }

            let named = match runtime {
                RuntimeId::Cuda => Device::cuda(0),
                RuntimeId::Hip => Device::rocm(0),
                RuntimeId::Metal => Device::metal(Default::default()),
                RuntimeId::Wgpu => Device::wgpu(Default::default()),
                RuntimeId::Cpu => Device::cpu(),
                // A described card is never named by index, only described.
                RuntimeId::Described => continue,
            };

            assert_eq!(named, Err(DeviceUnavailable::NotLinked(runtime)));
        }
    }

    /// An index past the end is caught here rather than at the client call,
    /// which is the whole point of these being fallible.
    #[test]
    fn an_index_past_the_end_is_an_error() {
        let far_past_any_machine = 4242;

        // And past what the id can carry, which must not wrap back onto the
        // first device.
        let wider_than_the_id = u16::MAX as usize + 1;
        let wider_than_a_wgpu_id = WgpuDeviceKind::MAX_INDEX + 1;

        for named in [
            Device::cuda(far_past_any_machine),
            Device::rocm(far_past_any_machine),
            Device::wgpu(WgpuDeviceKind::DiscreteGpu(far_past_any_machine)),
            Device::cuda(wider_than_the_id),
            Device::rocm(wider_than_the_id),
            Device::wgpu(WgpuDeviceKind::DiscreteGpu(wider_than_a_wgpu_id)),
        ] {
            assert!(
                matches!(
                    named,
                    Err(DeviceUnavailable::NotLinked(_) | DeviceUnavailable::NoSuchDevice { .. })
                ),
                "{named:?} was accepted for a device no machine has"
            );
        }
    }

    /// Where the walk found hardware, what it settled on has to be nameable,
    /// or the two ways of reaching a device disagree. Where it found none it
    /// still had to answer, and hands back a device this machine cannot run —
    /// which is exactly what the constructors exist to say no to.
    #[cfg(any_runtime)]
    #[test]
    fn the_default_device_can_be_named() {
        if !LINKED.iter().any(|runtime| runtime.is_available()) {
            return;
        }

        let named = match Device::default() {
            Device::Cuda(device) => Device::cuda(device.index),
            Device::Hip(device) => Device::rocm(device.index),
            Device::Metal(kind) => Device::metal(kind),
            Device::Wgpu(device) => {
                Device::wgpu(device.kind).and_then(|named| named.on(device.backend))
            }
            Device::Cpu(_) => Device::cpu(),
            Device::Described(_) => unreachable!("a described card should never be the default"),
        };

        assert_eq!(named, Ok(Device::default()));
    }

    /// A device is one of its own peers, or a caller gathering them — for a
    /// collective — leaves itself out, and a pinned device picks up peers on
    /// some other API that are other devices with clients of their own.
    #[test]
    fn a_device_is_among_those_enumerated_with_it() {
        let named = [
            Device::cuda(0),
            Device::cpu(),
            Device::wgpu(WgpuDeviceKind::DiscreteGpu(0)),
            Device::vulkan(WgpuDeviceKind::DiscreteGpu(0)),
            Device::gl(WgpuDeviceKind::Other(0)),
            // The one that names no adapter of its own, on `Auto` and pinned.
            Device::wgpu(WgpuDeviceKind::DefaultDevice),
            Device::gl(WgpuDeviceKind::DefaultDevice),
        ];

        for device in named.into_iter().flatten() {
            let peers = Device::enumerate(device.to_id());

            assert!(
                peers.contains(&device.to_id()),
                "{device:?} among {peers:?}"
            );
        }
    }

    /// Pinning a graphics API is a wgpu question. Asking it of a device of
    /// some other runtime is a miss, not a device that quietly ignores it.
    #[test]
    fn only_a_wgpu_device_can_be_pinned_to_a_backend() {
        let pinned = Device::Cuda(CudaDevice::new(0)).on(WgpuBackend::Vulkan);

        assert!(matches!(
            pinned,
            Err(DeviceUnavailable::NoSuchDevice {
                runtime: RuntimeId::Cuda,
                ..
            })
        ));
    }

    /// The same device on two graphics APIs must not be the same device, or
    /// one client serves both and the second caller gets the first's backend.
    #[test]
    fn a_pinned_device_is_a_device_of_its_own() {
        let Ok(auto) = Device::wgpu(WgpuDeviceKind::default()) else {
            return;
        };

        let Ok(vulkan) = Device::vulkan(WgpuDeviceKind::default()) else {
            return;
        };

        assert_ne!(auto, vulkan);
        assert_ne!(auto.to_id(), vulkan.to_id());
        assert_eq!(Device::from_id(vulkan.to_id()), vulkan);
    }

    /// An externally registered device is passed through: enumeration cannot
    /// see one, so asking would always say no.
    #[test]
    fn an_existing_device_is_not_looked_for() {
        let named = Device::wgpu(WgpuDeviceKind::Existing(7));

        match RuntimeId::Wgpu.is_linked() {
            true => assert_eq!(
                named,
                Ok(Device::Wgpu(WgpuDevice::new(WgpuDeviceKind::Existing(7))))
            ),
            false => assert_eq!(named, Err(DeviceUnavailable::NotLinked(RuntimeId::Wgpu))),
        }
    }

    /// Pinning an API on one changes nothing, so it is not looked for either:
    /// there is no API left to ask.
    #[test]
    fn an_existing_device_can_be_pinned() {
        let existing = Device::Wgpu(WgpuDevice::new(WgpuDeviceKind::Existing(7)));

        let expected = match RuntimeId::Wgpu.is_linked() {
            true => Ok(existing.clone()),
            false => Err(DeviceUnavailable::NotLinked(RuntimeId::Wgpu)),
        };

        assert_eq!(existing.on(WgpuBackend::Vulkan), expected);
        assert_eq!(Device::gl(WgpuDeviceKind::Existing(7)), expected);
    }
}
