use cubecl_common::device::{Device, DeviceId};

/// No runtime's device types reach it, so a described card never shares a runner with a real one.
const DESCRIBED_TYPE_ID: u16 = 31;

/// A card known from its report alone, named by the order it was described in.
#[derive(Clone, PartialEq, Eq, Default, Hash)]
pub struct DescribedDevice {
    /// The index of the card among the ones this process described.
    pub index: usize,
}

impl core::fmt::Debug for DescribedDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_fmt(format_args!("DescribedDevice({})", self.index))
    }
}

impl Device for DescribedDevice {
    fn from_id(device_id: DeviceId) -> Self {
        Self {
            index: device_id.index_id as usize,
        }
    }

    fn to_id(&self) -> DeviceId {
        DeviceId {
            type_id: DESCRIBED_TYPE_ID,
            index_id: super::index::index_id(self.index),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_round_trips_its_id() {
        let device = DescribedDevice { index: 3 };

        assert_eq!(DescribedDevice::from_id(device.to_id()), device);
    }
}
