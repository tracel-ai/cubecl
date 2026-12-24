use std::sync::Mutex;

use cubecl_ir::devices::{card::CardReport, hip::HipDeviceReportError};
use cubecl_server::{
    device::DescribedDevice,
    runtime::{DeviceDescription, DeviceKind},
};

use crate::card::{Card, CardRuntime};

/// Every card this process described, at its device's index. None is ever removed.
static CARDS: Mutex<Vec<Card>> = Mutex::new(Vec::new());

/// Why a report was not described as a device.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DescribeError {
    #[error(transparent)]
    Hip(#[from] HipDeviceReportError),
    #[error("a process describes at most {limit_count} cards")]
    TooManyCards { limit_count: usize },
}

/// Registers described cards and answers them by device.
#[derive(Debug)]
pub struct CardRegistrar;

impl CardRegistrar {
    /// Registers the card of `report` at the next device, `free_bytes` of its memory free where
    /// they are known.
    pub fn register(
        report: CardReport,
        free_bytes: Option<u64>,
    ) -> Result<DescribedDevice, DescribeError> {
        let mut card = Self::to_card(report, free_bytes)?;

        let mut cards = CARDS
            .lock()
            .expect("the card registry should not be poisoned");
        let index = cards.len();
        let limit_count = usize::from(u16::MAX);
        if index >= limit_count {
            return Err(DescribeError::TooManyCards { limit_count });
        }
        // Leaked once per card: a server's name is `'static`, and a card outlives its servers.
        let name = format!("described-{}-{index}", card.name);
        card.name = Box::leak(name.into_boxed_str());
        cards.push(card);

        Ok(DescribedDevice { index })
    }

    pub fn card(device: &DescribedDevice) -> Option<Card> {
        CARDS
            .lock()
            .expect("the card registry should not be poisoned")
            .get(device.index)
            .cloned()
    }
}

impl CardRegistrar {
    /// The card of `report`, named by its runtime's kind alone.
    fn to_card(report: CardReport, free_bytes: Option<u64>) -> Result<Card, DescribeError> {
        let properties = report.to_device_properties()?;
        let target_properties = report.to_target_properties();
        let (runtime, name, integrated, physical) = match &report {
            CardReport::Hip { report, .. } => (
                CardRuntime::Hip,
                &report.name,
                report.integrated,
                &report.physical,
            ),
            CardReport::Cuda { report, .. } => {
                (CardRuntime::Cuda, &report.name, false, &report.physical)
            }
            CardReport::Metal { report } => (
                CardRuntime::Metal,
                &report.name,
                report.unified_memory,
                &report.physical,
            ),
            _ => unreachable!("every card report of this version should be matched"),
        };
        let kind = match integrated {
            true => DeviceKind::Integrated,
            false => DeviceKind::Discrete,
        };
        let mut description = DeviceDescription::new(name.clone(), kind);
        description.physical = physical.clone();
        description.max_memory = properties.memory.max_memory();
        let capacity_bytes = description.max_memory.into_iter().chain(free_bytes).min();
        // HIP's server reads no free figure from its driver, those of CUDA and Metal do.
        let reads_free_bytes = runtime != CardRuntime::Hip || free_bytes.is_some();

        Ok(Card {
            name: match runtime {
                CardRuntime::Hip => "hip",
                CardRuntime::Cuda => "cuda",
                CardRuntime::Metal => "metal",
            },
            properties,
            target_properties,
            runtime,
            description,
            capacity_bytes,
            reported_capacity_bytes: capacity_bytes.filter(|_| reads_free_bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use cubecl_ir::{
        devices::{Codegen, cuda::CudaDeviceReport},
        nvidia::CudaToolkitVersion,
    };
    use cubecl_server::server::MetadataBindingInfo;

    use super::*;
    use crate::cards::{hip_card, metal_report};

    /// What a card of `report` uploads of an info of two static words and one dynamic.
    fn uploaded(report: CardReport) -> Vec<u64> {
        let device =
            CardRegistrar::register(report, None).expect("the report should describe a card");
        let card = CardRegistrar::card(&device).expect("the card was just registered");
        let info = MetadataBindingInfo::new(vec![1, 2, 3], 2);
        card.runtime.to_uploaded_words(info)
    }

    #[test]
    fn a_hip_card_uploads_the_whole_info() {
        let words = uploaded(hip_card(1 << 30));

        assert_eq!(words, [1, 2, 3]);
    }

    #[test]
    fn a_cuda_card_uploads_the_dynamic_tail_of_the_info() {
        let report = CudaDeviceReport {
            name: "NVIDIA GeForce RTX 4090".into(),
            compute_capability: 89,
            memory_bytes: 1 << 30,
            plane_lane_count: 32,
            max_shared_memory_bytes: 64 << 10,
            max_cube_unit_count: 1024,
            max_cube_dim: (1024, 1024, 1024),
            max_cube_count: (65535, 65535, 65535),
            multiprocessor_count: None,
            last_level_cache_bytes: None,
            host_memory_import: true,
            physical: None,
        };

        let words = uploaded(CardReport::Cuda {
            report,
            codegen: Codegen::Llvm,
            toolkit: CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1,
        });

        assert_eq!(words, [3]);
    }

    #[test]
    fn a_metal_card_uploads_no_info() {
        let report = metal_report();

        let words = uploaded(CardReport::Metal { report });

        assert!(words.is_empty());
    }
}
