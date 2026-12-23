use std::sync::Mutex;

use cubecl_common::device::Device;
use cubecl_environment::collections::HashMap;
use cubecl_ir::devices::{card::CardReport, hip::HipDeviceReportError};
use cubecl_server::{
    device::DescribedDevice,
    runtime::{DeviceDescription, DeviceKind},
};

use crate::{
    card::{Card, InfoUpload},
    group::{CardDescription, CardGroup},
};

/// Every card this process described, at its device's index. None is ever removed.
static CARDS: Mutex<Vec<Card>> = Mutex::new(Vec::new());

/// Why a report was not described as a device.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DescribeError {
    #[error(transparent)]
    Hip(#[from] HipDeviceReportError),
    #[error("a process describes at most {limit_count} cards")]
    TooManyCards { limit_count: usize },
    #[error("a link names card {position} of a group of {card_count}")]
    UnknownCard { position: usize, card_count: usize },
}

/// Registers described cards and answers them by device.
#[derive(Debug)]
pub struct CardRegistrar;

impl CardRegistrar {
    /// Registers the cards of `group` at consecutive devices, or none of them.
    pub fn register(group: CardGroup) -> Result<Vec<DescribedDevice>, DescribeError> {
        let described = group
            .cards
            .into_iter()
            .map(Self::describe)
            .collect::<Result<Vec<_>, _>>()?;
        let card_count = described.len();
        let mut linked = group.peer_access.keys().flat_map(|&(from, to)| [from, to]);
        if let Some(position) = linked.find(|&position| position >= card_count) {
            return Err(DescribeError::UnknownCard {
                position,
                card_count,
            });
        }

        let mut cards = CARDS
            .lock()
            .expect("the card registry should not be poisoned");
        let first = cards.len();
        let limit_count = usize::from(u16::MAX);
        if first + described.len() > limit_count {
            return Err(DescribeError::TooManyCards { limit_count });
        }
        for (position, (kind, mut card)) in described.into_iter().enumerate() {
            // Leaked once per card: a server's name is `'static`, and a card outlives its servers.
            card.name = Box::leak(format!("described-{kind}-{}", cards.len()).into_boxed_str());
            card.transport = group.transport.clone();
            card.peer_access = group
                .peer_access
                .iter()
                .filter(|((from, _), _)| *from == position)
                .map(|(&(_, to), &access)| (DescribedDevice::new(first + to).to_id(), access))
                .collect();
            cards.push(card);
        }

        Ok((first..cards.len()).map(DescribedDevice::new).collect())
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
    /// The card of `description` and the kind of its runtime, not yet named or linked.
    fn describe(description: CardDescription) -> Result<(&'static str, Card), DescribeError> {
        let CardDescription {
            report,
            free_bytes,
            throughputs,
        } = description;
        let properties = report.to_device_properties()?;
        let target_properties = report.to_target_properties();
        let mut description = Self::description(&report);
        description.max_memory = properties.memory.max_memory();
        let capacity_bytes = match free_bytes {
            None => description.max_memory,
            Some(free) => Some(description.max_memory.map_or(free, |total| total.min(free))),
        };
        // HIP's server reads no free figure from its driver, those of CUDA and Metal do.
        let (kind, metal, info_upload, reads_free_bytes) = match report {
            CardReport::Hip { .. } => ("hip", false, InfoUpload::Whole, false),
            CardReport::Cuda { .. } => ("cuda", false, InfoUpload::DynamicTail, true),
            CardReport::Metal { .. } => ("metal", true, InfoUpload::Nothing, true),
        };
        let reported_capacity_bytes =
            capacity_bytes.filter(|_| reads_free_bytes || free_bytes.is_some());
        let card = Card {
            name: kind,
            properties,
            target_properties,
            metal,
            info_upload,
            description,
            capacity_bytes,
            reported_capacity_bytes,
            throughputs: throughputs.into_iter().collect(),
            transport: None,
            peer_access: HashMap::default(),
        };

        Ok((kind, card))
    }

    /// The card as its driver would name it, its memory left to its properties.
    fn description(report: &CardReport) -> DeviceDescription {
        let (name, integrated, physical) = match report {
            CardReport::Hip { report, .. } => (&report.name, report.integrated, &report.physical),
            CardReport::Cuda { report, .. } => (&report.name, false, &report.physical),
            CardReport::Metal { report } => (&report.name, report.unified_memory, &report.physical),
        };
        let kind = match integrated {
            true => DeviceKind::Integrated,
            false => DeviceKind::Discrete,
        };
        let mut description = DeviceDescription::new(name.clone(), kind);
        description.physical = physical.clone();
        description
    }
}

#[cfg(test)]
mod tests {
    use cubecl_ir::{
        devices::{
            Codegen, cuda::CudaDeviceReport, hip::HipDeviceReport, metal::MetalDeviceReport,
        },
        nvidia::CudaToolkitVersion,
    };
    use cubecl_server::server::MetadataBindingInfo;

    use super::*;

    /// What a card of `report` uploads of an info of two static words and one dynamic.
    fn uploaded(report: CardReport) -> Vec<u64> {
        let group = CardGroup {
            cards: vec![CardDescription {
                report,
                free_bytes: None,
                throughputs: Vec::new(),
            }],
            transport: None,
            peer_access: Default::default(),
        };
        let devices = CardRegistrar::register(group).expect("the report should describe a card");
        let device = devices[0].clone();
        let card = CardRegistrar::card(&device).expect("the card was just registered");
        let info = MetadataBindingInfo::new(vec![1, 2, 3], 2);
        card.info_upload.words(info)
    }

    #[test]
    fn a_hip_card_uploads_the_whole_info() {
        let report = HipDeviceReport {
            arch_name: "gfx1201".into(),
            name: "AMD Radeon".into(),
            memory_bytes: 1 << 30,
            plane_lane_count: 32,
            multiprocessor_count: None,
            max_shared_memory_bytes: 64 << 10,
            max_cube_count: (65535, 65535, 65535),
            max_cube_unit_count: 1024,
            max_cube_dim: (1024, 1024, 1024),
            alignment_bytes: 256,
            integrated: false,
            host_memory_import: true,
            physical: None,
        };

        let words = uploaded(CardReport::Hip {
            report,
            codegen: Codegen::Llvm,
        });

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
        let report = MetalDeviceReport {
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
        };

        let words = uploaded(CardReport::Metal { report });

        assert!(words.is_empty());
    }
}
