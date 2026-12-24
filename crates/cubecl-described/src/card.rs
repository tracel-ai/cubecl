use cubecl_ir::{DeviceProperties, TargetProperties};
use cubecl_server::{runtime::DeviceDescription, server::MetadataBindingInfo};

/// What a server of one described card starts from.
#[derive(Clone, Debug)]
pub struct Card {
    /// The runtime name of this card alone, so what is kept under a name is never shared with
    /// the real card or another described one.
    pub name: &'static str,
    pub properties: DeviceProperties,
    pub target_properties: TargetProperties,
    pub runtime: CardRuntime,
    pub description: DeviceDescription,
    /// What its server may hold, `None` where the report bounds nothing.
    pub capacity_bytes: Option<u64>,
    /// What the available memory counts down from, `None` where the card's server answers no
    /// figure.
    pub reported_capacity_bytes: Option<u64>,
}

/// The runtime that serves a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardRuntime {
    Hip,
    Cuda,
    Metal,
}

impl CardRuntime {
    /// The words of a launch's info the runtime uploads to card memory: HIP all of them, CUDA
    /// the dynamic tail, passing the rest by value, and Metal none, handing them to the encoder.
    pub fn to_uploaded_words(self, info: MetadataBindingInfo) -> Vec<u64> {
        match self {
            Self::Hip => info.data,
            Self::Cuda => info
                .data
                .into_iter()
                .skip(info.dynamic_metadata_offset)
                .collect(),
            Self::Metal => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_runtime_uploads_its_own_part_of_an_info() {
        let uploaded = [CardRuntime::Hip, CardRuntime::Cuda, CardRuntime::Metal]
            .map(|runtime| runtime.to_uploaded_words(MetadataBindingInfo::new(vec![1, 2, 3], 2)));

        assert_eq!(uploaded, [vec![1, 2, 3], vec![3], vec![]]);
    }
}
