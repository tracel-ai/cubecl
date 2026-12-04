//! What the tests share: device inputs with their host copies, tile tensors built from them,
//! and the comparison and outcome a test ends on.

mod correctness;
mod hand_off;
mod outcome;
mod stored_spec;
mod stubs;
mod test_tensor;
mod tile_input;

pub use correctness::*;
pub use hand_off::*;
pub use outcome::*;
pub use stored_spec::*;
pub use test_tensor::*;
pub use tile_input::*;

/// `count` stages in flight at once.
pub fn in_flight(count: usize) -> cubecl_tile::stage::Pipelining {
    cubecl_tile::stage::Pipelining {
        in_flight_stage_count: core::num::NonZeroUsize::new(count)
            .expect("in_flight: a walk keeps at least one stage in flight"),
        fragments: cubecl_tile::stage::FragmentLoads::Whole,
    }
}
