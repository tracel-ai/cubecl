//! Cross-loader deduplication for concurrent compilations of identical kernels.

mod coordinator;
mod follower;
mod leader;
mod publisher;

pub use coordinator::{FlightClaim, FlightCoordinator};
pub use follower::FlightFollower;
pub use leader::FlightLeader;
pub use publisher::{FlightKey, FlightOutcome};
