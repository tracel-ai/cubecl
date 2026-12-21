mod analyzer;
mod domain;
mod linear;
mod prover;
mod refiner;
#[cfg(test)]
pub(crate) mod test_support;

pub use analyzer::IntRangeValue;
pub use domain::{Congruence, IntDomain, IntDomainState, IntRange};
pub(crate) use prover::BoundsProver;
pub use prover::{BoundsDiagnostic, BoundsVerdict};
