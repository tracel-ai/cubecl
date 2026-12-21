use alloc::{format, string::String};
use cubecl_ir::{
    contract::{ContractFact, ContractTrust, LaunchContract},
    settings::Dim3,
};

const ZERO_DIVISOR: u32 = 0;
const NON_EMPTY_MIN_LEN: u64 = 1;

/// The fact of a launch contract that the launch breaks, and how.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractViolation {
    pub fact: ContractFact,
    pub reason: String,
}

impl ContractViolation {
    pub fn to_message(&self) -> String {
        format!("{}, but {}", self.fact, self.reason)
    }
}

/// Checks a launch against the contract its kernel was compiled under, with the lengths the
/// kernel's `buffer_len` reads: counted in the kernel's own elements, by binding position.
///
/// A launch whose grid is dynamic has no size on the host, so a fact about the grid never holds
/// for it.
pub struct ContractValidator<'a> {
    contract: &'a LaunchContract,
    cube_dim: Dim3,
    cube_count: Option<Dim3>,
    buffer_lens: &'a [u64],
}

impl<'a> ContractValidator<'a> {
    pub fn new(
        contract: &'a LaunchContract,
        cube_dim: Dim3,
        cube_count: Option<Dim3>,
        buffer_lens: &'a [u64],
    ) -> Self {
        Self {
            contract,
            cube_dim,
            cube_count,
            buffer_lens,
        }
    }

    /// The first fact of a host-checked contract that the launch breaks. A trusted contract is
    /// never checked.
    pub fn validate(&self) -> Result<(), ContractViolation> {
        match self.contract.trust {
            ContractTrust::TrustedUnsafe => Ok(()),
            ContractTrust::HostChecked => self.check_facts(),
        }
    }
}

impl ContractValidator<'_> {
    fn check_facts(&self) -> Result<(), ContractViolation> {
        self.contract.facts.iter().try_for_each(|fact| {
            self.holds(fact).map_err(|reason| ContractViolation {
                fact: *fact,
                reason,
            })
        })
    }

    fn holds(&self, fact: &ContractFact) -> Result<(), String> {
        match *fact {
            ContractFact::BufferNonEmpty { binding } => self.at_least(binding, NON_EMPTY_MIN_LEN),
            ContractFact::BufferCoversGrid { binding } => self.covers_grid(binding),
            ContractFact::BufferLenAtLeast { binding, min_len } => self.at_least(binding, min_len),
            ContractFact::BufferLenMultipleOf { binding, divisor } => {
                self.multiple_of(binding, divisor)
            }
            ContractFact::BufferLenEqual {
                lhs_binding,
                rhs_binding,
            } => self.equal(lhs_binding, rhs_binding),
        }
    }

    fn len_of(&self, binding: usize) -> Result<u64, String> {
        self.buffer_lens
            .get(binding)
            .copied()
            .ok_or_else(|| format!("no buffer is bound at position {binding}"))
    }

    fn at_least(&self, binding: usize, min_len: u64) -> Result<(), String> {
        let len = self.len_of(binding)?;
        (len >= min_len)
            .then_some(())
            .ok_or_else(|| format!("buffer {binding} holds {len}"))
    }

    fn covers_grid(&self, binding: usize) -> Result<(), String> {
        let len = u128::from(self.len_of(binding)?);
        let units = self.grid_units()?;
        (len >= units)
            .then_some(())
            .ok_or_else(|| format!("buffer {binding} holds {len} for a grid of {units} units"))
    }

    fn multiple_of(&self, binding: usize, divisor: u32) -> Result<(), String> {
        let len = self.len_of(binding)?;
        let divides = divisor != ZERO_DIVISOR && len % u64::from(divisor) == 0;
        divides
            .then_some(())
            .ok_or_else(|| format!("buffer {binding} holds {len}"))
    }

    fn equal(&self, lhs_binding: usize, rhs_binding: usize) -> Result<(), String> {
        let (lhs, rhs) = (self.len_of(lhs_binding)?, self.len_of(rhs_binding)?);
        (lhs == rhs).then_some(()).ok_or_else(|| {
            format!("buffer {lhs_binding} holds {lhs} and buffer {rhs_binding} holds {rhs}")
        })
    }

    /// The units of the launch, saturating: a grid too large to count is larger than any buffer.
    fn grid_units(&self) -> Result<u128, String> {
        let cubes = self
            .cube_count
            .ok_or_else(|| String::from("the grid is dynamic, so its size is not known"))?;
        Ok([
            cubes.x,
            cubes.y,
            cubes.z,
            self.cube_dim.x,
            self.cube_dim.y,
            self.cube_dim.z,
        ]
        .into_iter()
        .fold(1u128, |units, extent| {
            units.saturating_mul(u128::from(extent))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};

    const CUBE_DIM: Dim3 = Dim3::new_1d(64);
    const GRID: Dim3 = Dim3::new_1d(4);
    const GRID_UNITS: u64 = 256;

    fn validate(
        facts: Vec<ContractFact>,
        cube_count: Option<Dim3>,
        lens: &[u64],
    ) -> Result<(), ContractViolation> {
        let contract = LaunchContract::checked(facts);
        ContractValidator::new(&contract, CUBE_DIM, cube_count, lens).validate()
    }

    #[test]
    fn validate_buffer_non_empty_rejects_zero_len() {
        let fact = ContractFact::BufferNonEmpty { binding: 0 };
        assert!(validate(vec![fact], Some(GRID), &[1]).is_ok());
        let violation = validate(vec![fact], Some(GRID), &[0]).unwrap_err();
        assert_eq!(violation.fact, fact);
    }

    #[test]
    fn validate_buffer_covers_grid_rejects_short_buffer() {
        let fact = ContractFact::BufferCoversGrid { binding: 0 };
        assert!(validate(vec![fact], Some(GRID), &[GRID_UNITS]).is_ok());
        assert!(validate(vec![fact], Some(GRID), &[GRID_UNITS - 1]).is_err());
    }

    #[test]
    fn validate_buffer_covers_grid_rejects_dynamic_cube_count() {
        let fact = ContractFact::BufferCoversGrid { binding: 0 };
        let violation = validate(vec![fact], None, &[u64::MAX]).unwrap_err();
        assert!(violation.reason.contains("dynamic"));
    }

    #[test]
    fn validate_buffer_len_multiple_of_checks_remainder() {
        let fact = ContractFact::BufferLenMultipleOf {
            binding: 0,
            divisor: 4,
        };
        assert!(validate(vec![fact], Some(GRID), &[12]).is_ok());
        assert!(validate(vec![fact], Some(GRID), &[0]).is_ok());
        assert!(validate(vec![fact], Some(GRID), &[13]).is_err());
        let zero = ContractFact::BufferLenMultipleOf {
            binding: 0,
            divisor: 0,
        };
        assert!(validate(vec![zero], Some(GRID), &[0]).is_err());
    }

    #[test]
    fn validate_buffer_len_equal_rejects_mismatch() {
        let fact = ContractFact::BufferLenEqual {
            lhs_binding: 0,
            rhs_binding: 1,
        };
        assert!(validate(vec![fact], Some(GRID), &[5, 5]).is_ok());
        assert!(validate(vec![fact], Some(GRID), &[5, 6]).is_err());
    }

    #[test]
    fn validate_refuses_a_binding_the_launch_does_not_have() {
        let fact = ContractFact::BufferLenAtLeast {
            binding: 3,
            min_len: 0,
        };
        assert!(validate(vec![fact], Some(GRID), &[9]).is_err());
    }

    #[test]
    fn validate_skips_a_trusted_contract() {
        // SAFETY: the validator never reads a trusted contract, so no fact is relied on.
        let contract =
            unsafe { LaunchContract::trusted(vec![ContractFact::BufferNonEmpty { binding: 0 }]) };
        let validator = ContractValidator::new(&contract, CUBE_DIM, None, &[0]);
        assert!(validator.validate().is_ok());
    }
}
