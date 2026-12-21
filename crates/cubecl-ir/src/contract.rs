use alloc::vec::Vec;
use core::fmt::{Display, Formatter};
use pliron::derive::format;

const NO_MIN_LEN: u64 = 0;
const NON_EMPTY_MIN_LEN: u64 = 1;
const NO_DIVISOR: u64 = 1;

/// A relation between buffer lengths and the launch shape. A length is counted in the elements
/// the kernel sees, the number its `buffer_len` reads, and a binding is the position of the
/// buffer among the kernel's buffers.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[format]
pub enum ContractFact {
    /// The buffer holds at least one element.
    #[format("`<` $binding `>`")]
    BufferNonEmpty { binding: usize },
    /// The buffer holds at least one element per unit of the launch, so every absolute position
    /// is inside it. It only holds for a static grid.
    #[format("`<` $binding `>`")]
    BufferCoversGrid { binding: usize },
    /// The buffer holds at least `min_len` elements.
    #[format("`<` $binding `, ` $min_len `>`")]
    BufferLenAtLeast { binding: usize, min_len: u64 },
    /// The length of the buffer is a multiple of `divisor`, which is not zero.
    #[format("`<` $binding `, ` $divisor `>`")]
    BufferLenMultipleOf { binding: usize, divisor: u32 },
    /// Both buffers hold the same number of elements.
    #[format("`<` $lhs_binding `, ` $rhs_binding `>`")]
    BufferLenEqual {
        lhs_binding: usize,
        rhs_binding: usize,
    },
}

/// Who answers for the facts of a contract.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[format]
pub enum ContractTrust {
    /// The host checks every fact against the launch and refuses it when one fails.
    #[default]
    HostChecked,
    /// The caller promises the facts hold and nothing checks them.
    TrustedUnsafe,
}

/// The facts a launch promises, shared by the kernel's compilation and the launch that checks
/// them. An empty contract promises nothing.
///
/// # Guarantees
///
/// A host-checked contract is only attached to a launch that was validated against its facts,
/// and every fact is stated in the kernel's own elements. A trusted contract carries no such
/// validation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
#[format("`<` $trust ` ` vec($facts, Char(`,`)) `>`")]
pub struct LaunchContract {
    pub facts: Vec<ContractFact>,
    pub trust: ContractTrust,
}

impl ContractFact {
    /// The fewest elements this fact says buffer `binding` holds.
    pub fn min_len_of(&self, binding: usize) -> u64 {
        match self {
            Self::BufferNonEmpty { binding: bound } if *bound == binding => NON_EMPTY_MIN_LEN,
            Self::BufferLenAtLeast {
                binding: bound,
                min_len,
            } if *bound == binding => *min_len,
            _ => NO_MIN_LEN,
        }
    }

    /// The number this fact says the length of buffer `binding` is a multiple of.
    pub fn divisor_of(&self, binding: usize) -> u64 {
        match self {
            Self::BufferLenMultipleOf {
                binding: bound,
                divisor,
            } if *bound == binding && *divisor != 0 => u64::from(*divisor),
            _ => NO_DIVISOR,
        }
    }
}

impl Display for ContractFact {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BufferNonEmpty { binding } => write!(f, "buffer {binding} is not empty"),
            Self::BufferCoversGrid { binding } => {
                write!(f, "buffer {binding} holds one element per unit of the grid")
            }
            Self::BufferLenAtLeast { binding, min_len } => {
                write!(f, "buffer {binding} holds at least {min_len} elements")
            }
            Self::BufferLenMultipleOf { binding, divisor } => {
                write!(
                    f,
                    "the length of buffer {binding} is a multiple of {divisor}"
                )
            }
            Self::BufferLenEqual {
                lhs_binding,
                rhs_binding,
            } => write!(
                f,
                "buffers {lhs_binding} and {rhs_binding} have the same length"
            ),
        }
    }
}

impl LaunchContract {
    /// A contract whose `facts` the host checks at every launch.
    pub fn checked(facts: Vec<ContractFact>) -> Self {
        Self {
            facts,
            trust: ContractTrust::HostChecked,
        }
    }

    /// A contract whose `facts` nothing checks.
    ///
    /// # Safety
    ///
    /// Every fact must hold for every launch of a kernel compiled under the contract, with the
    /// lengths its `buffer_len` reads and the grid it is launched over.
    pub unsafe fn trusted(facts: Vec<ContractFact>) -> Self {
        Self {
            facts,
            trust: ContractTrust::TrustedUnsafe,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Whether `other` promises something else. An empty contract promises nothing, so its
    /// trust does not tell contracts apart.
    pub fn differs_from(&self, other: &Self) -> bool {
        self.facts != other.facts || (!other.is_empty() && self.trust != other.trust)
    }

    /// The fewest elements the facts say buffer `binding` holds.
    pub fn min_len_of(&self, binding: usize) -> u64 {
        self.facts
            .iter()
            .map(|fact| fact.min_len_of(binding))
            .max()
            .unwrap_or(NO_MIN_LEN)
    }

    /// The number the facts say the length of buffer `binding` is a multiple of, the least
    /// common multiple of every divisor stated. A multiple too large for `u64` is left out.
    pub fn divisor_of(&self, binding: usize) -> u64 {
        self.facts
            .iter()
            .map(|fact| fact.divisor_of(binding))
            .fold(NO_DIVISOR, Self::joined_divisor)
    }
}

impl LaunchContract {
    fn joined_divisor(known: u64, next: u64) -> u64 {
        (known / Self::gcd(known, next))
            .checked_mul(next)
            .unwrap_or(known)
    }

    fn gcd(mut left: u64, mut right: u64) -> u64 {
        while right != 0 {
            (left, right) = (right, left % right);
        }
        left
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use pliron::{
        context::Context,
        parsable::{Parsable, parse_from_str},
        printable::Printable,
        result::ExpectOk,
    };

    fn round_trip(contract: LaunchContract) {
        let mut ctx = Context::default();
        let printed = alloc::format!("{}", contract.disp(&ctx));
        let parsed = parse_from_str(LaunchContract::parser(()), &mut ctx, &printed);
        assert_eq!(parsed.expect_ok(&ctx), contract, "{printed}");
    }

    #[test]
    fn contract_round_trips_every_fact() {
        round_trip(LaunchContract::checked(vec![
            ContractFact::BufferNonEmpty { binding: 0 },
            ContractFact::BufferCoversGrid { binding: 1 },
            ContractFact::BufferLenAtLeast {
                binding: 2,
                min_len: 4096,
            },
            ContractFact::BufferLenMultipleOf {
                binding: 3,
                divisor: 8,
            },
            ContractFact::BufferLenEqual {
                lhs_binding: 0,
                rhs_binding: 1,
            },
        ]));
    }

    #[test]
    fn contract_round_trips_a_trusted_contract() {
        // SAFETY: the contract is only printed and parsed, never compiled under.
        let contract =
            unsafe { LaunchContract::trusted(vec![ContractFact::BufferNonEmpty { binding: 7 }]) };
        round_trip(contract);
    }

    #[test]
    fn contract_states_the_strongest_length_and_divisor() {
        let contract = LaunchContract::checked(vec![
            ContractFact::BufferNonEmpty { binding: 0 },
            ContractFact::BufferLenAtLeast {
                binding: 0,
                min_len: 6,
            },
            ContractFact::BufferLenAtLeast {
                binding: 1,
                min_len: 99,
            },
            ContractFact::BufferLenMultipleOf {
                binding: 0,
                divisor: 4,
            },
            ContractFact::BufferLenMultipleOf {
                binding: 0,
                divisor: 6,
            },
        ]);
        assert_eq!(contract.min_len_of(0), 6);
        assert_eq!(contract.divisor_of(0), 12);
        assert_eq!(contract.divisor_of(1), 1);
        assert_eq!(contract.min_len_of(2), 0);
    }

    #[test]
    fn a_zero_divisor_states_nothing() {
        let contract = LaunchContract::checked(vec![ContractFact::BufferLenMultipleOf {
            binding: 0,
            divisor: 0,
        }]);
        assert_eq!(contract.divisor_of(0), 1);
    }

    #[test]
    fn a_kernel_whose_definition_and_id_disagree_on_contract_trust_is_refused() {
        let facts = vec![ContractFact::BufferNonEmpty { binding: 0 }];
        let checked = LaunchContract::checked(facts.clone());
        // SAFETY: only the comparison is exercised, no kernel is compiled under the contract.
        let trusted = unsafe { LaunchContract::trusted(facts) };
        assert!(checked.differs_from(&trusted));
        assert!(!checked.differs_from(&checked.clone()));
    }

    #[test]
    fn empty_contracts_are_equal_whatever_their_trust() {
        // SAFETY: an empty contract promises nothing.
        let trusted = unsafe { LaunchContract::trusted(Vec::new()) };
        assert!(!LaunchContract::default().differs_from(&trusted));
    }
}
