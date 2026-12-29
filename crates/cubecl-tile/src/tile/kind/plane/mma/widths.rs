//! The widths a manual-mma fragment's registers take, bound at allocation to the instruction's
//! `vector_size`: one per role, and for a block-scaled fragment its values' per role and its
//! scales'; and a block-scaled fragment's elements, its codes' per role and its scales', bound at
//! allocation to the instruction's form ([`BlockScaledOperands`](crate::BlockScaledOperands)).

use cubecl::prelude::*;

define_size!(pub NL);
define_size!(pub NR);
define_size!(pub NA);
define_size!(pub NLB);
define_size!(pub NRB);
define_size!(pub NSB);
define_scalar!(pub LhsCodes);
define_scalar!(pub RhsCodes);
define_scalar!(pub BlockScale);
