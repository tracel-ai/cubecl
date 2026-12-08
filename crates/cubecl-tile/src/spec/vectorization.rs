//! The width each operand is bound at: the device's ceiling, the layout's [`ElemAlignment`], and
//! the [`VectorRequirement`]s a kernel states, settled by [`Vectorization`].

use crate::layout::ElemAlignment;
use crate::space::base::Space;
use crate::space::dimension::Dimension;

/// Why an operand's width must be narrower than the device reads it at.
///
/// A requirement is about the tiles of an operand a component touches, never about the memory
/// they live in: a microkernel is handed tiles and does not know whether its walker staged them.
/// That holds because an operand keeps one width down the whole chain — the global buffer is
/// bound at it, a stage the ring fills keeps it, a fragment loads the stage at it — so every
/// requirement on an operand, from every component, narrows the same width.
///
/// # Assumptions
///
/// A requirement's elements lie along the operand's contiguous dimension, and an
/// [`Access`](Self::Access) stretch starts at a multiple of its own length, as every tile is a
/// regular cut of its parent: a width dividing the length then never has a line cross the end of
/// a stretch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorRequirement<O> {
    /// A component reads or writes `operand`'s tiles in stretches of `elements` consecutive
    /// elements, so the width divides them.
    Access { operand: O, elements: usize },
    /// A component reads or writes `operand` one element at a time, as out of shared-memory
    /// atomics, which hand back a scalar: the width is one.
    Elementwise { operand: O },
    /// The launch binds `operand` masked, as it does where a tile reaches past the operand's edge
    /// along its contiguous dimension: a masked access is tested a line at a time, so a line that
    /// straddled the edge would be clipped whole. A width dividing an extent the derivation knows
    /// never straddles it ([`MaskedExtent`]).
    Masked { operand: O, extent: MaskedExtent },
    /// A component lines `operand` together with `with`, one line of each per step, as a register
    /// block lines the rhs along `n` with its accumulator: the two share one width, the narrowest
    /// of what every operand lined with either admits alone.
    Together { operand: O, with: O },
    /// The launch binds `operand`'s buffer, whose layout is aligned to `alignment` elements along
    /// its innermost axis: a line must read its elements and no others.
    Aligned {
        operand: O,
        alignment: ElemAlignment,
    },
}

/// The edge a [`Masked`](VectorRequirement::Masked) operand's lines are tested against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskedExtent {
    /// The operand's extent along its contiguous dimension, known when the launch is derived: every
    /// line of a width dividing it lies wholly before the edge or wholly past it.
    Known(usize),
    /// An edge no derivation can divide — an extent stated only at launch, or a length the kernel
    /// reads up to at run time — so the width is one.
    Unknown,
}

impl<O: Copy + Eq> VectorRequirement<O> {
    /// `operand` masked along `dimension` of `space`, its contiguous dimension: at the dimension's
    /// extent where the space states it, at an [`Unknown`](MaskedExtent::Unknown) edge where it is
    /// dynamic.
    pub fn masked(operand: O, space: &Space, dimension: Dimension) -> Self {
        let extent = if space.is_dynamic(dimension) {
            MaskedExtent::Unknown
        } else {
            MaskedExtent::Known(space.extent(dimension))
        };
        VectorRequirement::Masked { operand, extent }
    }

    /// The operand this requirement narrows.
    pub fn operand(&self) -> O {
        match self {
            VectorRequirement::Access { operand, .. }
            | VectorRequirement::Elementwise { operand }
            | VectorRequirement::Masked { operand, .. }
            | VectorRequirement::Together { operand, .. }
            | VectorRequirement::Aligned { operand, .. } => *operand,
        }
    }

    /// This requirement on the operands `operand` maps its own onto, where it maps every one: what
    /// a family running a shared microkernel on its own operands requires of them. `None` for an
    /// operand the family binds no buffer for, as a product it keeps in registers.
    pub fn restated<P>(self, operand: impl Fn(O) -> Option<P>) -> Option<VectorRequirement<P>> {
        Some(match self {
            VectorRequirement::Access {
                operand: at,
                elements,
            } => VectorRequirement::Access {
                operand: operand(at)?,
                elements,
            },
            VectorRequirement::Elementwise { operand: at } => VectorRequirement::Elementwise {
                operand: operand(at)?,
            },
            VectorRequirement::Masked {
                operand: at,
                extent,
            } => VectorRequirement::Masked {
                operand: operand(at)?,
                extent,
            },
            VectorRequirement::Together { operand: at, with } => VectorRequirement::Together {
                operand: operand(at)?,
                with: operand(with)?,
            },
            VectorRequirement::Aligned {
                operand: at,
                alignment,
            } => VectorRequirement::Aligned {
                operand: operand(at)?,
                alignment,
            },
        })
    }

    /// Whether a line of `width` meets this requirement.
    pub fn admits(&self, width: usize) -> bool {
        match self {
            VectorRequirement::Access { elements, .. } => elements.is_multiple_of(width),
            VectorRequirement::Elementwise { .. } => width == 1,
            VectorRequirement::Masked {
                extent: MaskedExtent::Known(extent),
                ..
            } => extent.is_multiple_of(width),
            VectorRequirement::Masked {
                extent: MaskedExtent::Unknown,
                ..
            } => width == 1,
            VectorRequirement::Aligned { alignment, .. } => alignment.admits(width),
            // Settled across the operands it lines together by `width`, not by either alone.
            VectorRequirement::Together { .. } => true,
        }
    }
}

/// The requirements every component of a launch enqueued, and the widths they settle.
///
/// A routine starts the pass with its own accesses and hands it to its microkernel, which adds
/// its own and hands it to the ones it is built from: the pass walks down as the kernel does.
///
/// # Assumptions
///
/// Every `widest(member)` a [`width`](Self::width) is asked with is at least one.
///
/// # Guarantees
///
/// [`width`](Self::width) answers a power of two, at most `widest(member)` for every operand lined
/// together with the one asked, that every requirement on each of them admits; one where nothing
/// wider is admitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vectorization<O> {
    requirements: Requirements<O>,
}

impl<O: Copy + Eq> Vectorization<O> {
    pub fn new() -> Self {
        Self {
            requirements: Requirements(Vec::new()),
        }
    }

    /// Adds `requirement` to the ones the width of its operand settles under.
    pub fn require(&mut self, requirement: VectorRequirement<O>) {
        self.requirements.0.push(requirement);
    }

    /// Every requirement `shared` holds, restated on this pass's operands through `operand`
    /// ([`VectorRequirement::restated`]): how a family hands a shared microkernel its own pass,
    /// one multiplication's operands at a time.
    pub fn restate<S: Copy + Eq>(
        &mut self,
        shared: Vectorization<S>,
        operand: impl Fn(S) -> Option<O>,
    ) {
        self.requirements
            .0
            .extend(shared.requirements.restated(operand));
    }

    /// The width `operand` binds at: the widest power of two, at most `widest(member)` for
    /// `operand` and every operand lined together with it through
    /// [`Together`](VectorRequirement::Together) pairs, that every requirement on each of them
    /// admits.
    pub fn width(&self, operand: O, widest: impl Fn(O) -> usize) -> usize {
        self.requirements.width(operand, widest)
    }
}

/// The requirements a pass holds, in the order they were enqueued.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Requirements<O>(
    /// Every requirement: an Arrival Usage, scanned whole for an operand's.
    pub Vec<VectorRequirement<O>>,
);

impl<O: Copy + Eq> Requirements<O> {
    /// Each requirement restated on other operands through `operand`, the ones it maps none of
    /// left out.
    fn restated<'a, P: 'a>(
        &'a self,
        operand: impl Fn(O) -> Option<P> + 'a,
    ) -> impl Iterator<Item = VectorRequirement<P>> + 'a {
        self.0
            .iter()
            .copied()
            .filter_map(move |requirement| requirement.restated(&operand))
    }

    fn width(&self, operand: O, widest: impl Fn(O) -> usize) -> usize {
        let members = self.lined(operand);
        let ceiling = members
            .iter()
            .map(|&member| widest(member))
            .min()
            .expect("the operands lined together should include the one asked");
        self.widest_admitted(&members, ceiling)
    }

    /// `operand` and every operand lined together with it through a chain of
    /// [`Together`](VectorRequirement::Together) pairs, `operand` first.
    fn lined(&self, operand: O) -> Vec<O> {
        let mut lined = vec![operand];
        let mut next = 0;
        while let Some(&at) = lined.get(next) {
            for other in self
                .0
                .iter()
                .filter_map(|requirement| requirement.partner_of(at))
            {
                if !lined.contains(&other) {
                    lined.push(other);
                }
            }
            next += 1;
        }
        lined
    }

    /// The widest power of two, at most `widest`, every requirement on any of `members` admits.
    fn widest_admitted(&self, members: &[O], widest: usize) -> usize {
        let admitted = |width: usize| {
            self.0
                .iter()
                .filter(|requirement| members.contains(&requirement.operand()))
                .all(|requirement| requirement.admits(width))
        };
        let mut width = widest.next_power_of_two();
        while width > 1 && (width > widest || !admitted(width)) {
            width /= 2;
        }
        width
    }
}

impl<O: Copy + Eq> VectorRequirement<O> {
    /// The operand this requirement lines `at` together with, where it is a
    /// [`Together`](VectorRequirement::Together) pair holding `at`.
    fn partner_of(&self, at: O) -> Option<O> {
        let VectorRequirement::Together { operand, with } = *self else {
            return None;
        };
        [(operand, with), (with, operand)]
            .into_iter()
            .find(|(member, _)| *member == at)
            .map(|(_, partner)| partner)
    }
}

impl<O: Copy + Eq> Default for Vectorization<O> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Operands lined together share one width, the narrowest any of them admits alone — through a
    /// chain of pairs too; an operand lined with none keeps its own.
    #[test]
    fn operands_lined_together_share_the_narrowest_width() {
        let mut vectorization = Vectorization::new();
        vectorization.require(VectorRequirement::Access {
            operand: 'c',
            elements: 2,
        });
        vectorization.require(VectorRequirement::Together {
            operand: 'a',
            with: 'b',
        });
        vectorization.require(VectorRequirement::Together {
            operand: 'b',
            with: 'c',
        });
        for operand in ['a', 'b', 'c'] {
            assert_eq!(vectorization.width(operand, |_| 8), 2, "{operand}");
        }
        assert_eq!(vectorization.width('d', |_| 8), 8);
    }

    /// A buffer aligned to fewer elements than the device reads narrows the width to what it
    /// admits.
    #[test]
    fn the_width_reads_the_buffer_whole_lines() {
        let mut vectorization = Vectorization::new();
        vectorization.require(VectorRequirement::Aligned {
            operand: 'a',
            alignment: ElemAlignment::new(&[4, 12], &[12, 1]),
        });
        assert_eq!(vectorization.width('a', |_| 8), 4);
        vectorization.require(VectorRequirement::Aligned {
            operand: 'b',
            alignment: ElemAlignment::ONE,
        });
        assert_eq!(vectorization.width('b', |_| 8), 1);
    }

    /// A masked operand binds at a width dividing its extent along its contiguous dimension, so no
    /// line straddles the edge; at one where the edge is unknown.
    #[test]
    fn a_masked_operand_binds_at_a_width_dividing_its_extent() {
        let mut vectorization = Vectorization::new();
        vectorization.require(VectorRequirement::Masked {
            operand: 'a',
            extent: MaskedExtent::Known(151_936),
        });
        assert_eq!(vectorization.width('a', |_| 8), 8);
        vectorization.require(VectorRequirement::Masked {
            operand: 'b',
            extent: MaskedExtent::Known(1_003),
        });
        assert_eq!(vectorization.width('b', |_| 8), 1);
        vectorization.require(VectorRequirement::Masked {
            operand: 'c',
            extent: MaskedExtent::Known(100),
        });
        assert_eq!(vectorization.width('c', |_| 8), 4);
        vectorization.require(VectorRequirement::Masked {
            operand: 'd',
            extent: MaskedExtent::Unknown,
        });
        assert_eq!(vectorization.width('d', |_| 8), 1);
    }

    /// A shared microkernel's requirements land on the operands the family binds; one on an
    /// operand it keeps in registers, and a pair lined with one, land nowhere.
    #[test]
    fn a_restated_requirement_lands_on_the_bound_operand() {
        let mut shared = Vectorization::new();
        shared.require(VectorRequirement::Access {
            operand: 'l',
            elements: 4,
        });
        shared.require(VectorRequirement::Access {
            operand: 'o',
            elements: 1,
        });
        shared.require(VectorRequirement::Together {
            operand: 'r',
            with: 'o',
        });
        let mut family = Vectorization::new();
        family.restate(shared, |operand| match operand {
            'l' => Some('a'),
            'r' => Some('b'),
            _ => None,
        });
        assert_eq!(family.width('a', |_| 8), 4);
        assert_eq!(family.width('b', |_| 8), 8);
    }

    #[test]
    fn the_width_divides_every_access() {
        let mut vectorization = Vectorization::new();
        vectorization.require(VectorRequirement::Access {
            operand: 'a',
            elements: 24,
        });
        assert_eq!(vectorization.width('a', |_| 16), 8);
        vectorization.require(VectorRequirement::Access {
            operand: 'a',
            elements: 12,
        });
        assert_eq!(vectorization.width('a', |_| 16), 4);
        assert_eq!(vectorization.width('b', |_| 16), 16);
    }

    #[test]
    fn an_elementwise_access_is_scalar() {
        let mut vectorization = Vectorization::new();
        vectorization.require(VectorRequirement::Access {
            operand: 'a',
            elements: 8,
        });
        vectorization.require(VectorRequirement::Elementwise { operand: 'a' });
        assert_eq!(vectorization.width('a', |_| 8), 1);
    }

    #[test]
    fn the_width_never_exceeds_the_widest_it_is_given() {
        let vectorization = Vectorization::<char>::new();
        assert_eq!(vectorization.width('a', |_| 2), 2);
        assert_eq!(vectorization.width('a', |_| 3), 2);
        assert_eq!(vectorization.width('a', |_| 1), 1);
    }

    #[test]
    fn together_linked_stored_piece_steps_down_until_every_member_admits() {
        let mut vectorization = Vectorization::new();
        vectorization.require(VectorRequirement::Aligned {
            operand: 'a',
            alignment: ElemAlignment::stored_piece(4),
        });
        vectorization.require(VectorRequirement::Access {
            operand: 'b',
            elements: 2,
        });
        vectorization.require(VectorRequirement::Together {
            operand: 'a',
            with: 'b',
        });
        assert_eq!(vectorization.width('a', |_| 8), 1);
        assert_eq!(vectorization.width('b', |_| 8), 1);
    }
}
