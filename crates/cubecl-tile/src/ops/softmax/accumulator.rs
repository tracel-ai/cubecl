//! The running max and sum of every slice an online softmax takes in ([`SoftmaxAccumulator`]).

use core::f64::consts::LN_2;

use cubecl::prelude::*;

use super::online::OnlineSoftmaxState;
use crate::algebra::constant::{Integer, IntegerExpand};

/// Accumulates the running max and sum of each of `slices` slices of a score, block after block,
/// in its holder's registers.
///
/// # Assumptions
///
/// Every array and shared slice it is handed holds at least `slices` values a plane.
///
/// # Guarantees
///
/// It holds exactly `slices` maxima and sums: every function reads and writes within them.
#[derive(CubeType)]
pub struct SoftmaxAccumulator<E: Float> {
    /// Each slice's running max and sum.
    state: OnlineSoftmaxState<E>,
    #[cube(comptime)]
    slices: usize,
}

#[cube]
impl<E: Float> SoftmaxAccumulator<E> {
    /// The state of `slices` slices before any block is taken in: each max the minimum value, each
    /// sum zero.
    pub fn empty_of_slices(#[comptime] slices: usize) -> SoftmaxAccumulator<E> {
        let mut max = Array::<E>::new(slices);
        let mut sum = Array::<E>::new(slices);
        #[unroll]
        for i in 0..slices {
            max[i] = E::min_value();
            sum[i] = E::from_int(0);
        }
        SoftmaxAccumulator::<E> {
            state: OnlineSoftmaxState::<E> { max, sum },
            slices,
        }
    }

    /// Every slice's running max and sum.
    pub fn state(&self) -> &OnlineSoftmaxState<E> {
        &self.state
    }

    /// A copy of every slice's max and sum.
    pub fn to_state(&self) -> OnlineSoftmaxState<E> {
        let mut max = Array::<E>::new(self.slices);
        let mut sum = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            max[i] = self.state.max[i];
            sum[i] = self.state.sum[i];
        }
        OnlineSoftmaxState::<E> { max, sum }
    }

    /// Each slice's `1 / sum`, zero for a slice whose every cell was masked.
    pub fn recip_sum(&self) -> Array<E> {
        let mut recip = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            recip[i] = live_recip::<E>(self.state.sum[i]);
        }
        recip
    }

    /// Each slice's `correction · 1 / sum`.
    pub fn corrected_recip_sum(&self, correction: &Array<E>) -> Array<E> {
        let recip = self.recip_sum();
        let mut factor = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            factor[i] = correction[i] * recip[i];
        }
        factor
    }

    /// Each slice's `first · second · 1 / sum`: a merge's correction and a fold's, both owed by
    /// a sum taken before either.
    pub fn twice_corrected_recip_sum(&self, first: &Array<E>, second: &Array<E>) -> Array<E> {
        let recip = self.recip_sum();
        let mut factor = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            factor[i] = first[i] * second[i] * recip[i];
        }
        factor
    }

    /// Every slice's max and sum moved on past one more logit, `sinks` holding one a slice, that
    /// carries no value. Returns each slice's `exp(max before − max after)`. One of the two
    /// exponents is always zero, so neither overflows, and a slice with nothing live yet takes the
    /// logit as its max and a sum of one.
    pub fn fold_sinks(&mut self, sinks: &Array<E>) -> Array<E> {
        let mut factors = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            let max = self.state.max[i].max(sinks[i]);
            factors[i] = (self.state.max[i] - max).exp();
            self.state.sum[i] = self.state.sum[i] * factors[i] + (sinks[i] - max).exp();
            self.state.max[i] = max;
        }
        factors
    }

    /// Each slice's logsumexp, `max + ln(sum)`; the minimum value for a slice whose every cell was
    /// masked.
    pub fn logsumexp(&self) -> Array<E> {
        let mut values = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            values[i] = live_logsumexp::<E>(self.state.max[i], self.state.sum[i]);
        }
        values
    }

    /// Each slice's offset `max · log2_e` for a base-2 exponential, infinite for a slice whose
    /// `max` is still the minimum value.
    pub fn exp2_offsets(&self, max: &Array<E>, log2_e: E) -> Array<E> {
        let mut offsets = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            offsets[i] = exp2_offset::<E>(max[i], log2_e);
        }
        offsets
    }

    /// One minimum value a slice: the floor a block's maxima are taken from.
    pub fn floor(&self) -> Array<E> {
        let mut floor = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            floor[i] = E::min_value();
        }
        floor
    }

    /// The max each slice moves on to past a block whose own max is `raw · scale`: the block's
    /// max less `probability_scale_exponent · ln 2` where that rises above the slice's, the slice's
    /// otherwise, so every probability under it is at most `2^probability_scale_exponent`.
    pub fn followed(
        &self,
        raw: &Array<E>,
        scale: E,
        #[comptime] probability_scale_exponent: u32,
    ) -> Array<E> {
        let mut followed = Array::<E>::new(self.slices);
        let offset = E::new(comptime!(probability_scale_exponent as f64 * LN_2));
        #[unroll]
        for i in 0..self.slices {
            followed[i] = followed_max::<E>(self.state.max[i], raw[i] * scale, offset);
        }
        followed
    }

    /// Each slice's `exp(max − merged)`, what its sum is multiplied by once its max moves on to
    /// `merged`.
    pub fn corrections_to(&self, merged: &Array<E>) -> Array<E> {
        let mut correction = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            correction[i] = (self.state.max[i] - merged[i]).exp();
        }
        correction
    }

    /// The max over `planes` planes of each slice's max, as `maxima` holds them plane major.
    pub fn merged_max(&self, maxima: &mut Shared<[E]>, #[comptime] planes: usize) -> Array<E> {
        let slices = self.slices;
        let mut max = Array::<E>::new(slices);
        #[unroll]
        for i in 0..slices {
            max[i] = E::min_value();
            #[unroll]
            for p in 0..planes {
                max[i] = max[i].max(maxima[plane_slot(p, slices, i)]);
            }
        }
        max
    }

    /// Adds a block's `sum` to each slice's.
    pub fn accumulate_sums(&mut self, sum: &Array<E>) {
        #[unroll]
        for i in 0..self.slices {
            self.state.sum[i] += sum[i];
        }
    }

    /// Every slice's max moved on to `max`, its sum multiplied by its `factors`, the slice's
    /// [`corrections_to`](Self::corrections_to) `max`.
    pub fn accumulate_moved_on(&mut self, factors: &Array<E>, max: &Array<E>) {
        #[unroll]
        for i in 0..self.slices {
            self.state.sum[i] *= factors[i];
            self.state.max[i] = max[i];
        }
    }

    /// Every slice's max set to `max` and its sum to the `planes` planes' sums, as `sums` holds
    /// them plane major.
    pub fn accumulate_merged(
        &mut self,
        sums: &mut Shared<[E]>,
        max: &Array<E>,
        #[comptime] planes: usize,
    ) {
        let slices = self.slices;
        #[unroll]
        for i in 0..slices {
            let mut sum = E::from_int(0);
            #[unroll]
            for p in 0..planes {
                sum += sums[plane_slot(p, slices, i)];
            }
            self.state.sum[i] = sum;
            self.state.max[i] = max[i];
        }
    }

    /// Each slice's max written into `maxima` at `plane`'s slots.
    pub fn write_maxima(&self, maxima: &mut Shared<[E]>, plane: usize) {
        #[unroll]
        for i in 0..self.slices {
            maxima[plane_slot(plane, self.slices, i)] = self.state.max[i];
        }
    }

    /// Each slice's sum under `correction` written into `sums` at `plane`'s slots.
    pub fn write_corrected_sums(
        &self,
        sums: &mut Shared<[E]>,
        plane: usize,
        correction: &Array<E>,
    ) {
        #[unroll]
        for i in 0..self.slices {
            sums[plane_slot(plane, self.slices, i)] = correction[i] * self.state.sum[i];
        }
    }
}

/// `1 / sum`, or zero for a slice whose every cell was masked, its sum zero.
#[cube(harness)]
fn live_recip<E: Float>(sum: E) -> E {
    let live = sum > E::from_int(0);
    select(live, sum.recip(), E::from_int(0))
}

/// A slice's logsumexp, `max + ln(sum)`, or the minimum value for a slice whose every cell was
/// masked, its sum zero.
#[cube(harness)]
fn live_logsumexp<E: Float>(max: E, sum: E) -> E {
    let live = sum > E::from_int(0);
    select(live, max + sum.ln(), E::min_value())
}

/// A slice's offset in base 2, `max · log2_e`, or infinity for a slice whose max is still the
/// minimum value, nothing live in it yet.
#[cube(harness)]
fn exp2_offset<E: Float>(max: E, log2_e: E) -> E {
    let live = max > E::min_value();
    select(live, max * log2_e, E::new(f64::INFINITY))
}

/// The max a slice moves on to from its `kept` max past a block whose max is `block_max`: the
/// block's max less `offset` where that is higher. A masked block's `block_max`, the minimum value,
/// less `offset` rounds to at most the minimum value, so it leaves `kept`.
#[cube(harness)]
fn followed_max<E: Float>(kept: E, block_max: E, offset: E) -> E {
    kept.max(block_max - offset)
}

/// The slot of slice `slice` of plane `plane` in a cube's shared list of `slices` slots a plane,
/// plane major: where the planes merging one state meet.
#[cube(harness)]
fn plane_slot(plane: usize, #[comptime] slices: usize, slice: usize) -> usize {
    plane.times(slices.runtime()).plus(slice)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// A plane's slots follow every slot of the planes before it.
    #[test]
    fn a_plane_slot_follows_the_earlier_planes_slots() {
        assert_eq!(plane_slot::harness::<TestRuntime>(2, 4, 1), 9);
    }

    #[test]
    fn a_live_sum_reads_its_reciprocal() {
        assert_eq!(live_recip::harness::<TestRuntime, f32>(4.0), 0.25);
    }

    #[test]
    fn a_masked_sum_reads_zero() {
        assert_eq!(live_recip::harness::<TestRuntime, f32>(0.0), 0.0);
    }

    #[test]
    fn a_live_slice_logsumexp_is_its_max_plus_the_log_of_its_sum() {
        let got = live_logsumexp::harness::<TestRuntime, f32>(2.0, 1.0f32.exp());
        assert!((got - 3.0).abs() < 1e-6, "{got}");
    }

    #[test]
    fn a_masked_slice_logsumexp_is_the_minimum_value() {
        assert_eq!(
            live_logsumexp::harness::<TestRuntime, f32>(2.0, 0.0),
            f32::MIN
        );
    }

    #[test]
    fn a_live_slice_offset_is_its_max_in_base_2() {
        assert_eq!(exp2_offset::harness::<TestRuntime, f32>(3.0, 2.0), 6.0);
    }

    #[test]
    fn a_slice_with_nothing_live_offsets_by_infinity() {
        assert_eq!(
            exp2_offset::harness::<TestRuntime, f32>(f32::MIN, 2.0),
            f32::INFINITY
        );
    }

    /// A block whose max rises half a unit past the slice's, `1 + 2`, moves the kept max: no
    /// rise is too small to follow.
    #[test]
    fn a_rise_of_the_scores_moves_the_kept_max_however_small() {
        assert_eq!(
            followed_max::harness::<TestRuntime, f32>(1.0, 3.5, 2.0),
            1.5
        );
    }

    #[test]
    fn scores_under_the_slices_max_keep_the_kept_max() {
        assert_eq!(
            followed_max::harness::<TestRuntime, f32>(1.0, 2.5, 2.0),
            1.0
        );
    }

    #[test]
    fn a_first_live_block_places_the_kept_max_its_offset_below() {
        assert_eq!(
            followed_max::harness::<TestRuntime, f32>(f32::MIN, 5.0, 2.0),
            3.0
        );
    }

    #[test]
    fn a_masked_block_leaves_the_kept_max() {
        assert_eq!(
            followed_max::harness::<TestRuntime, f32>(1.0, f32::MIN, 2.0),
            1.0
        );
    }

    #[test]
    fn a_masked_block_leaves_a_slice_with_nothing_live_at_the_minimum_value() {
        assert_eq!(
            followed_max::harness::<TestRuntime, f32>(f32::MIN, f32::MIN, 2.0),
            f32::MIN
        );
    }
}
