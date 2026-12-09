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

    /// Each slice's running max raised to a block's `raw` max times `scale`.
    pub fn raised_to(&self, raw: &Array<E>, scale: E) -> Array<E> {
        let mut max = Array::<E>::new(self.slices);
        #[unroll]
        for i in 0..self.slices {
            max[i] = self.state.max[i].max(raw[i] * scale);
        }
        max
    }

    /// The max each slice moves on to: its own max where `max`, its scores', is within
    /// `headroom` octaves of it, and `raised` octaves below `max` otherwise.
    pub fn followed(
        &self,
        max: &Array<E>,
        #[comptime] headroom: u32,
        #[comptime] raised: u32,
    ) -> Array<E> {
        let mut followed = Array::<E>::new(self.slices);
        let room = E::new(comptime!(headroom as f64 * LN_2));
        let below = E::new(comptime!(raised as f64 * LN_2));
        #[unroll]
        for i in 0..self.slices {
            followed[i] = match headroom {
                0 => max[i],
                _ => max_past_headroom::<E>(max[i], self.state.max[i], room, below),
            };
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

    /// Whether any slice's `max` rose past its own, every factor set to one.
    pub fn moved_past(&self, factors: &mut Array<E>, max: &Array<E>) -> bool {
        let mut moved = false;
        #[unroll]
        for i in 0..self.slices {
            moved = moved || max[i] > self.state.max[i];
            factors[i] = E::from_int(1);
        }
        moved
    }

    /// Adds a block's `sum` to each slice's.
    pub fn accumulate_sums(&mut self, sum: &Array<E>) {
        #[unroll]
        for i in 0..self.slices {
            self.state.sum[i] += sum[i];
        }
    }

    /// Every slice's sum and max moved on to `max`, `factors` set to each slice's
    /// `exp(max before − max after)`.
    pub fn accumulate_moved_on(&mut self, factors: &mut Array<E>, max: &Array<E>) {
        #[unroll]
        for i in 0..self.slices {
            factors[i] = (self.state.max[i] - max[i]).exp();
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

/// The max a slice moves on to: `below` under its scores' `max` where that rises more than
/// `headroom` above the running `m`, `m` otherwise.
#[cube(harness)]
fn max_past_headroom<E: Float>(max: E, m: E, headroom: E, below: E) -> E {
    select(max - m > headroom, max - below, m)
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

    #[test]
    fn a_max_past_the_headroom_is_followed() {
        assert_eq!(
            max_past_headroom::harness::<TestRuntime, f32>(5.0, 1.0, 2.0, 0.0),
            5.0
        );
    }

    #[test]
    fn a_max_past_the_headroom_is_followed_to_below_it() {
        assert_eq!(
            max_past_headroom::harness::<TestRuntime, f32>(5.0, 1.0, 2.0, 1.5),
            3.5
        );
    }

    #[test]
    fn a_max_within_the_headroom_keeps_the_running_max() {
        assert_eq!(
            max_past_headroom::harness::<TestRuntime, f32>(3.0, 1.0, 2.0, 0.0),
            1.0
        );
    }
}
