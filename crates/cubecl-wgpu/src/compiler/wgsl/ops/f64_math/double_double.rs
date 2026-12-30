//! Double-double arithmetic, from SLEEF `dd.h` (the FMA variants).

use cubecl_core::{self as cubecl, prelude::*};

/// The unevaluated sum `hi + lo`, with `lo` below half an ulp of `hi`.
#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(super) struct Dd {
    pub hi: f64,
    pub lo: f64,
}

#[cube]
pub(super) fn dd(hi: f64, lo: f64) -> Dd {
    Dd { hi, lo }
}

/// IEEE-754 rounded `x + y` lowered via `fma` so drivers that contract or reassociate plain WGSL
/// `+`/`-` preserve every Knuth/Dekker error-free step.
#[cube]
pub(super) fn exact_add(x: f64, y: f64) -> f64 {
    fma(x, 1.0, y)
}

/// IEEE-754 rounded `x - y` lowered via `fma`.
#[cube]
pub(super) fn exact_sub(x: f64, y: f64) -> f64 {
    fma(x, 1.0, -y)
}

/// IEEE-754 rounded `x * y` lowered via `fma` so a subsequent `+`/`-` cannot contract it into an
/// unrounded multiply-add.
#[cube]
pub(super) fn exact_mul(x: f64, y: f64) -> f64 {
    fma(x, y, 0.0)
}

#[cube]
pub(super) fn normalize(t: Dd) -> Dd {
    let s = exact_add(t.hi, t.lo);
    dd(s, exact_add(exact_sub(t.hi, s), t.lo))
}

#[cube]
pub(super) fn scale(d: Dd, s: f64) -> Dd {
    dd(exact_mul(d.hi, s), exact_mul(d.lo, s))
}

/// `x + y` for any magnitudes.
#[cube]
pub(super) fn add2_ff(x: f64, y: f64) -> Dd {
    let sum = exact_add(x, y);
    let y_part = exact_sub(sum, x);
    let x_err = exact_sub(x, exact_sub(sum, y_part));
    let y_err = exact_sub(y, y_part);
    dd(sum, exact_add(x_err, y_err))
}

/// `x + y` for `|x.hi| >= |y|`.
#[cube]
pub(super) fn add_df(x: Dd, y: f64) -> Dd {
    let s = exact_add(x.hi, y);
    dd(s, exact_add(exact_add(exact_sub(x.hi, s), y), x.lo))
}

/// `x + y` for any magnitudes.
#[cube]
pub(super) fn add2_df(x: Dd, y: f64) -> Dd {
    let sum = exact_add(x.hi, y);
    let y_part = exact_sub(sum, x.hi);
    let error = exact_add(
        exact_sub(x.hi, exact_sub(sum, y_part)),
        exact_sub(y, y_part),
    );
    dd(sum, exact_add(error, x.lo))
}

/// `x + y` for `|x| >= |y.hi|`.
#[cube]
pub(super) fn add_fd(x: f64, y: Dd) -> Dd {
    let s = exact_add(x, y.hi);
    dd(s, exact_add(exact_add(exact_sub(x, s), y.hi), y.lo))
}

/// `x + y` for `|x.hi| >= |y.hi|`.
#[cube]
pub(super) fn add_dd(x: Dd, y: Dd) -> Dd {
    let s = exact_add(x.hi, y.hi);
    let e = exact_add(exact_sub(x.hi, s), y.hi);
    dd(s, exact_add(exact_add(e, x.lo), y.lo))
}

/// `x + y` for any magnitudes.
#[cube]
pub(super) fn add2_dd(x: Dd, y: Dd) -> Dd {
    let sum = exact_add(x.hi, y.hi);
    let y_part = exact_sub(sum, x.hi);
    let error = exact_add(
        exact_sub(x.hi, exact_sub(sum, y_part)),
        exact_sub(y.hi, y_part),
    );
    dd(sum, exact_add(error, exact_add(x.lo, y.lo)))
}

#[cube]
pub(super) fn mul_ff(x: f64, y: f64) -> Dd {
    let s = exact_mul(x, y);
    dd(s, fma(x, y, -s))
}

#[cube]
pub(super) fn mul_df(x: Dd, y: f64) -> Dd {
    let s = exact_mul(x.hi, y);
    dd(s, fma(x.lo, y, fma(x.hi, y, -s)))
}

#[cube]
pub(super) fn mul_dd(x: Dd, y: Dd) -> Dd {
    let s = exact_mul(x.hi, y.hi);
    dd(s, fma(x.hi, y.lo, fma(x.lo, y.hi, fma(x.hi, y.hi, -s))))
}

#[cube]
pub(super) fn square(x: Dd) -> Dd {
    let s = exact_mul(x.hi, x.hi);
    dd(s, fma(exact_add(x.hi, x.hi), x.lo, fma(x.hi, x.hi, -s)))
}

#[cube]
pub(super) fn div_dd(n: Dd, d: Dd) -> Dd {
    let recip = 1.0 / d.hi;
    let quotient = exact_mul(n.hi, recip);
    let quotient_error = fma(recip, n.hi, -quotient);
    let recip_error = fma(-d.lo, recip, fma(-d.hi, recip, 1.0));
    let lo = fma(quotient, recip_error, fma(n.lo, recip, quotient_error));
    dd(quotient, lo)
}

#[cube]
pub(super) fn recip_f(d: f64) -> Dd {
    let s = 1.0 / d;
    dd(s, exact_mul(s, fma(-d, s, 1.0)))
}

#[cube]
pub(super) fn sqrt_d(d: Dd) -> Dd {
    let t = exact_add(d.hi, d.lo).sqrt();
    scale(mul_dd(add2_dd(d, mul_ff(t, t)), recip_f(t)), 0.5)
}
