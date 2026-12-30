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

const VELTKAMP_SPLIT: f64 = 134_217_729.0; // 2^27 + 1
const SPLIT_SCALE_DOWN: f64 = 5.551_115_123_125_783e-17; // 2^-54
const SPLIT_SCALE_UP: f64 = 1.801_439_850_948_198_4e16; // 2^54
const SPLIT_SAFE_MAX: f64 = 1.0e290;

#[cube]
fn split_26(a: f64) -> (f64, f64) {
    let c = exact_mul(a, VELTKAMP_SPLIT);
    let hi = exact_sub(c, exact_sub(c, a));
    let lo = exact_sub(a, hi);
    (hi, lo)
}

/// Error-free product `x * y = hi + lo` via Veltkamp-Dekker 27-bit splitting so `lo` remains
/// exact even on Vulkan/DX12 drivers (such as Intel Gen9 Mesa ANV) whose 64-bit `fma` lowers to
/// unfused `a * b + c`.
#[cube]
pub(super) fn mul_ff(x: f64, y: f64) -> Dd {
    let scale_x = x.abs() > SPLIT_SAFE_MAX;
    let scale_y = y.abs() > SPLIT_SAFE_MAX;
    let sx = select(scale_x, x * SPLIT_SCALE_DOWN, x);
    let sy = select(scale_y, y * SPLIT_SCALE_DOWN, y);

    let p = exact_mul(sx, sy);
    let (xh, xl) = split_26(sx);
    let (yh, yl) = split_26(sy);
    let e1 = exact_sub(exact_mul(xh, yh), p);
    let e2 = exact_add(e1, exact_mul(xh, yl));
    let e3 = exact_add(e2, exact_mul(xl, yh));
    let err = exact_add(e3, exact_mul(xl, yl));

    let factor = select(scale_x, SPLIT_SCALE_UP, 1.0) * select(scale_y, SPLIT_SCALE_UP, 1.0);
    dd(exact_mul(p, factor), exact_mul(err, factor))
}

#[cube]
pub(super) fn mul_df(x: Dd, y: f64) -> Dd {
    let p = mul_ff(x.hi, y);
    dd(p.hi, exact_add(p.lo, exact_mul(x.lo, y)))
}

#[cube]
pub(super) fn mul_dd(x: Dd, y: Dd) -> Dd {
    let p = mul_ff(x.hi, y.hi);
    let cross = exact_add(exact_mul(x.hi, y.lo), exact_mul(x.lo, y.hi));
    dd(p.hi, exact_add(p.lo, cross))
}

#[cube]
pub(super) fn square(x: Dd) -> Dd {
    let p = mul_ff(x.hi, x.hi);
    dd(
        p.hi,
        exact_add(p.lo, exact_mul(exact_add(x.hi, x.hi), x.lo)),
    )
}

#[cube]
pub(super) fn div_dd(n: Dd, d: Dd) -> Dd {
    let recip = 1.0 / d.hi;
    let quotient = exact_mul(n.hi, recip);
    let p = mul_ff(quotient, d.hi);
    let rem = exact_add(
        exact_sub(exact_sub(n.hi, p.hi), p.lo),
        exact_sub(n.lo, exact_mul(quotient, d.lo)),
    );
    normalize(dd(quotient, exact_mul(rem, recip)))
}

#[cube]
pub(super) fn recip_f(d: f64) -> Dd {
    let s = 1.0 / d;
    let p = mul_ff(d, s);
    let err = exact_sub(exact_sub(1.0, p.hi), p.lo);
    dd(s, exact_mul(s, err))
}

#[cube]
pub(super) fn sqrt_d(d: Dd) -> Dd {
    let t = exact_add(d.hi, d.lo).sqrt();
    scale(mul_dd(add2_dd(d, mul_ff(t, t)), recip_f(t)), 0.5)
}
