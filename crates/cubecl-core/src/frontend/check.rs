//! `check!`: a function's `table` run over the product of its parameters' domains and every row
//! compared on the host.

use alloc::{format, string::String, vec::Vec};
use core::fmt::Debug;

/// What a row's output must be to pass, as `check!` states it.
#[doc(hidden)]
pub enum Verdict<O> {
    /// Equal to this value in `Debug` text, which makes floats equal in bits with every NaN alike.
    Expected(O),
    /// Satisfying a property, which `property` states in source.
    Holds {
        passed: bool,
        property: &'static str,
    },
}

/// Compares the rows a table returns with a [`Verdict`] each and reports the first failing row
/// once every row is compared. Public only for `check!`.
///
/// # Assumptions
///
/// Every [`check`](Self::check) call is handed one output per input, in the same order.
///
/// # Guarantees
///
/// [`finish`](Self::finish) panics when no row was compared, or when one failed, naming the
/// failing count, the total, and the first failing input with its output and verdict.
#[doc(hidden)]
pub struct TableChecker {
    name: &'static str,
    params: &'static [&'static str],
    rows: usize,
    failed: usize,
    first: Option<String>,
}

impl TableChecker {
    /// A checker for function `name`, whose runtime parameters are `params`.
    pub fn new(name: &'static str, params: &'static [&'static str]) -> Self {
        Self {
            name,
            params,
            rows: 0,
            failed: 0,
            first: None,
        }
    }

    /// Judge each output by the verdict of its input, `comptime` holding the comptime values the
    /// table ran with.
    ///
    /// # Panics
    ///
    /// If `inputs` and `outputs` differ in length.
    pub fn check<I: Clone + Debug, O: Debug>(
        &mut self,
        comptime: &[(&str, String)],
        inputs: Vec<I>,
        outputs: Vec<O>,
        verdict: impl Fn(I, &O) -> Verdict<O>,
    ) {
        assert_eq!(
            inputs.len(),
            outputs.len(),
            "`{}` should return one row per input",
            self.name
        );
        self.rows += inputs.len();
        for (input, output) in inputs.into_iter().zip(outputs) {
            let why = match verdict(input.clone(), &output) {
                Verdict::Expected(expected) => (format!("{output:?}") != format!("{expected:?}"))
                    .then(|| format!("expected {expected:?}")),
                Verdict::Holds { passed, property } => {
                    (!passed).then(|| format!("`{property}` does not hold"))
                }
            };
            let Some(why) = why else { continue };
            self.failed += 1;
            let params = self.params;
            self.first
                .get_or_insert_with(|| describe(params, comptime, &input, &output, &why));
        }
    }

    /// Panic if no row was compared or one failed.
    pub fn finish(self) {
        assert!(self.rows > 0, "check `{}` kept no input", self.name);
        if let Some(first) = self.first {
            panic!(
                "check `{}` failed on {} of {} rows. First: {first}",
                self.name, self.failed, self.rows
            );
        }
    }
}

/// The first failing row: its inputs by parameter name, its output and the verdict.
fn describe(
    params: &[&str],
    comptime: &[(&str, String)],
    input: &impl Debug,
    output: &impl Debug,
    why: &str,
) -> String {
    let input = format!("{input:?}");
    let values = input
        .strip_prefix('(')
        .and_then(|rest| rest.strip_suffix(')'))
        .map_or(input.as_str(), |rest| rest.trim_end_matches(','));
    let comptime = comptime
        .iter()
        .map(|(name, value)| format!(" with {name} = {value}"))
        .collect::<String>();
    format!(
        "{} = {values}{comptime} gave {output:?}, {why}",
        params.join(", ")
    )
}

/// Run a function's `table` over the product of its parameters' domains on the test runtime and
/// compare every row, as a `#[test]` named `<function>_check`.
///
/// ```ignore
/// check!(floor_div,
///     n in (-64..64).chain([i32::MIN, i32::MAX]),
///     d in (1..16).chain([i32::MAX]),
///     oracle = n.div_euclid(d));
/// ```
///
/// The function carries `#[cube(harness)]`, or `#[cube(table)]` for a struct input, and has a
/// `table`. Each domain is a host expression yielding values for one parameter, bound by its
/// name:
///
/// - `types(f32, i32)` names the scalar generics of the function, in order.
/// - `comptime(a in .., b in ..)` groups the comptime parameters, in parameter order, each
///   reading the earlier ones. The table is launched once per combination.
/// - the runtime parameters follow, each reading every comptime one and the earlier domains,
///   which must be in parameter order unless `args(p, q, ..)` names the runtime parameters in
///   that order. A mismatch panics when the check runs.
/// - `requires = <bool>` keeps the inputs it holds for, on the host, before they are uploaded.
/// - exactly one of `oracle = <expected>`, equal in bits to the result with every NaN alike, or
///   `holds = |out| <bool>`, a property of the result over the parameters, `out` being any
///   closure parameter pattern.
///
/// `check!(name = my_test, f, ..)` names the test, for a function with several checks.
#[macro_export]
macro_rules! check {
    (name = $name:ident, $f:ident, $($rest:tt)*) => {
        #[test]
        fn $name() {
            extern crate cubecl as __cubecl_test;
            $crate::check_on!(__cubecl_test::TestRuntime, $f, $($rest)*);
        }
    };
    ($f:ident, $($rest:tt)*) => {
        $crate::__private::paste! {
            $crate::check!(name = [<$f _check>], $f, $($rest)*);
        }
    };
}

/// [`check!`] on the given runtime, as a statement instead of a test.
#[macro_export]
macro_rules! check_on {
    ($runtime:ty, $f:ident, $($rest:tt)*) => {
        $crate::__check_parse!([$runtime, $f] [] [] [] [] $($rest)* ,)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __check_parse {
    ([$($head:tt)*] [$($c:tt)*] [$($p:tt)*] [$($q:tt)*] [$($a:tt)*]
        comptime($($cp:ident in $cd:expr),* $(,)?), $($rest:tt)*) => {
        $crate::__check_parse!(
            [$($head)*] [$($c)* $(($cp, $cd))*] [$($p)*] [$($q)*] [$($a)*] $($rest)*
        )
    };
    ([$r:ty, $f:ident] [$($c:tt)*] [$($p:tt)*] [$($q:tt)*] [$($a:tt)*]
        types($($t:ty),* $(,)?), $($rest:tt)*) => {
        $crate::__check_parse!(
            [$r, $f $(, $t)*] [$($c)*] [$($p)*] [$($q)*] [$($a)*] $($rest)*
        )
    };
    ([$($head:tt)*] [$($c:tt)*] [$($p:tt)*] [$($q:tt)*] [$($a:tt)*]
        args($($ap:ident),* $(,)?), $($rest:tt)*) => {
        $crate::__check_parse!(
            [$($head)*] [$($c)*] [$($p)*] [$($q)*] [$($ap)*] $($rest)*
        )
    };
    ([$($head:tt)*] [$($c:tt)*] [$($p:tt)*] [$($q:tt)*] [$($a:tt)*]
        requires = $r:expr, $($rest:tt)*) => {
        $crate::__check_parse!(
            [$($head)*] [$($c)*] [$($p)*] [$($q)* ($r)] [$($a)*] $($rest)*
        )
    };
    ([$($head:tt)*] [$($c:tt)*] [$($p:tt)*] [$($q:tt)*] [$($a:tt)*]
        oracle = $o:expr, $(,)*) => {
        $crate::__check_order!(
            [$($a)*] [$($head)*] [$($c)*] [$($p)*] [$($q)*]
            [_| $crate::prelude::Verdict::Expected($o)]
        )
    };
    ([$($head:tt)*] [$($c:tt)*] [$($p:tt)*] [$($q:tt)*] [$($a:tt)*]
        holds = |$out:pat_param| $h:expr, $(,)*) => {
        $crate::__check_order!(
            [$($a)*] [$($head)*] [$($c)*] [$($p)*] [$($q)*]
            [__output| {
                let $out = ::core::clone::Clone::clone(__output);
                $crate::prelude::Verdict::Holds {
                    passed: $h,
                    property: ::core::stringify!($h),
                }
            }]
        )
    };
    ([$($head:tt)*] [$($c:tt)*] [$($p:tt)*] [$($q:tt)*] [$($a:tt)*]
        $param:ident in $d:expr, $($rest:tt)*) => {
        $crate::__check_parse!(
            [$($head)*] [$($c)*] [$($p)* ($param, $d)] [$($q)*] [$($a)*] $($rest)*
        )
    };
}

/// Runs the check with the runtime parameters crossing in the order `args(..)` names, else the
/// domains', and `$verdict` the tail of the closure judging a row.
#[doc(hidden)]
#[macro_export]
macro_rules! __check_order {
    ([$($ord:ident)+] $($rest:tt)*) => {
        $crate::__check_body!([$($ord)+] $($rest)*)
    };
    ([] [$($head:tt)*] [$($c:tt)*] [$(($p:ident, $pd:expr))*] $($rest:tt)*) => {
        $crate::__check_body!([$($p)*] [$($head)*] [$($c)*] [$(($p, $pd))*] $($rest)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __check_body {
    ([$($ord:ident)*] [$r:ty, $f:ident $(, $t:ty)*] [$(($c:ident, $cd:expr))*] [$(($p:ident, $pd:expr))*]
        [$(($q:expr))*] [$($verdict:tt)*]) => {
        #[allow(unused_variables, clippy::clone_on_copy)]
        let () = {
            let __comptime: &[&str] = &[$(::core::stringify!($c)),*];
            let __runtime: &[&str] = &[$(::core::stringify!($ord)),*];
            ::core::assert_eq!(
                $f::TABLE_COMPTIME,
                __comptime,
                "the comptime domains of `{}` should follow its parameter order",
                ::core::stringify!($f),
            );
            ::core::assert_eq!(
                $f::TABLE_PARAMS,
                __runtime,
                "the domains of `{}` should follow its parameter order, or `args(..)` should",
                ::core::stringify!($f),
            );
            let mut __check = $crate::prelude::TableChecker::new(
                ::core::stringify!($f),
                $f::TABLE_PARAMS,
            );
            $crate::__check_nest!([$(($c, $cd))*] {
                let mut __inputs = $crate::__private::vec::Vec::new();
                $crate::__check_nest!([$(($p, $pd))*] {
                    $(if !$q { continue; })*
                    __inputs.push(($(::core::clone::Clone::clone(&$ord),)*));
                });
                let __outputs = $f::table::<$r $(, $t)*>(
                    $(::core::clone::Clone::clone(&$c),)*
                    &__inputs,
                );
                __check.check(
                    &[$((
                        ::core::stringify!($c),
                        $crate::__private::format!("{:?}", $c),
                    )),*],
                    __inputs,
                    __outputs,
                    |($($ord,)*), $($verdict)*,
                );
            });
            __check.finish();
        };
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __check_nest {
    ([] $body:tt) => { $body };
    ([($p:ident, $d:expr) $($rest:tt)*] $body:tt) => {
        for $p in $d {
            $crate::__check_nest!([$($rest)*] $body)
        }
    };
}
