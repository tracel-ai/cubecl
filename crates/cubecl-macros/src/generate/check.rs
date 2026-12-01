//! A `check` function, and a `#[test]` calling it, for every `check(..)` of a
//! `#[cube]` function. The check loops over its comptime values, one table
//! launch for each combination, gathers the product of its runtime values that
//! `requires` keeps, runs them through the function's `table`, and holds each
//! row to its oracle or its property.
//!
//! A failure panics once every row is checked, with how many rows failed, the
//! first failing row's inputs, result and verdict, and a harness call that
//! reproduces it.

use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::Ident;

use super::harness::{HarnessPlan, HarnessValue};
use crate::{
    parse::{
        check::{Check, Domain, Verdict},
        harness::HarnessGate,
        kernel::Launch,
    },
    paths::{core_path, prelude_type},
};

/// Generates one check of a harnessed function, as a function generic over
/// its runtime and a test running it on the test runtime.
pub struct CheckGenerator<'a> {
    launch: &'a Launch,
    plan: &'a HarnessPlan,
    check: &'a Check,
    index: usize,
}

impl<'a> CheckGenerator<'a> {
    /// A generator for the check at `index` among `launch`'s checks.
    pub fn new(launch: &'a Launch, plan: &'a HarnessPlan, check: &'a Check, index: usize) -> Self {
        Self {
            launch,
            plan,
            check,
            index,
        }
    }

    /// The check function and its test, both behind `gate`, or the reason the
    /// function can't run the check.
    pub fn generate(&self, gate: &HarnessGate) -> syn::Result<TokenStream> {
        self.validate()?;
        let core = core_path();
        let name = self.launch.func.sig.name.to_string();
        let number = self.index + 1;
        // `check` for a function's first check, `check_2` for its second, and on.
        let check_fn = match self.index {
            0 => format_ident!("check"),
            _ => format_ident!("check_{number}"),
        };

        let is_comptime = |param: &Ident| {
            self.plan
                .params
                .iter()
                .any(|(name, value)| name == param && matches!(value, HarnessValue::Comptime(_)))
        };
        let params = self.plan.params.iter().map(|(param, _)| param);
        let (comptime, runtime): (Vec<_>, Vec<_>) =
            params.clone().partition(|&param| is_comptime(param));
        let params = params.collect::<Vec<_>>();
        let (comptime_domains, runtime_domains): (Vec<_>, Vec<_>) = self
            .check
            .domains
            .iter()
            .partition(|domain| is_comptime(&domain.param));
        // The table's input: one runtime parameter as it is, several as a tuple.
        let input = match &runtime[..] {
            [param] => quote![#param],
            params => quote![(#(#params,)*)],
        };
        let requires = self
            .check
            .requires
            .as_ref()
            .map_or_else(|| quote![true], ToTokens::to_token_stream);
        let gather = nest(
            &runtime_domains,
            quote![if #requires { __inputs.push(#input); }],
        );
        let (verdict, passes, why) = self.verdict();
        let failure = format!(
            "{} gave {{:?}}, {{}}. Reproduce with {name}::harness::<R>({})",
            described(&params),
            vec!["{:?}"; params.len()].join(", "),
        );
        let empty = match comptime.is_empty() {
            true => format!("check {number} of `{name}` keeps no input"),
            false => format!(
                "check {number} of `{name}` keeps no input for {}",
                described(&comptime)
            ),
        };
        let loops = nest(
            &comptime_domains,
            quote! {
                let mut __inputs = #core::__private::vec::Vec::new();
                #gather
                if __inputs.is_empty() {
                    panic!(#empty, #(#comptime),*);
                }
                __rows += __inputs.len();
                for (__input, __out) in table::<__R>(
                    #(::core::clone::Clone::clone(&#comptime),)*
                    &__inputs,
                ) {
                    let #input = __input;
                    #verdict
                    if !(#passes) {
                        __failed += 1;
                        if __first.is_none() {
                            __first = ::core::option::Option::Some(#core::__private::format!(
                                #failure,
                                #(#params,)*
                                __out,
                                #why,
                                #(#params,)*
                            ));
                        }
                    }
                }
            },
        );
        let doc = format!(
            "Run check {number} of [{name}()] on the given runtime.\n\n\
             # Panics\n\n\
             When a row fails it, or `requires` keeps no input."
        );
        let test = gate.test_attr().map(|test_attr| {
            let test_fn = format_ident!("{name}_{check_fn}");
            quote! {
                #test_attr
                #[test]
                fn #test_fn() {
                    extern crate cubecl as __cubecl_test;
                    #check_fn::<__cubecl_test::TestRuntime>();
                }
            }
        });
        let gate = gate.attr();

        Ok(quote! {
            #gate
            #[allow(unused_variables, unused_mut, clippy::all)]
            #[doc = #doc]
            pub fn #check_fn<__R: #core::__private::Runtime>() {
                let mut __rows = 0usize;
                let mut __failed = 0usize;
                let mut __first = ::core::option::Option::None;
                #loops
                if let ::core::option::Option::Some(__first) = __first {
                    panic!(
                        "check {} of `{}` failed on {} of {} rows. First: {}",
                        #number,
                        #name,
                        __failed,
                        __rows,
                        __first,
                    );
                }
            }

            #test
        })
    }
}

impl<'a> CheckGenerator<'a> {
    /// The statement computing what the verdict needs, the condition a passing
    /// row meets, and the reason a failing row gives.
    fn verdict(&self) -> (TokenStream, TokenStream, TokenStream) {
        let check_eq = prelude_type("CheckEq");
        let core = core_path();
        match &self.check.verdict {
            Verdict::Oracle(oracle) => (
                quote![let __expected = #oracle;],
                quote![#check_eq::check_eq(&__out, &__expected)],
                quote![#core::__private::format!("expected {:?}", __expected)],
            ),
            Verdict::Holds(property) => (
                // Through a bound, so the closure's argument takes the result's type.
                quote! {
                    fn __holds<__T>(out: __T, property: impl ::core::ops::FnOnce(__T) -> bool) -> bool {
                        property(out)
                    }
                },
                quote![__holds(::core::clone::Clone::clone(&__out), #property)],
                format!("`{}` does not hold", property.to_token_stream()).into_token_stream(),
            ),
        }
    }

    /// Refuses a check its function can't run: no table, generics, or domains
    /// that are not exactly its parameters.
    fn validate(&self) -> syn::Result<()> {
        let name = &self.launch.func.sig.name;
        let domains = &self.check.domains;
        let params = self.plan.params.iter().map(|(param, _)| param);
        let named = |param: &Ident| {
            domains
                .iter()
                .filter(|domain| domain.param == *param)
                .count()
        };
        if !self.plan.tabulates {
            return Err(syn::Error::new_spanned(
                name,
                "a check runs the function's table: its runtime parameters and its return must \
                 be scalars with a buffer of their own, generic scalars, or tuples of them",
            ));
        }
        if !self.plan.generics.is_empty() {
            return Err(syn::Error::new_spanned(
                name,
                "a check takes no generics: check a wrapper that names them",
            ));
        }
        if let Some(domain) = domains.iter().find(|domain| {
            named(&domain.param) > 1 || params.clone().all(|param| *param != domain.param)
        }) {
            return Err(syn::Error::new_spanned(
                &domain.param,
                "a check names each parameter of its function once",
            ));
        }
        match params.clone().find(|&param| named(param) == 0) {
            Some(param) => Err(syn::Error::new_spanned(
                param,
                format!(
                    "check {} of `{name}` gives `{param}` no values",
                    self.index + 1
                ),
            )),
            None => Ok(()),
        }
    }
}

/// `body` inside one `for` loop per domain, the first outermost.
fn nest(domains: &[&Domain], body: TokenStream) -> TokenStream {
    domains.iter().rev().fold(body, |body, domain| {
        let (param, values) = (&domain.param, &domain.values);
        quote![for #param in #values { #body }]
    })
}

/// `a = {:?}, b = {:?}` for the parameters `a` and `b`.
fn described(params: &[&Ident]) -> String {
    params
        .iter()
        .map(|param| format!("{param} = {{:?}}"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::kernel::{KernelArgs, from_tokens};
    use syn::{ItemFn, parse_quote};

    fn generate(args: TokenStream, item: ItemFn) -> syn::Result<String> {
        let args: KernelArgs = from_tokens(args)?;
        let launch = Launch::from_item_fn(item, args)?;
        let plan = launch
            .harness_plan()
            .expect("the function should be harnessable");
        let gate = launch
            .args
            .harness_gate()
            .expect("a check should imply a harness");
        let check = &launch.args.check[0];
        CheckGenerator::new(&launch, &plan, check, 0)
            .generate(&gate)
            .map(|tokens| tokens.to_string())
    }

    /// A check alone implies the default harness gate, and gets a test on the test runtime.
    #[test]
    fn a_check_implies_a_harness_and_a_test() {
        let check = generate(
            quote![check(n in -4..4, d in 1..3, oracle = n.div_euclid(d))],
            parse_quote! { fn floor_div(n: i32, d: i32) -> i32 { n / d } },
        )
        .unwrap();

        assert!(check.contains("pub fn check"), "{check}");
        assert!(check.contains("fn floor_div_check"), "{check}");
    }

    /// The failure names every parameter with its value and the harness call reproducing it.
    #[test]
    fn a_failure_reports_the_inputs_and_a_reproducer() {
        let check = generate(
            quote![check(by in [1u32, 2], x in 0..4u32, oracle = x)],
            parse_quote! { fn shift(x: u32, #[comptime] by: u32) -> u32 { x << by } },
        )
        .unwrap();

        let failure =
            "x = {:?}, by = {:?} gave {:?}, {}. Reproduce with shift::harness::<R>({:?}, {:?})";
        assert!(check.contains(&format!("{failure:?}")), "{check}");
    }

    #[test]
    fn a_parameter_without_values_is_refused() {
        let check = generate(
            quote![check(n in 0..4, oracle = n)],
            parse_quote! { fn f(n: i32, d: i32) -> i32 { n } },
        );
        assert!(check.is_err());
    }

    #[test]
    fn values_for_no_parameter_are_refused() {
        let check = generate(
            quote![check(n in 0..4, m in 0..4, oracle = n)],
            parse_quote! { fn f(n: i32) -> i32 { n } },
        );
        assert!(check.is_err());
    }

    #[test]
    fn a_function_without_a_table_is_refused() {
        let check = generate(
            quote![check(x in [true], oracle = 0)],
            parse_quote! { fn f(x: bool) -> u32 { 0 } },
        );
        assert!(check.is_err());
    }
}
