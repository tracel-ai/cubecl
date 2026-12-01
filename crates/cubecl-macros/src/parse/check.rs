//! The `check` argument of `#[cube]`: the values each parameter of a function
//! ranges over, the inputs kept, and what the function must return on them.

use darling::FromMeta;
use syn::{
    Expr, Ident, Meta, Token,
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
};

/// One check of a function over the product of its parameters' values.
#[derive(Clone)]
pub struct Check {
    /// The values of each parameter, in the order their loops nest.
    pub domains: Vec<Domain>,
    /// The inputs kept: those it holds for. `None` keeps every input.
    pub requires: Option<Expr>,
    pub verdict: Verdict,
}

/// The values one parameter ranges over: any host expression yielding them.
#[derive(Clone)]
pub struct Domain {
    pub param: Ident,
    pub values: Expr,
}

/// What a result must be to pass.
#[derive(Clone)]
pub enum Verdict {
    /// Equal in bits, every NaN alike, to this expression over the parameters.
    Oracle(Expr),
    /// Accepted by this closure, given the result, over the parameters.
    Holds(Expr),
}

/// One comma-separated item of a check.
enum CheckItem {
    Domain(Domain),
    Requires(Expr),
    Verdict(Verdict),
}

impl Parse for CheckItem {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let name: Ident = input.parse()?;
        if input.peek(Token![in]) {
            CheckItem::domain(name, input)
        } else {
            CheckItem::keyed(name, input)
        }
    }
}

impl CheckItem {
    fn domain(param: Ident, input: ParseStream) -> syn::Result<Self> {
        input.parse::<Token![in]>()?;
        let values = input.parse()?;
        Ok(CheckItem::Domain(Domain { param, values }))
    }

    fn keyed(name: Ident, input: ParseStream) -> syn::Result<Self> {
        input.parse::<Token![=]>()?;
        let value: Expr = input.parse()?;
        match name.to_string().as_str() {
            "requires" => Ok(CheckItem::Requires(value)),
            "oracle" => Ok(CheckItem::Verdict(Verdict::Oracle(value))),
            "holds" => Ok(CheckItem::Verdict(Verdict::Holds(value))),
            _ => Err(syn::Error::new_spanned(
                name,
                "expected `<param> in <values>`, `requires = ..`, `oracle = ..` or `holds = ..`",
            )),
        }
    }
}

impl Parse for Check {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let items = Punctuated::<CheckItem, Token![,]>::parse_terminated(input)?;
        let mut domains = Vec::new();
        let mut requires = Vec::new();
        let mut verdicts = Vec::new();
        for item in items {
            match item {
                CheckItem::Domain(domain) => domains.push(domain),
                CheckItem::Requires(value) => requires.push(value),
                CheckItem::Verdict(verdict) => verdicts.push(verdict),
            }
        }
        let requires = <[Expr; 1]>::try_from(requires)
            .map(|[value]| Some(value))
            .or_else(|rest| {
                rest.is_empty()
                    .then_some(None)
                    .ok_or_else(|| input.error("a check takes at most one `requires`"))
            })?;
        let [verdict] = <[Verdict; 1]>::try_from(verdicts).map_err(|_| {
            input.error("a check takes exactly one of `oracle = ..` or `holds = ..`")
        })?;
        Ok(Check {
            domains,
            requires,
            verdict,
        })
    }
}

impl FromMeta for Check {
    fn from_meta(item: &Meta) -> darling::Result<Self> {
        Ok(item.require_list()?.parse_args()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quote::quote;

    fn parse(tokens: proc_macro2::TokenStream) -> syn::Result<Check> {
        syn::parse2(tokens)
    }

    #[test]
    fn domains_requires_and_oracle_are_read() {
        let check =
            parse(quote![n in -64..64, d in [1, 2], requires = d != 0, oracle = n / d,]).unwrap();

        let params = check.domains.iter().map(|domain| domain.param.to_string());
        assert_eq!(params.collect::<Vec<_>>(), ["n", "d"]);
        let values = &check.domains[1].values;
        assert_eq!(quote![#values].to_string(), quote![[1, 2]].to_string());
        assert!(check.requires.is_some());
        assert!(matches!(check.verdict, Verdict::Oracle(_)));
    }

    #[test]
    fn a_property_is_a_verdict() {
        let check = parse(quote![x in 0..4, holds = |out| out > x]).unwrap();
        assert!(matches!(check.verdict, Verdict::Holds(_)));
    }

    #[test]
    fn a_check_takes_exactly_one_verdict() {
        assert!(parse(quote![x in 0..4]).is_err());
        assert!(parse(quote![x in 0..4, oracle = x, holds = |out| true]).is_err());
    }

    #[test]
    fn a_check_takes_at_most_one_requires() {
        assert!(parse(quote![x in 0..4, requires = x > 0, requires = x < 3, oracle = x]).is_err());
    }

    #[test]
    fn an_unknown_key_is_refused() {
        assert!(parse(quote![x in 0..4, expected = x]).is_err());
    }
}
