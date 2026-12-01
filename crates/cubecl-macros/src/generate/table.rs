//! A `table` function beside the harness of every `#[cube(harness)]` function
//! whose runtime parameters and return are scalars with a buffer of their own,
//! generic scalars, or tuples of them. The table runs the function once per
//! input in one launch, a unit per input, and hands every input back beside its
//! result, so a test can check a whole domain against a host oracle in one
//! call: `f::table::<R>(&inputs)`.
//!
//! Each runtime scalar crosses as a column, one buffer holding it for every
//! input, and each returned scalar comes back the same way. Comptime arguments
//! are compiled into the kernel, so they are the same for every input and come
//! first, before the inputs.

use darling::util::Flag;
use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::{Ident, ItemFn, parse_quote};

use super::harness::{
    HarnessGenerics, HarnessPlan, HarnessValue, assembled, host_type, leaves, take_apart,
};
use crate::{
    parse::{
        harness::HarnessGate,
        kernel::{KernelArgs, Launch},
    },
    paths::{core_path, core_type, prelude_type},
};

/// Generates the table kernel of a harnessed function and the host function
/// that launches it.
pub struct TableGenerator<'a> {
    launch: &'a Launch,
    plan: &'a HarnessPlan,
}

impl<'a> TableGenerator<'a> {
    /// A generator for `launch`'s function, whose `plan` must tabulate.
    pub fn new(launch: &'a Launch, plan: &'a HarnessPlan) -> Self {
        Self { launch, plan }
    }

    /// The table kernel and the `table` function, both behind `gate`.
    ///
    /// # Errors
    ///
    /// When the table kernel can't be parsed.
    pub fn generate(&self, gate: &HarnessGate) -> syn::Result<TokenStream> {
        let buffer_arg = prelude_type("BufferArg");
        let cube_element = prelude_type("CubeElement");
        let table_output = prelude_type("TableOutput");
        let cube_dim = prelude_type("CubeDim");
        let runtime = core_type("__private");
        let runtime = quote![#runtime::Runtime];
        let core = core_path();

        let name = &self.launch.func.sig.name;
        let kernel_name = self.kernel_name();
        let HarnessGenerics {
            declared: generics,
            launch_turbofish,
            widths,
            ..
        } = HarnessGenerics::new(self.plan);
        let ret = &self.plan.returns;

        let leaves = self.leaves();
        let columns = leaves
            .iter()
            .filter_map(|(param, value)| value.column_elem().map(|elem| (param, elem)))
            .collect::<Vec<_>>();
        let kernel = Launch::from_item_fn(self.kernel(&leaves), self.kernel_args())?;

        let comptime_params = self
            .plan
            .params
            .iter()
            .filter_map(|(param, value)| match value {
                HarnessValue::Comptime(ty) => Some(quote![#param: #ty]),
                _ => None,
            });
        let inputs = self
            .plan
            .params
            .iter()
            .filter(|(_, value)| !matches!(value, HarnessValue::Comptime(_)))
            .map(|(param, value)| (param, host_type(value)))
            .collect::<Vec<_>>();
        // One runtime parameter is an input as it is, several are a tuple.
        let (input_type, input_pattern) = match &inputs[..] {
            [(param, ty)] => (ty.clone(), param.to_token_stream()),
            inputs => tuple_input(inputs),
        };
        let take_apart = self
            .plan
            .params
            .iter()
            .filter_map(|(param, value)| match value {
                HarnessValue::Tuple(_) => Some(take_apart(param, value)),
                _ => None,
            });
        let column_decls = columns.iter().map(|(param, _)| {
            let column = column_ident(param);
            quote![let mut #column = #core::__private::vec::Vec::with_capacity(__rows);]
        });
        let pushes = columns.iter().map(|(param, _)| {
            let column = column_ident(param);
            quote![#column.push(#param);]
        });
        let uploads = columns.iter().map(|(param, elem)| {
            let (column, handle) = (column_ident(param), handle_ident(param));
            quote! {
                let #handle = __client.create_from_slice(<#elem as #cube_element>::as_bytes(&#column));
            }
        });
        let launch_args = leaves.iter().map(|(param, value)| match value {
            HarnessValue::Comptime(_) => param.to_token_stream(),
            _ => column_arg(&buffer_arg, param),
        });
        let name_str = name.to_string();
        let doc = format!(
            "Run [{name_str}()] once per input, on a unit of its own in one launch of the given \
             runtime, and return each input beside its result. The comptime arguments are the \
             same for every input.\n\n\
             # Panics\n\n\
             If the kernel fails to compile or run."
        );
        let absolute_pos = prelude_type("ABSOLUTE_POS");
        let gate = gate.attr();

        Ok(quote! {
            // The kernel reads its row from this builtin, which the cube
            // expansion resolves by name, whatever the function's module imports.
            #gate
            #[allow(unused_imports)]
            use #absolute_pos;

            #gate
            #kernel

            #gate
            #[allow(dead_code, clippy::too_many_arguments)]
            #[doc = #doc]
            pub fn table<__R: #runtime, #(#generics),*>(
                #(#comptime_params,)*
                __inputs: &[#input_type],
            ) -> #core::__private::vec::Vec<(#input_type, <#ret as #table_output>::Host)> {
                // A buffer can't be empty.
                if __inputs.is_empty() {
                    return #core::__private::vec::Vec::new();
                }
                let __client = <__R as #runtime>::client(&::core::default::Default::default());
                let __rows = __inputs.len();
                #(#column_decls)*
                for __input in __inputs {
                    let #input_pattern = ::core::clone::Clone::clone(__input);
                    #(#take_apart)*
                    #(#pushes)*
                }
                #(#uploads)*
                let mut __handles = #core::__private::vec::Vec::new();
                let __out = <#ret as #table_output>::alloc(&__client, __rows, &mut __handles);
                let __cube_dim = #cube_dim::new(&__client, __rows);
                let __cube_count = #core::calculate_cube_count_elemwise(&__client, __rows, __cube_dim);
                #kernel_name::launch #launch_turbofish(
                    &__client,
                    __cube_count,
                    __cube_dim,
                    #(#widths,)*
                    #(#launch_args,)*
                    __out,
                );
                let mut __bytes = __client
                    .read(__handles)
                    .unwrap_or_else(|err| panic!("table for `{}` failed: {err}", #name_str))
                    .into_iter();
                let __outputs = <#ret as #table_output>::read(&mut __bytes, __rows);
                __inputs.iter().cloned().zip(__outputs).collect()
            }
        })
    }
}

impl<'a> TableGenerator<'a> {
    /// Every value that crosses on its own: each runtime scalar, tuples taken
    /// apart, and each comptime argument.
    fn leaves(&self) -> Vec<(Ident, HarnessValue)> {
        self.plan
            .params
            .iter()
            .flat_map(|(param, value)| leaves(param, value))
            .collect()
    }

    /// The kernel: each unit whose position is an input's index reads that
    /// input's row of every column, calls the function and stores its result
    /// in the same row.
    fn kernel(&self, leaves: &[(Ident, HarnessValue)]) -> ItemFn {
        let table_output = prelude_type("TableOutput");
        let kernel_name = self.kernel_name();
        let HarnessGenerics {
            declared: generics,
            call_turbofish,
            ..
        } = HarnessGenerics::new(self.plan);
        let ret = &self.plan.returns;
        let columns = leaves
            .iter()
            .filter(|(_, value)| value.column_elem().is_some())
            .map(|(param, _)| param)
            .collect::<Vec<_>>();
        let first = columns
            .first()
            .expect("a tabulating plan should have a runtime column");

        let kernel_params =
            leaves
                .iter()
                .map(|(param, value)| match (value, value.column_elem()) {
                    (HarnessValue::Comptime(ty), _) => quote![#[comptime] #param: #ty],
                    (_, elem) => quote![#param: &[#elem]],
                });
        let row_reads = columns.iter().map(|param| {
            let value = value_ident(param);
            quote![let #value = #param[__row];]
        });
        let leaf_arg = |param: &Ident| match columns.contains(&param) {
            true => value_ident(param).into_token_stream(),
            false => param.to_token_stream(),
        };
        let assemblies = self
            .plan
            .params
            .iter()
            .filter_map(|(param, value)| match value {
                HarnessValue::Tuple(_) => Some(assembly(param, value, &leaf_arg)),
                _ => None,
            });
        let call_args = self.plan.params.iter().map(|(param, value)| match value {
            HarnessValue::Tuple(_) => value_ident(param).into_token_stream(),
            _ => leaf_arg(param),
        });

        parse_quote! {
            fn #kernel_name<#(#generics),*>(
                #(#kernel_params,)*
                mut __table_out: <#ret as #table_output>::Out,
            ) {
                let __row = ABSOLUTE_POS;
                if __row < #first.len() {
                    #(#row_reads)*
                    #(#assemblies)*
                    let __table_ret = __harness_call #call_turbofish(#(#call_args),*);
                    intrinsic!(|scope| <#ret as #table_output>::__expand_store_row(
                        scope,
                        &mut __table_out,
                        __row.clone(),
                        __table_ret,
                    ));
                }
            }
        }
    }

    /// The module of the table kernel.
    fn kernel_name(&self) -> Ident {
        format_ident!("{}_table", self.launch.func.sig.name)
    }

    /// The arguments the table kernel is expanded with: the function's own
    /// debug settings, launchable.
    fn kernel_args(&self) -> KernelArgs {
        let args = &self.launch.args;
        KernelArgs {
            launch: Flag::present(),
            debug_symbols: args.debug_symbols,
            no_debug_symbols: args.no_debug_symbols,
            src_file: args.src_file.clone(),
            ..Default::default()
        }
    }
}

/// The input type and pattern of several runtime parameters, as a tuple.
fn tuple_input(inputs: &[(&Ident, TokenStream)]) -> (TokenStream, TokenStream) {
    let (params, types): (Vec<_>, Vec<_>) = inputs.iter().cloned().unzip();
    (quote![(#(#types,)*)], quote![(#(#params,)*)])
}

/// The statement putting a tuple parameter back together in the kernel from
/// its leaves' values.
fn assembly(
    param: &Ident,
    value: &HarnessValue,
    leaf_arg: &dyn Fn(&Ident) -> TokenStream,
) -> TokenStream {
    let tuple = value_ident(param);
    let assembled = assembled(param, value, leaf_arg);
    quote![let #tuple = intrinsic!(|_| #assembled);]
}

/// The launch argument of a column, from the buffer uploaded for it.
fn column_arg(buffer_arg: &syn::Path, param: &Ident) -> TokenStream {
    let handle = handle_ident(param);
    // SAFETY: the buffer was created from a column of `__rows` values.
    quote![unsafe { #buffer_arg::from_raw_parts(#handle, __rows) }]
}

/// The kernel's value of a parameter or a leaf for the current row.
fn value_ident(param: &Ident) -> Ident {
    format_ident!("__table_{param}_value")
}

/// The host column holding a leaf for every input.
fn column_ident(param: &Ident) -> Ident {
    format_ident!("__table_{param}")
}

/// The handle of the buffer a column is uploaded to.
fn handle_ident(param: &Ident) -> Ident {
    format_ident!("__table_{param}_handle")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate(item: ItemFn) -> String {
        let launch = Launch::from_item_fn(item, KernelArgs::default()).unwrap();
        let plan = launch.harness_plan().unwrap();
        TableGenerator::new(&launch, &plan)
            .generate(&HarnessGate::Always)
            .unwrap()
            .to_string()
    }

    /// Scalars, generic scalars, nested tuples and comptime arguments each reach
    /// a kernel that parses, and a `table` beside it.
    #[test]
    fn every_kind_of_column_generates_a_table() {
        let tables = [
            generate(parse_quote! { fn f(n: i32, d: i32) -> i32 { n } }),
            generate(parse_quote! {
                fn f<F: Float, N: Size>(t: (u32, (F, i64)), #[comptime] c: u32) -> (F, u32) { t }
            }),
        ];
        for table in tables {
            assert!(table.contains("pub fn table"), "{table}");
        }
    }

    // The table kernel goes through the same expansion as the function, so it
    // must be as deterministic.
    #[test]
    fn table_expansion_is_deterministic() {
        let item: ItemFn = parse_quote! {
            fn f<F: Float>(x: (F, u32), #[comptime] c: u32) -> (F, u32) { x }
        };
        let first = generate(item.clone());
        for _ in 0..16 {
            assert_eq!(generate(item.clone()), first);
        }
    }
}
