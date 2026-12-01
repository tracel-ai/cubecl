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

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Ident, ItemFn, parse_quote};

use super::harness::{HarnessGenerics, HarnessPlan, HarnessValue, assembled, host_type, leaves};
use crate::{
    parse::{harness::HarnessGate, kernel::Launch},
    paths::{core_path, prelude_type},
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
    pub fn generate(&self, gate: &HarnessGate) -> syn::Result<TokenStream> {
        let buffer_arg = prelude_type("BufferArg");
        let cube_element = prelude_type("CubeElement");
        let table_output = prelude_type("TableOutput");
        let cube_dim = prelude_type("CubeDim");
        let absolute_pos = prelude_type("ABSOLUTE_POS");
        let core = core_path();

        let name = self.launch.func.sig.name.to_string();
        let kernel_name = format_ident!("{name}_table");
        let generics = HarnessGenerics::new(self.plan);
        let HarnessGenerics {
            declared,
            launch_turbofish,
            widths,
            ..
        } = &generics;
        let ret = &self.plan.returns;
        let kernel = Launch::from_item_fn(
            self.kernel(&kernel_name, &generics),
            self.launch.args.generated_kernel(),
        )?;

        let is_comptime = |value: &HarnessValue| matches!(value, HarnessValue::Comptime(_));
        let (comptime, runtime): (Vec<_>, Vec<_>) = self
            .plan
            .params
            .iter()
            .partition(|(_, value)| is_comptime(value));
        let comptime_params = comptime.iter().map(|(param, value)| {
            let ty = host_type(value);
            quote![#param: #ty]
        });
        // One runtime parameter is an input as it is, several are a tuple.
        let input = |parts: Vec<TokenStream>| match &parts[..] {
            [part] => part.clone(),
            parts => quote![(#(#parts,)*)],
        };
        let input_type = input(runtime.iter().map(|(_, value)| host_type(value)).collect());
        // The pattern takes every tuple apart into its leaves, which cross one by one.
        let input_pattern = input(
            runtime
                .iter()
                .map(|(param, value)| assembled(param, value, &|leaf| quote![#leaf]))
                .collect(),
        );
        let leaves = self.leaves();
        let (columns, elems): (Vec<_>, Vec<_>) = leaves
            .iter()
            .filter_map(|(param, value)| Some((column_ident(param), value.column_elem()?)))
            .unzip();
        let column_leaves = leaves
            .iter()
            .filter(|(_, value)| !is_comptime(value))
            .map(|(param, _)| param);
        let launch_args = leaves.iter().map(|(param, value)| {
            let column = column_ident(param);
            match is_comptime(value) {
                true => quote![#param],
                // SAFETY: the buffer was created from a column of `__rows` values.
                false => quote![unsafe { #buffer_arg::from_raw_parts(#column, __rows) }],
            }
        });
        let doc = format!(
            "Run [{name}()] once per input, each on a unit of its own in one launch of the given \
             runtime, and return each input beside its result.\n\n\
             # Panics\n\n\
             If the kernel fails to compile or run."
        );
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
            pub fn table<__R: #core::__private::Runtime, #(#declared),*>(
                #(#comptime_params,)*
                __inputs: &[#input_type],
            ) -> #core::__private::vec::Vec<(#input_type, <#ret as #table_output>::Host)> {
                // A buffer can't be empty.
                if __inputs.is_empty() {
                    return #core::__private::vec::Vec::new();
                }
                let __client = <__R as #core::__private::Runtime>::client(
                    &::core::default::Default::default(),
                );
                let __rows = __inputs.len();
                #(let mut #columns = #core::__private::vec::Vec::with_capacity(__rows);)*
                for __input in __inputs {
                    let #input_pattern = ::core::clone::Clone::clone(__input);
                    #(#columns.push(#column_leaves);)*
                }
                #(
                    let #columns =
                        __client.create_from_slice(<#elems as #cube_element>::as_bytes(&#columns));
                )*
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
                    .unwrap_or_else(|err| panic!("table for `{}` failed: {err}", #name))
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
    fn kernel(&self, kernel_name: &Ident, generics: &HarnessGenerics) -> ItemFn {
        let table_output = prelude_type("TableOutput");
        let HarnessGenerics {
            declared,
            call_turbofish,
            ..
        } = generics;
        let ret = &self.plan.returns;
        let leaves = self.leaves();
        let kernel_params = leaves.iter().map(|(param, value)| {
            let column = column_ident(param);
            match (value, value.column_elem()) {
                (HarnessValue::Comptime(ty), _) => quote![#[comptime] #param: #ty],
                (_, elem) => quote![#column: &[#elem]],
            }
        });
        let (values, columns): (Vec<_>, Vec<_>) = leaves
            .iter()
            .filter(|(_, value)| value.column_elem().is_some())
            .map(|(param, _)| (param, column_ident(param)))
            .unzip();
        let first = columns
            .first()
            .expect("a tabulating plan should have a runtime column");
        // A tuple is put back together from its leaves' values, under its own name.
        let assemblies = self
            .plan
            .params
            .iter()
            .filter(|(_, value)| matches!(value, HarnessValue::Tuple(_)))
            .map(|(param, value)| {
                let assembled = assembled(param, value, &|leaf| quote![#leaf]);
                quote![let #param = intrinsic!(|_| #assembled);]
            });
        let call_args = self.plan.params.iter().map(|(param, _)| param);

        parse_quote! {
            fn #kernel_name<#(#declared),*>(
                #(#kernel_params,)*
                mut __table_out: <#ret as #table_output>::Out,
            ) {
                let __row = ABSOLUTE_POS;
                if __row < #first.len() {
                    #(let #values = #columns[__row];)*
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
}

/// The column holding a leaf for every input: a host `Vec`, then the buffer it
/// is uploaded to, and the slice the kernel reads it as.
fn column_ident(param: &Ident) -> Ident {
    format_ident!("__table_{param}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::kernel::KernelArgs;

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
}
