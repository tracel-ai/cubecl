//! A `table` function beside the harness of every function whose runtime
//! parameters and return are table rows, which `check!` runs. The runtime
//! parameters cross as one `TableInput`, always their tuple, and the return
//! comes back as a `HarnessOutput` of one row per input.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Ident, ItemFn, parse_quote};

use super::harness::HarnessPlan;
use crate::{
    parse::{harness::HarnessGate, kernel::Launch, signature::KernelParam},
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
        let table_input = prelude_type("TableInput");
        let harness_output = prelude_type("HarnessOutput");
        let cube_dim = prelude_type("CubeDim");
        let generics = self.generics();
        let turbofish = self.turbofish();
        let absolute_pos = prelude_type("ABSOLUTE_POS");
        let core = core_path();

        let name = self.launch.func.sig.name.to_string();
        let kernel_name = format_ident!("{name}_table");
        let ret = &self.plan.returns;
        let (comptime, _) = self.params();
        let input = self.input();
        let kernel = Launch::from_item_fn(
            self.kernel(&kernel_name),
            self.launch.args.generated_kernel(),
        )?;
        let (comptime_names, comptime_types): (Vec<_>, Vec<_>) = comptime
            .iter()
            .map(|param| (&param.name, &param.ty))
            .unzip();
        let doc = format!(
            "Run [{name}()] once per input, each on a unit of its own in one launch of the given \
             runtime, and return the results in the order of the inputs.\n\n\
             # Assumptions\n\n\
             The function reads no unit or cube position and calls no plane operation.\n\n\
             # Panics\n\n\
             If the kernel fails to compile or run."
        );
        let comptime_strs = comptime_names.iter().map(|name| name.to_string());
        let (_, runtime) = self.params();
        let runtime_strs = runtime.iter().map(|param| param.name.to_string());
        let gate = gate.attr();

        Ok(quote! {
            // The kernel reads its row from this builtin, which the cube
            // expansion resolves by name, whatever the function's module imports.
            #gate
            #[allow(unused_imports)]
            use #absolute_pos;

            #gate
            #kernel

            /// The comptime parameters of [`table`] in order.
            #gate
            pub const TABLE_COMPTIME: &[&str] = &[#(#comptime_strs),*];

            /// The runtime parameters of [`table`] in order, which `check!` matches its domains to.
            #gate
            pub const TABLE_PARAMS: &[&str] = &[#(#runtime_strs),*];

            #gate
            #[allow(dead_code, clippy::too_many_arguments)]
            #[doc = #doc]
            pub fn table<__R: #core::__private::Runtime, #(#generics),*>(
                #(#comptime_names: #comptime_types,)*
                __inputs: &[<#input as #table_input>::Host],
            ) -> #core::__private::vec::Vec<<#ret as #harness_output>::Host> {
                // A buffer can't be empty.
                if __inputs.is_empty() {
                    return #core::__private::vec::Vec::new();
                }
                let __client = <__R as #core::__private::Runtime>::client(
                    &::core::default::Default::default(),
                );
                let __rows = __inputs.len();
                let __in = <#input as #table_input>::upload(&__client, __inputs);
                let mut __handles = #core::__private::vec::Vec::new();
                let __out = <#ret as #harness_output>::alloc(
                    &__client,
                    __rows,
                    &mut ::core::iter::empty(),
                    &mut __handles,
                );
                let __cube_dim = #cube_dim::new(&__client, __rows);
                let __cube_count = #core::calculate_cube_count_elemwise(&__client, __rows, __cube_dim);
                #kernel_name::launch #turbofish(
                    &__client,
                    __cube_count,
                    __cube_dim,
                    __in,
                    __rows,
                    #(#comptime_names,)*
                    __out,
                );
                let mut __bytes = __client
                    .read(__handles)
                    .unwrap_or_else(|err| panic!("table for `{}` failed: {err}", #name))
                    .into_iter();
                <#ret as #harness_output>::read(&mut __bytes, __rows, &mut ::core::iter::empty())
            }
        })
    }
}

impl<'a> TableGenerator<'a> {
    /// The function's generics as the table and its kernel bound them: elements the host reads back.
    fn generics(&self) -> Vec<TokenStream> {
        let (cube_element, launch_arg) = (prelude_type("CubeElement"), prelude_type("LaunchArg"));
        let bounded =
            |(ident, bound): &(Ident, Ident)| quote![#ident: #bound + #cube_element + #launch_arg];
        self.plan.generics.iter().map(bounded).collect()
    }

    /// The function's generics as the arguments of a call.
    fn turbofish(&self) -> TokenStream {
        let idents = self.plan.generics.iter().map(|(ident, _)| ident);
        match self.plan.generics.is_empty() {
            true => quote![],
            false => quote![::<#(#idents),*>],
        }
    }

    /// The type the runtime parameters cross as.
    fn input(&self) -> TokenStream {
        let (_, runtime) = self.params();
        let types = runtime.iter().map(|param| &param.ty);
        quote![(#(#types,)*)]
    }

    /// The function's comptime parameters, then its runtime ones.
    fn params(&self) -> (Vec<&'a KernelParam>, Vec<&'a KernelParam>) {
        self.launch
            .func
            .sig
            .parameters
            .iter()
            .partition(|param| param.is_const)
    }

    /// The kernel: each unit whose position is an input's index loads that
    /// input's row, calls the function and stores its result in the same row.
    fn kernel(&self, kernel_name: &Ident) -> ItemFn {
        let table_input = prelude_type("TableInput");
        let harness_output = prelude_type("HarnessOutput");
        let ret = &self.plan.returns;
        let (comptime, runtime) = self.params();
        let input = self.input();
        let names = runtime.iter().map(|param| &param.name);
        let pattern = quote![(#(#names,)*)];
        let comptime_params = comptime.iter().map(|param| {
            let (name, ty) = (&param.name, &param.ty);
            quote![#[comptime] #name: #ty]
        });
        let generics = self.generics();
        let turbofish = self.turbofish();
        let call_args = self
            .launch
            .func
            .sig
            .parameters
            .iter()
            .map(|param| &param.name);

        parse_quote! {
            fn #kernel_name<#(#generics),*>(
                __table_in: <#input as #table_input>::Columns,
                __table_rows: usize,
                #(#comptime_params,)*
                mut __table_out: <#ret as #harness_output>::Out,
            ) {
                let __row = ABSOLUTE_POS;
                if __row < __table_rows {
                    intrinsic!(|scope| {
                        let #pattern = <#input as #table_input>::__expand_load_row(
                            scope,
                            &__table_in,
                            ::core::clone::Clone::clone(&__row),
                        );
                        let __table_ret = __harness_call::expand #turbofish(scope, #(#call_args),*);
                        <#ret as #harness_output>::__expand_store(
                            scope,
                            &mut __table_out,
                            __row,
                            __table_ret,
                        );
                    });
                }
            }
        }
    }
}
