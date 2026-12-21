use ident_case::RenameRule;
use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::{GenericParam, Generics, Ident, parse_quote};

use crate::{
    parse::{
        kernel::{
            AddressType, ExecutionMode, GenericArg, Launch, anon_lifetime_to_static, strip_ref,
        },
        signature::KernelParam,
    },
    paths::{core_type, prelude_type},
};

impl ToTokens for Launch {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let vis = &self.vis;

        let name = &self.func.sig.name;
        let launch = self.launch();
        let launch_with_contract = ContractLaunch::new(self).to_function();
        let launch_unchecked = self.launch_unchecked();
        let aliases = self.create_type_alias();
        let dummy = self.create_dummy_kernel();
        let kernel = self.kernel_definition();
        let harness = self.harness();
        let mut func = self.func.clone();
        func.sig.name = format_ident!("expand");
        let func = func.to_tokens_mut();

        let out = quote! {
            #vis mod #name {
                use super::*;

                #aliases

                #[allow(unused, clippy::all)]
                #func

                #kernel
                #launch
                #launch_with_contract
                #launch_unchecked
                #dummy
                #harness
            }
        };

        if self.args.debug.is_present() {
            let file = syn::parse_file(&out.to_string()).unwrap();
            let tokens = prettyplease::unparse(&file);
            panic!("{tokens}");
        }
        tokens.extend(out);
    }
}

impl Launch {
    fn launch(&self) -> TokenStream {
        if self.args.launch.is_present() {
            let compute_client = prelude_type("Client");
            let cube_count = prelude_type("CubeCount");
            let cube_dim = prelude_type("CubeDim");
            let address_type = prelude_type("AddressType");

            let kernel_doc = format!(
                "Launch the kernel [{}()] on the given runtime",
                self.func.sig.name
            );
            let generics = &self.launch_generics;
            let where_clause = &generics.where_clause;
            let args = self.launch_args();
            let body = self.launch_body(ExecutionMode::Checked, quote![]);

            let address_type = match self.args.address_type {
                AddressType::Dynamic => quote![__address_type: #address_type,],
                _ => quote![],
            };

            quote! {
                #[allow(clippy::too_many_arguments)]
                #[doc = #kernel_doc]
                pub fn launch #generics(
                    __client: &#compute_client,
                    __cube_count: #cube_count,
                    __cube_dim: #cube_dim,
                    #address_type
                    #(#args),*
                ) #where_clause {
                    #body
                    launcher.launch(__cube_count, __kernel, __client)
                }
            }
        } else {
            TokenStream::new()
        }
    }

    fn launch_unchecked(&self) -> TokenStream {
        if self.args.launch_unchecked.is_present() {
            let compute_client = prelude_type("Client");
            let cube_count = prelude_type("CubeCount");
            let cube_dim = prelude_type("CubeDim");
            let address_type = prelude_type("AddressType");

            let kernel_doc = format!(
                "Launch the kernel [{}()] on the given runtime without bound checks.\n\n\
                 # Safety\n\n\
                 The kernel must not:\n\
                 - Contain any out of bounds reads or writes. Doing so is immediate UB.\n\
                 - Contain any loops that never terminate. These may be optimized away entirely or cause\n\
                   other unpredictable behaviour.",
                self.func.sig.name
            );
            let generics = &self.kernel_generics;
            let where_clause = &generics.where_clause;
            let args = self.launch_args();
            let body = self.launch_body(ExecutionMode::Unchecked, quote![]);

            let address_type = match self.args.address_type {
                AddressType::Dynamic => quote![__address_type: #address_type,],
                _ => quote![],
            };

            quote! {
                #[allow(clippy::too_many_arguments)]
                #[doc = #kernel_doc]
                pub unsafe fn launch_unchecked #generics(
                    __client: &#compute_client,
                    __cube_count: #cube_count,
                    __cube_dim: #cube_dim,
                    #address_type
                    #(#args),*
                ) #where_clause {
                    #body
                    launcher.launch(__cube_count, __kernel, __client)
                }
            }
        } else {
            TokenStream::new()
        }
    }

    fn launch_body(&self, execution_mode: ExecutionMode, contract: TokenStream) -> TokenStream {
        let kernel_name = self.kernel_name();
        let kernel_generics = self.kernel_call_generics();
        let kernel_generics = kernel_generics.split_for_impl();
        let kernel_generics = kernel_generics.1.as_turbofish();
        let comptime_args = self.comptime_params().map(|it| &it.name);
        let (setup, args) = self.launcher_setup(
            execution_mode,
            quote![__client.properties_shared()],
            contract,
        );

        quote! {
            #setup
            let __kernel = #kernel_name #kernel_generics::new(
                __settings,
                __client.properties_shared(),
                __client.target_properties_shared(),
                #args #(#comptime_args),*
            );
        }
    }

    /// The statements every launch-shaped function opens with: `__settings`,
    /// a `launcher` whose scope has the generic types registered, and one
    /// `comp_arg_*` local per runtime argument. `device_properties` is the
    /// `Arc<DeviceProperties>` expression the scope shares, since the real launch
    /// has a client and the dummy kernel has the properties in hand.
    ///
    /// Returned with the argument list the kernel's constructor takes, so the
    /// registration that produces a kernel's compilation arguments, and with
    /// them its `KernelId`, is written once.
    fn launcher_setup(
        &self,
        execution_mode: ExecutionMode,
        device_properties: TokenStream,
        contract: TokenStream,
    ) -> (TokenStream, TokenStream) {
        let kernel_launcher = prelude_type("KernelLauncher");

        let mappings = self.func.sig.define_mappings();
        let generic_registers =
            self.func
                .analysis
                .register_types(mappings, quote![scope], false, true);
        let settings = self.configure_settings(execution_mode);
        let (registers, args) = self.arg_registers();

        let setup = quote! {
            #settings

            let mut launcher = #kernel_launcher::new(__settings.clone());
            #contract
            launcher.with_scope(|scope| {
                scope.device_properties(#device_properties);
                #generic_registers
            });

            #registers
            // Registering the buffers marked the ones small enough for 32-bit byte offsets,
            // which the kernel compiles with and its id names.
            __settings.narrow_bindings = launcher.settings.narrow_bindings;
            __settings.contract = launcher.settings.contract.clone();
        };

        (setup, args)
    }

    fn configure_settings(&self, mode: ExecutionMode) -> TokenStream {
        let kernel_settings = prelude_type("KernelSettings");
        let addr_ty = prelude_type("AddressType");
        let address_type = match self.args.address_type {
            AddressType::U32 => quote![#addr_ty::U32],
            AddressType::U64 => quote![#addr_ty::U64],
            AddressType::Dynamic => quote![__address_type],
        };

        quote! {
            let mut __settings = #kernel_settings::new(__cube_dim.into(), #mode, #address_type);
        }
    }

    fn create_type_alias(&self) -> TokenStream {
        let mut aliases = quote! {};
        if !self.func.args.explicit_define.is_present() {
            for (name, GenericArg { expand_ty, .. }) in self.func.analysis.map.iter() {
                aliases.extend(quote! {
                    /// Type to be used as a generic for launch kernel argument.
                    pub type #name = #expand_ty;
                });
            }
        }

        aliases
    }
    fn create_dummy_kernel(&self) -> TokenStream {
        if self.args.create_dummy_kernel.is_present() {
            let cube_count = prelude_type("CubeCount");
            let cube_dim = prelude_type("CubeDim");
            let address_type = prelude_type("AddressType");

            let kernel_doc = format!(
                "Launch the kernel [{}()] on the given runtime",
                self.func.sig.name
            );
            let device_properties = prelude_type("DeviceProperties");
            let target_properties = prelude_type("TargetProperties");
            let private = core_type("__private");
            let generics = &self.kernel_generics;
            let (_, generic_names, where_clause) = self.kernel_generics.split_for_impl();

            let kernel_name = self.kernel_name();
            let comptime_args = self.launch_args();
            let comptime_names = self.comptime_params().map(|it| &it.name);
            let (setup, args) = self.launcher_setup(
                ExecutionMode::Checked,
                quote![__device_properties.clone()],
                quote![],
            );

            let address_type = match self.args.address_type {
                AddressType::Dynamic => quote![__address_type: #address_type,],
                _ => quote![],
            };

            quote! {
                #[allow(clippy::too_many_arguments)]
                #[doc = #kernel_doc]
                pub fn create_dummy_kernel #generics(
                    __device_properties: #private::Arc<#device_properties>,
                    __target_properties: #private::Arc<#target_properties>,
                    __cube_count: #cube_count,
                    __cube_dim: #cube_dim,
                    #address_type
                    #(#comptime_args),*
                ) -> #kernel_name #generic_names #where_clause {
                    // The same registration a launch does, so the kernel's
                    // compilation arguments, and with them its id, come out
                    // identical. The launcher has nothing to launch here, so
                    // it is discarded rather than dropped: see
                    // `KernelLauncher::discard`.
                    #setup
                    launcher.discard();

                    #kernel_name::new(__settings, __device_properties, __target_properties, #args #(#comptime_names),*)
                }
            }
        } else {
            TokenStream::new()
        }
    }

    pub fn runtime_params(&self) -> impl Iterator<Item = &KernelParam> {
        self.func.sig.runtime_params()
    }

    fn launch_args(&self) -> Vec<KernelParam> {
        let mut args = self.func.sig.parameters.clone();
        let runtime_arg = core_type("RuntimeArg");
        for arg in args.iter_mut().filter(|it| !it.is_const) {
            let ty = strip_ref(arg.ty.clone());
            let ty = anon_lifetime_to_static(ty);
            arg.normalized_ty = parse_quote![#runtime_arg<#ty>];
            arg.mutability = None;
        }
        args
    }

    pub fn kernel_name(&self) -> Ident {
        let kernel_name = RenameRule::PascalCase.apply_to_field(self.func.sig.name.to_string());
        format_ident!("{kernel_name}")
    }

    pub fn kernel_call_generics(&self) -> Generics {
        let mut generics = self.kernel_generics.clone();
        generics.params = generics
            .params
            .into_iter()
            .filter(|it| !matches!(it, GenericParam::Lifetime(..)))
            .collect();
        generics
    }

    pub fn comptime_params(&self) -> impl Iterator<Item = &KernelParam> {
        self.func
            .sig
            .parameters
            .iter()
            .filter(|param| param.is_const)
    }
}

/// The generated `launch_with_contract`, which takes the launch contract the kernel is compiled
/// under, next to the plain `launch`.
struct ContractLaunch<'a> {
    launch: &'a Launch,
}

impl<'a> ContractLaunch<'a> {
    fn new(launch: &'a Launch) -> Self {
        Self { launch }
    }

    fn to_function(&self) -> TokenStream {
        self.launch
            .args
            .launch
            .is_present()
            .then(|| self.definition())
            .unwrap_or_default()
    }

    fn definition(&self) -> TokenStream {
        let launch = self.launch;
        let compute_client = prelude_type("Client");
        let cube_count = prelude_type("CubeCount");
        let cube_dim = prelude_type("CubeDim");
        let address_type = prelude_type("AddressType");
        let launch_contract = prelude_type("LaunchContract");

        let kernel_doc = format!(
            "Launch the kernel [{}()] on the given runtime, refusing the launch when it \
             breaks a fact of the host-checked `__contract`, which the kernel is compiled \
             under so its bound checks may rely on it.",
            launch.func.sig.name
        );
        let generics = &launch.launch_generics;
        let where_clause = &generics.where_clause;
        let args = launch.launch_args();
        let body = launch.launch_body(
            ExecutionMode::Checked,
            quote![launcher.with_contract(__contract);],
        );

        let address_type = match launch.args.address_type {
            AddressType::Dynamic => quote![__address_type: #address_type,],
            _ => quote![],
        };

        quote! {
            #[allow(clippy::too_many_arguments)]
            #[doc = #kernel_doc]
            pub fn launch_with_contract #generics(
                __client: &#compute_client,
                __cube_count: #cube_count,
                __cube_dim: #cube_dim,
                __contract: #launch_contract,
                #address_type
                #(#args),*
            ) #where_clause {
                #body
                launcher.launch(__cube_count, __kernel, __client)
            }
        }
    }
}
