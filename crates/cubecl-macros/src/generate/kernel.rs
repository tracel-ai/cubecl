use std::collections::HashMap;

use darling::usage::{CollectLifetimes as _, CollectTypeParams as _, GenericsExt as _, Purpose};
use inflections::case::to_snake_case;
use proc_macro2::{Literal, TokenStream};
use quote::{ToTokens, format_ident, quote, quote_spanned};
use syn::{
    FnArg, Ident, Receiver, ReceiverKind, Token, TypeParamBound, parse_quote, spanned::Spanned,
};

use crate::{
    expression::Expression,
    generate::statement::name_debug_var,
    parse::{
        kernel::{
            DefinedGeneric, ExecutionMode, KernelBody, KernelFn, Launch, anon_lifetime_to_static,
            map_type_normalized, strip_ref, tuple_to_binding,
        },
        signature::KernelReturns,
    },
    paths::{core_type, frontend_type, prelude_type},
    statement::Statement,
};

impl ToTokens for ExecutionMode {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let ty = prelude_type("ExecutionMode");
        tokens.extend(match self {
            ExecutionMode::Checked => quote![#ty::Checked],
            ExecutionMode::Unchecked => quote![#ty::Unchecked],
        });
    }
}

impl KernelFn {
    /// The file name of the function's source, for `include_str!`.
    fn source_file(&self) -> Option<String> {
        let src_file = self.args.src_file.as_ref().map(syn::LitStr::value);
        src_file.or_else(|| {
            let span: proc_macro::Span = self.span.unwrap();
            let source_path = span.local_file();
            let source_file = source_path.as_ref().and_then(|path| path.file_name());
            source_file.map(|file| file.to_string_lossy().into())
        })
    }

    /// Owned `self` needs to be read from a place if the receiver is a place expression
    fn patch_self_place(&mut self) {
        if let Some(FnArg::Receiver(
            rec @ Receiver {
                kind: ReceiverKind::Value,
                ..
            },
        )) = &mut self.sig.receiver_arg
            && let KernelBody::Block(block) = &mut self.body
        {
            let read_receiver = prelude_type("__expand_read_receiver");
            rec.mutability = Some(Token![mut](rec.span()));
            let tokens = quote![self = #read_receiver(scope, self)];
            block.inner.insert(
                0,
                Statement::Expression {
                    expression: Box::new(Expression::VerbatimTerminated { tokens }),
                    terminated: true,
                    span: Some(rec.span()),
                },
            );
        }
    }

    pub fn to_tokens_mut(&mut self) -> TokenStream {
        self.patch_self_place();

        let attrs = &self.attrs;
        let vis = &self.vis;
        let sig = &self.sig;

        let mut body = match &self.body {
            KernelBody::Block(block) => match matches!(sig.returns, KernelReturns::ExpandType(_))
                && !self.context.is_intrinsic
            {
                true => block.to_tokens_runtime_return(&mut self.context),
                false => block.to_tokens(&mut self.context),
            },
            KernelBody::Verbatim(tokens) => tokens.clone(),
        };
        if self.context.has_early_return {
            let branch = frontend_type("branch");
            body = quote![#branch::setup_early_return(scope, |scope| #body)]
        }

        let name = &self.full_name;

        let (debug_source, debug_params) = if self.context.debug_capture.is_enabled() {
            let debug_source = frontend_type("debug_source_expand");
            // Only full debug data embeds the source, so other builds don't carry every file.
            let full = self.args.forces_full_debug_info();
            let source_text = if let Some(file) = full.then(|| self.source_file()).flatten() {
                quote![include_str!(#file)]
            } else {
                quote![""]
            };

            // The file, line and column of the span, as for the expressions in the body. In a
            // `macro_rules!` body, `file!()` and `line!()` give the invocation site instead.
            let position = if proc_macro::is_available() {
                let span = self.span.unwrap();
                let (file, line, column) = (span.file(), span.line(), span.column());
                let (line, column) = (
                    Literal::usize_unsuffixed(line),
                    Literal::usize_unsuffixed(column),
                );
                quote![#file, #source_text, #line, #column]
            } else {
                quote_spanned! {self.span=> file!(), #source_text, line!(), column!()}
            };
            let frame_stmt = quote_spanned! {self.span=>
                let __cube_frame = #debug_source(scope, #name, #position);
            };
            let capture = self.context.debug_capture;
            let debug_source = capture.gate_stmt(frame_stmt);
            let debug_params = sig
                .runtime_params()
                .map(|it| &it.name)
                .map(|name| capture.gate_stmt(name_debug_var(&name.to_string(), &quote![#name])))
                .collect();
            (debug_source, debug_params)
        } else {
            (TokenStream::new(), Vec::new())
        };
        let body = self
            .args
            .fast_math
            .as_ref()
            .map(|value| {
                let fast_math = frontend_type("fast_math_expand");
                quote![#fast_math(scope, #value, |scope| {#body})]
            })
            .unwrap_or_else(|| quote![#body]);
        let imports = trait_imports();
        let mappings = self.sig.define_mappings();
        let registers = self
            .analysis
            .register_types(mappings, quote![scope], false, false);

        let out = quote! {
            #[allow(unused_mut)]
            #(#attrs)*
            #vis #sig {
                #debug_source
                #(#debug_params)*
                #imports;
                #registers

                #body
            }
        };

        out
    }
}

fn trait_imports() -> TokenStream {
    let into_runtime = prelude_type("IntoRuntime");
    let assign = prelude_type("Assign");
    let place_access = prelude_type("PlainPlaceAccess");
    quote! {
        use #into_runtime as _;
        use #assign as _;
        use #place_access as _;
    }
}

impl Launch {
    fn kernel_phantom_data(&self) -> Option<TokenStream> {
        let generics = self.kernel_generics.clone();
        let declared_lifetimes = generics.declared_lifetimes();
        let declared_type_params = generics.declared_type_params();

        let used_lifetimes = self
            .comptime_params()
            .map(|param| &param.ty)
            .collect_lifetimes_cloned(&Purpose::Declare.into(), &declared_lifetimes);
        let used_type_params = self
            .comptime_params()
            .map(|param| &param.ty)
            .collect_type_params_cloned(&Purpose::Declare.into(), &declared_type_params);
        let lifetimes: Vec<_> = generics
            .lifetimes()
            .map(|param| &param.lifetime)
            .filter(|lifetime| !used_lifetimes.contains(*lifetime))
            .collect();
        let type_params: Vec<_> = generics
            .type_params()
            .map(|param| &param.ident)
            .filter(|ident| !used_type_params.contains(*ident))
            .collect();

        (!lifetimes.is_empty() || !type_params.is_empty()).then(
            || quote![__ty: ::core::marker::PhantomData<(#(&#lifetimes (),)* #(#type_params),*)>],
        )
    }

    pub fn compilation_args_def(&self) -> (Vec<TokenStream>, Vec<Ident>) {
        let launch_arg = prelude_type("LaunchArg");
        let mut tokens = Vec::new();
        let mut args = Vec::new();

        self.runtime_params().for_each(|input| {
            let ty = strip_ref(input.ty.clone());
            let ty = anon_lifetime_to_static(ty);
            let name = &input.name;

            tokens.push(quote! {
                #name: <#ty as #launch_arg>::CompilationArg
            });
            args.push(name.clone());
        });

        (tokens, args)
    }

    pub fn arg_registers(&self) -> (TokenStream, TokenStream) {
        let launch_arg = prelude_type("LaunchArg");
        let io_attr = prelude_type("BufferIOAttr");
        let mut defined = quote! {};
        let mut args = quote! {};

        self.runtime_params().enumerate().for_each(|(i, input)| {
            // What the signature proves about the argument's buffers: `&T`
            // cannot be written, so a launch that fails before running leaves
            // it alone; anything else may be, so it takes the failure. The
            // compiled kernel's visibility analysis overrides this once the
            // kernel compiles — this declaration is the answer that survives
            // compilation failing. What is written through `&` declares
            // itself written as it registers: an atomic buffer and a tensor
            // map (`KernelLauncher`). An argument type offering a write
            // through `&` would break this; cubecl-tile's `TileTensor` writes
            // only through `tile_mut(&mut self)` for that reason.
            let declared = match &input.ty {
                syn::Type::Reference(r) if r.mutability.is_none() => {
                    quote![#io_attr::ReadOnly]
                }
                _ => quote![#io_attr::ReadWrite],
            };
            let ty = strip_ref(input.ty.clone());
            let ty = anon_lifetime_to_static(ty);
            let ident = &input.name;
            let var = Ident::new(format!("comp_arg_{i}").as_str(), ident.span());

            let name = ident.to_string();

            args.extend(quote! {#var,});
            defined.extend(quote! {
                launcher.name_argument(#name);
                launcher.declare_io(#declared);
                let #var = <#ty as #launch_arg>::register(#ident, &mut launcher);
            });
        });

        (
            quote! {
                #defined
            },
            args,
        )
    }

    pub fn io_mappings(&self) -> TokenStream {
        let launch_arg = prelude_type("LaunchArg");
        let mut define = quote! {};

        let expand_fn = |ident, ty| {
            let ty = self.func.analysis.process_ty(&ty);
            let ty = strip_ref(ty);
            let ty = anon_lifetime_to_static(ty);

            quote! {
                let mut #ident = <#ty as #launch_arg>::expand(&self.#ident.dynamic_cast(), &mut builder);
            }
        };
        for param in self.runtime_params() {
            define.extend(expand_fn(&param.name, param.ty.clone()));
        }

        quote! {
            #define
        }
    }

    fn define_body(&self) -> TokenStream {
        let kernel_builder = prelude_type("KernelBuilder");
        let kernel_metadata = prelude_type("KernelMetadata");
        let io_map = self.io_mappings();
        let mut mapping = HashMap::new();
        for param in self.func.sig.parameters.iter() {
            for define in param.defines.iter() {
                match define {
                    DefinedGeneric::Single(ident) => {
                        mapping.insert(ident.clone(), (param.name.clone(), None));
                    }
                    DefinedGeneric::Multiple(ident, index) => {
                        mapping.insert(ident.clone(), (param.name.clone(), Some(*index)));
                    }
                }
            }
        }
        let mapping = self.func.sig.define_mappings();
        let register_type =
            self.func
                .analysis
                .register_types(mapping, quote![builder.scope], true, true);
        let args = self.func.sig.parameters.iter().map(|it| {
            let name = &it.name;
            match it.is_const {
                true => quote![self.#name.clone()],
                false => {
                    let mut mapped = it.ty.clone();
                    // A tuple is a single launch argument, expanded as a whole by
                    // `<(T0, ..) as LaunchArg>::expand`, so it must be passed as the
                    // binding itself rather than mapped element by element, which
                    // would turn `u: (F, F)` into `(u, u)`.
                    tuple_to_binding(&mut mapped, name);
                    match map_type_normalized(&mut mapped, &|_| parse_quote![#name]) {
                        Ok(()) => quote![#mapped],
                        Err(err) => err.into_compile_error(),
                    }
                }
            }
        });
        let generics = self
            .func
            .analysis
            .process_generic_names(&self.func.sig.generics);

        quote! {
            let __settings = <Self as #kernel_metadata>::id(self)
                .name_entry_point(self.settings.clone(), ::core::module_path!());
            let mut builder = #kernel_builder::new(__settings);
            builder.runtime_properties(self.target_properties.as_ref().clone());
            builder.device_properties(self.device_properties.clone());

            #register_type
            #io_map
            expand #generics(&mut builder.scope, #(#args,)*);
            builder.build()
        }
    }

    /// Returns the kernel entrypoint name.
    /// Appropriate for usage in source code such as naming the CUDA or WGSL
    /// entrypoint.
    ///
    /// For example a kernel:
    /// ```text
    /// #[cube(launch)]
    /// fn my_kernel(input: &[f32], output: &mut [f32]) {}
    /// ```
    /// would produce the name `my_kernel`.
    ///
    /// If a generic has the `Float` or `Numeric` bound the kernel also has a
    /// suffix with the name of that type in use:
    /// ```text
    /// fn my_kernel<F: Float>(input: &[F], output: &mut [F]) {}
    /// ```
    /// now produces the name `my_kernel_f16` or `my_kernel_f32` etc. depending
    /// on which variant of the kernel is launched by the user.
    ///
    /// If a kernel has several matching bounds they are appended as suffixes in
    /// order. `define` prefixes the module path, as `KernelId::name_entry_point` says.
    /// The kernel's settings: the `settings` the launch was given, with the kernel's name and
    /// what its attributes ask for.
    fn kernel_settings(&self) -> TokenStream {
        let kernel_source_name = self.kernel_entrypoint_name();
        let debug_symbols = self
            .args
            .forces_full_debug_info()
            .then(|| quote![.debug_symbols()]);
        let cluster_dim = self
            .args
            .cluster_dim
            .as_ref()
            .map(|cluster_dim| quote![.cluster_dim(#cluster_dim.into())]);
        let no_contraction = self
            .args
            .no_contraction
            .is_present()
            .then(|| quote![.no_contraction()]);
        quote![
            settings.kernel_name(#kernel_source_name) #debug_symbols #cluster_dim #no_contraction
        ]
    }

    fn kernel_entrypoint_name(&self) -> TokenStream {
        // This base name is always used; a suffix might be added
        // based on generics.
        let base_name = self.func.sig.name.to_string();
        let type_name = prelude_type("type_name_short_sanitized");

        let generics = &self.func.sig.generics;
        let suffix_producing_bounds = [
            format_ident!("Float"),
            format_ident!("Numeric"),
            format_ident!("Int"),
            format_ident!("Scalar"),
            format_ident!("Size"),
        ];

        let mut matching_generics = vec![];

        // Inspect all generics for the bounds of interest in order to
        // determine if a suffix should be added
        for ty in generics.type_params() {
            for bound in &ty.bounds {
                let TypeParamBound::Trait(t) = bound else {
                    continue;
                };

                // Using last should account for the bounds such as `Float` but also
                // `some::prefix::Float`
                let Some(generic_trailing) = t.path.segments.last() else {
                    continue;
                };

                // If we find some type parameter with `Float` as a bound,
                // add a suffix based on a shortened version of the
                // type name
                if suffix_producing_bounds.contains(&generic_trailing.ident) {
                    // E.g. the `F` in `F: Float` or `N` in `N: Numeric`
                    matching_generics.push(ty.ident.clone());
                    continue;
                }
            }
        }

        if matching_generics.is_empty() {
            quote! {
                #base_name
            }
        } else {
            let mut defines = self.func.sig.define_mappings();

            let generic_names = matching_generics.iter().map(|ident| {
                let name = match defines.remove(ident) {
                    Some((name, index)) => match index {
                        Some(index) => {
                            // The defined type should be an array or vector that support indexing.
                            quote![#name[#index]]
                        }
                        None => quote![#name],
                    },
                    None => quote![#type_name::<#ident>();],
                };
                let ident_snake = to_snake_case(&ident.to_string());
                quote! {{
                    let type_name = #name;
                    name.push_str(&cubecl::__private::format!("_{}_{type_name}", #ident_snake));
                }}
            });

            quote! (
                {
                    let mut name = cubecl::__private::format!("{}", #base_name);

                    #(#generic_names)*

                    name
                }
            )
        }
    }

    pub fn kernel_definition(&self) -> TokenStream {
        if self.args.is_launch() {
            let kernel_metadata = prelude_type("KernelMetadata");
            let cube_kernel = prelude_type("CubeKernel");
            let kernel_settings = prelude_type("KernelSettings");
            let device_properties = prelude_type("DeviceProperties");
            let target_properties = prelude_type("TargetProperties");
            let private = core_type("__private");
            let kernel_definition: syn::Path = prelude_type("KernelDefinition");
            let kernel_id = prelude_type("KernelId");
            let elem_ty = prelude_type("ElemType");

            let kernel_name = self.kernel_name();
            let define = self.define_body();
            let kernel_doc = format!("{} Kernel", self.func.sig.name);

            let (generics, generic_names, where_clause) = self.kernel_generics.split_for_impl();
            let const_params: Vec<_> = self.comptime_params().collect();
            let param_names = self
                .comptime_params()
                .map(|param| param.name.clone())
                .collect::<Vec<_>>();
            let phantom_data = self.kernel_phantom_data();
            let phantom_data_init = phantom_data
                .as_ref()
                .map(|_| quote![__ty: ::core::marker::PhantomData]);
            let (compilation_args, args) = self.compilation_args_def();
            let info_names = param_names.clone().into_iter().chain(args.clone());

            let info_ty_name = format_ident!("{kernel_name}Info");
            let info_ty = self.info_ty(&info_ty_name);
            let info_generics = generic_names.as_turbofish();

            let settings = self.kernel_settings();

            quote! {
                #[doc = #kernel_doc]
                pub struct #kernel_name #generics #where_clause {
                    settings: #kernel_settings,
                    device_properties: #private::Arc<#device_properties>,
                    target_properties: #private::Arc<#target_properties>,
                    #(#compilation_args,)*
                    #(#const_params,)*
                    #phantom_data
                }

                #info_ty

                #[allow(clippy::too_many_arguments)]
                impl #generics #kernel_name #generic_names #where_clause {
                    pub fn new(
                        settings: #kernel_settings,
                        device_properties: #private::Arc<#device_properties>,
                        target_properties: #private::Arc<#target_properties>,
                        #(#compilation_args,)*
                        #(#const_params),*) -> Self {
                        Self {
                            settings: #settings,
                            device_properties,
                            target_properties,
                            #(#args,)*
                            #(#param_names,)*
                            #phantom_data_init
                        }
                    }
                }

                impl #generics #kernel_metadata for #kernel_name #generic_names #where_clause {
                    fn id(&self) -> #kernel_id {
                        // We don't use any other kernel settings with the macro.
                        let cube_dim = self.settings.cube_dim.clone();
                        let address_type = self.settings.address_type;

                        #kernel_id::new::<Self>()
                            .with_address_type(address_type)
                            .with_cube_dim(self.settings.cube_dim.clone())
                            .with_mode(self.settings.execution_mode)
                            .with_debug_info(self.settings.debug_info)
                            .with_float_contraction(self.settings.float_contraction)
                            .with_narrow_bindings(self.settings.narrow_bindings)
                            .with_info(#info_ty_name #info_generics {
                                #(#info_names: self.#info_names.clone(),)*
                                #phantom_data_init
                            })
                    }

                    fn address_type(&self) -> #elem_ty {
                        self.settings.address_type.unsigned_type()
                    }
                }

                impl #generics #cube_kernel for #kernel_name #generic_names #where_clause {
                    fn define(&self) -> #kernel_definition {
                        #define
                    }
                }
            }
        } else {
            TokenStream::new()
        }
    }

    fn info_ty(&self, name: &Ident) -> proc_macro2::TokenStream {
        let const_params: Vec<_> = self.comptime_params().collect();
        let param_names = self
            .comptime_params()
            .map(|param| param.name.clone())
            .collect::<Vec<_>>();
        let phantom_data = self.kernel_phantom_data();
        let phantom_data_init = phantom_data
            .as_ref()
            .map(|_| quote![__ty: ::core::marker::PhantomData]);
        let (compilation_args, args) = self.compilation_args_def();
        let info_names = param_names
            .clone()
            .into_iter()
            .chain(args.clone())
            .collect::<Vec<_>>();

        let generics = &self.kernel_generics;
        let (type_generics_names, impl_generics, where_generics) =
            self.kernel_generics.split_for_impl();
        let vis = &self.vis;

        fn map_vec<'a, T: 'a, F: Fn(&T) -> TokenStream>(
            fields: impl Iterator<Item = &'a T>,
            func: F,
        ) -> Vec<TokenStream> {
            fields.map(func).collect::<Vec<_>>()
        }

        let clone = map_vec(info_names.iter(), |name| quote!(#name: self.#name.clone()));
        let hash = map_vec(info_names.iter(), |name| quote!(self.#name.hash(state)));
        let partial_eq = map_vec(
            info_names.iter(),
            |name| quote!(self.#name.eq(&other.#name)),
        );
        let debug = map_vec(info_names.iter(), |name| {
            // For info, we want ignored fields (i.e. dynamic types) unignored
            let name_str = name.to_string();
            let name_str = name_str.strip_prefix("_").unwrap_or(&name_str);
            quote!(.field(#name_str, &self.#name))
        });

        quote! {
            #vis struct #name #generics #where_generics {
                #(#compilation_args,)*
                #(#const_params,)*
                #phantom_data
            }

            impl #type_generics_names Clone for #name #impl_generics #where_generics {
                fn clone(&self) -> Self {
                    Self {
                        #(#clone,)*
                        #phantom_data_init
                    }
                }
            }

            impl #type_generics_names core::hash::Hash for #name #impl_generics #where_generics {
                fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
                    #(#hash;)*
                }
            }

            impl #type_generics_names core::cmp::PartialEq for #name #impl_generics #where_generics {
                fn eq(&self, other: &Self) -> bool {
                    #(#partial_eq &&)* true
                }
            }

            impl #type_generics_names core::fmt::Debug for #name #impl_generics #where_generics {
                fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                    f.debug_struct(stringify!(#name))
                    #(#debug)*
                    .finish()
                }
            }
            impl #type_generics_names core::cmp::Eq for #name #impl_generics #where_generics { }
        }
    }
}
