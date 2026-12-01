use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Generics, Ident, Type, Visibility, WhereClause, parse_quote};

use crate::{
    generate::{bounded_where_clause, fields_where_clause},
    parse::cube_type::{CubeTypeStruct, TypeField},
    paths::{core_path, prelude_type},
};

impl CubeTypeStruct {
    pub fn generate(&self, with_launch: bool) -> TokenStream {
        if with_launch {
            let launch_ty = self.launch_ty();
            let launch_new = self.launch_new();
            let launch_arg_impl = self.launch_arg_impl();

            quote! {
                #launch_ty
                #launch_new
                #launch_arg_impl
            }
        } else {
            let expand_ty = self.expand_ty();
            let clone_impl = self.clone_expand();
            let deref_impl = self.deref_expand();
            let cube_type_impl = self.cube_type_impl();
            let expand_type_impl = self.expand_type_impl();
            let struct_impl = self.repr_c.then(|| self.runtime_struct_impl());

            quote! {
                #expand_ty
                #clone_impl
                #deref_impl
                #cube_type_impl
                #expand_type_impl
                #struct_impl
            }
        }
    }

    /// For a `#[repr(C)]` struct: a buffer struct. Generates a getter for the runtime struct type,
    /// and a method to initialize the destructured field places.
    fn runtime_struct_impl(&self) -> TokenStream {
        let shareable = prelude_type("HostShareable");
        let const_typed = prelude_type("ConstantTyped");
        let slice_element = prelude_type("SliceElement");
        let value = prelude_type("ExpandValue");
        let scope = prelude_type("Scope");
        let type_handle = prelude_type("TypeHandle");
        let field_ptr = prelude_type("__field_ptr");
        let struct_ty = prelude_type("__struct_ty");

        let name = &self.ident;
        let name_expand = &self.name_expand;

        let (generics, generic_names, _) = self.generics.split_for_impl();
        let where_clause = fields_where_clause(
            &self.generics,
            self.fields.clone(),
            |ty| quote![for<'a> #ty: #shareable + #const_typed + 'static],
        );

        let type_fields = self.fields.iter().map(|field| {
            let ident = field.ident.as_ref().unwrap();
            let ty = &field.ty;
            quote! {(
                <#ty as #const_typed>::__expand_as_type(scope),
                core::mem::offset_of!(Self, #ident)
            )}
        });
        let expand_fields = self.fields.iter().enumerate().map(|(idx, field)| {
            let ident = field.ident.as_ref().unwrap();
            let ty = &field.ty;
            quote! {
                #ident: <#ty as #shareable>::__expand_runtime_place(
                    scope,
                    #field_ptr::<#ty>(scope, field_ptr, #idx),
                )
            }
        });

        quote! {
            impl #generics #const_typed for #name #generic_names #where_clause {
                fn __expand_as_type(scope: &#scope) -> #type_handle {
                    let fields = [#(#type_fields),*];
                    #struct_ty::<Self>(scope, &fields)
                }
            }

            impl #generics #shareable for #name #generic_names #where_clause {
                fn __expand_runtime_place(scope: &#scope, field_ptr: #value) -> Self::ExpandType {
                    #name_expand {
                        #(#expand_fields),*
                    }
                }
            }

            impl #generics #slice_element for #name #generic_names #where_clause {
                fn __expand_place(scope: &#scope, elem: #value) -> Self::ExpandType {
                    <Self as #shareable>::__expand_runtime_place(scope, elem)
                }
            }
        }
    }

    fn expand_ty(&self) -> proc_macro2::TokenStream {
        let expand_derives = match &self.derive {
            Some(derives) => quote![#[#derives]],
            None => quote![],
        };

        let fields = self.fields.iter().map(TypeField::expand_field);
        let name = &self.name_expand;
        let generics = &self.generics;
        let vis = &self.vis;
        let attrs = &self.attrs;

        quote! {
            #expand_derives
            #(#attrs)*
            #vis struct #name #generics {
                #(#fields),*
            }
        }
    }

    fn clone_expand(&self) -> proc_macro2::TokenStream {
        let clone = prelude_type("ExpandTypeClone");

        let fields = self.fields.iter().map(TypeField::clone_field);
        let name = &self.name_expand;
        let generics = &self.generics;

        let (generics_impl, generics_use, where_clause) = generics.split_for_impl();

        quote! {
            impl #generics_impl #clone for #name #generics_use #where_clause {
                fn clone_unchecked(&self) -> Self {
                    Self {
                        #(#fields),*
                    }
                }
            }
        }
    }

    fn deref_expand(&self) -> TokenStream {
        let deref = prelude_type("DerefExpand");
        let scope = prelude_type("Scope");
        let name = &self.name_expand;
        let generics = self.deref_generics();
        let fields = self.fields.iter().map(TypeField::deref_field);

        let (impl_generics, _, where_clause) = generics.split_for_impl();
        let (_, type_generics, _) = self.generics.split_for_impl();

        quote! {
            #[allow(unused_lifetimes)]
            impl #impl_generics #deref for #name #type_generics #where_clause {
                type Target = Self;

                fn __expand_deref_method(&self, scope: &#scope) -> Self {
                    Self { #(#fields,)* }
                }
            }
        }
    }

    fn launch_ty(&self) -> proc_macro2::TokenStream {
        let name = &self.name_launch;
        let fields = self.fields.iter().map(TypeField::launch_field);
        let generics = self.expanded_generics();
        let where_clause = self.launch_arg_where();
        let vis = &self.vis;

        quote! {
            #vis struct #name #generics #where_clause {
                #(#fields),*
            }
        }
    }

    fn launch_new(&self) -> proc_macro2::TokenStream {
        let args = self.fields.iter().map(TypeField::launch_new_arg);
        let fields = self.fields.iter().map(|field| &field.ident);
        let name = &self.name_launch;

        let generics = self.expanded_generics();
        let (generics_impl, generics_use, _) = generics.split_for_impl();
        let where_clause = self.launch_arg_where();
        let vis = &self.vis;

        quote! {
            impl #generics_impl #name #generics_use #where_clause {
                /// New kernel
                #[allow(clippy::too_many_arguments)]
                #vis fn new(#(#args),*) -> Self {
                    Self {
                        #(#fields),*
                    }
                }
            }
        }
    }

    fn register_impl(&self) -> proc_macro2::TokenStream {
        let kernel_launcher = prelude_type("KernelLauncher");
        let launch_arg = prelude_type("LaunchArg");
        let compilation_ty = self.compilation_ty_ident();
        let fields =
            self.fields.iter().map(TypeField::split).map(
                |(_, ident, ty, comptime)| match comptime {
                    true => quote![#ident: arg.#ident],
                    false => quote![#ident: <#ty as #launch_arg>::register(arg.#ident, launcher)],
                },
            );

        quote! {
            fn register(arg: Self::RuntimeArg, launcher: &mut #kernel_launcher) -> Self::CompilationArg {
                #compilation_ty {
                    #(#fields),*
                }
            }
        }
    }

    fn cube_type_impl(&self) -> proc_macro2::TokenStream {
        let cube_type = prelude_type("CubeType");
        let name = &self.ident;
        let name_expand = &self.name_expand;

        let (generics, generic_names, where_clause) = self.generics.split_for_impl();

        quote! {
            impl #generics #cube_type for #name #generic_names #where_clause {
                type ExpandType = #name_expand #generic_names;
            }
        }
    }

    fn compilation_ty_ident(&self) -> Ident {
        Ident::new(
            format!("{}CompilationArg", self.ident).as_str(),
            self.ident.span(),
        )
    }

    fn compilation_ty(&self, name: &Ident) -> proc_macro2::TokenStream {
        let name_debug = &self.ident;
        let fields = self.fields.iter().map(TypeField::compilation_arg_field);
        let generics = &self.generics;
        let (type_generics_names, impl_generics, _) = self.generics.split_for_impl();
        let vis = &self.vis;
        let where_clause = self.launch_arg_where();

        fn generate<'a, F: Fn(&Ident) -> TokenStream>(
            fields: impl Iterator<Item = &'a TypeField>,
            func: F,
        ) -> Vec<TokenStream> {
            fields
                .map(|field| func(field.ident.as_ref().unwrap()))
                .collect::<Vec<_>>()
        }

        let clone = generate(self.fields.iter(), |name| quote!(#name: self.#name.clone()));
        let hash = generate(self.fields.iter(), |name| quote!(self.#name.hash(state)));
        let partial_eq = generate(
            self.fields.iter(),
            |name| quote!(self.#name.eq(&other.#name)),
        );
        let debug = generate(
            self.fields.iter(),
            |name| quote!(.field(stringify!(#name), &self.#name)),
        );

        quote! {
            #vis struct #name #generics #where_clause {
                #(#fields),*
            }

            impl #type_generics_names Clone for #name #impl_generics #where_clause {
                fn clone(&self) -> Self {
                    Self {
                        #(#clone,)*
                    }
                }
            }

            impl #type_generics_names core::hash::Hash for #name #impl_generics #where_clause {
                fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
                    #(#hash;)*
                }
            }

            impl #type_generics_names core::cmp::PartialEq for #name #impl_generics #where_clause {
                fn eq(&self, other: &Self) -> bool {
                    #(#partial_eq &&)* true
                }
            }

            impl #type_generics_names core::fmt::Debug for #name #impl_generics #where_clause {
                fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                    f.debug_struct(stringify!(#name_debug))
                    #(#debug)*
                    .finish()
                }
            }
            impl #type_generics_names core::cmp::Eq for #name #impl_generics #where_clause { }
        }
    }

    fn launch_arg_impl(&self) -> proc_macro2::TokenStream {
        let launch_arg = prelude_type("LaunchArg");
        let cube_type = prelude_type("CubeType");
        let body_input =
            self.fields
                .iter()
                .map(TypeField::split)
                .map(|(_vis, name, ty, is_comptime)| {
                    if is_comptime {
                        quote![#name: arg.#name.clone()]
                    } else {
                        quote![#name: <#ty as #launch_arg>::expand(&arg.#name, builder)]
                    }
                });

        let name = &self.ident;
        let name_launch = &self.name_launch;
        let name_expand = &self.name_expand;

        let (type_generics, type_generic_names, _) = self.generics.split_for_impl();
        let where_clause = self.launch_arg_where();

        let register_impl = self.register_impl();

        let (_, compilation_generics, _) = self.generics.split_for_impl();
        let all = self.expanded_generics();
        let (_, all_generic_names, _) = all.split_for_impl();

        let compilation_ident = self.compilation_ty_ident();
        let compilation_arg = self.compilation_ty(&compilation_ident);

        quote! {
            #compilation_arg

            impl #type_generics #launch_arg for #name #type_generic_names #where_clause {
                type RuntimeArg = #name_launch #all_generic_names;
                type CompilationArg = #compilation_ident #compilation_generics;

                #register_impl

                fn expand(
                    arg: &Self::CompilationArg,
                    builder: &mut KernelBuilder,
                ) -> <Self as #cube_type>::ExpandType {
                    #name_expand {
                        #(#body_input),*
                    }
                }
            }
        }
    }

    fn expand_type_impl(&self) -> proc_macro2::TokenStream {
        let into_expand = prelude_type("IntoExpand");
        let place_expand = prelude_type("PlaceExpand");
        let debug = prelude_type("CubeDebug");
        let as_ref = prelude_type("AsRefExpand");
        let as_mut = prelude_type("AsMutExpand");
        let scope = prelude_type("Scope");

        let name_expand = &self.name_expand;
        let (generics, generic_names, where_clause) = self.generics.split_for_impl();
        let create_place_body =
            self.fields
                .iter()
                .map(TypeField::split)
                .map(|(_, ident, _, is_comptime)| {
                    if is_comptime {
                        quote![#ident: self.#ident]
                    } else {
                        quote![#ident: #place_expand::create_mut_place(self.#ident, scope)]
                    }
                });
        let read_place_body =
            self.fields
                .iter()
                .map(TypeField::split)
                .map(|(_, ident, _, is_comptime)| {
                    if is_comptime {
                        quote![#ident: self.#ident]
                    } else {
                        quote![#ident: #place_expand::read_place(self.#ident, scope)]
                    }
                });

        quote! {
            impl #generics #into_expand for #name_expand #generic_names #where_clause {
                type Expand = Self;

                fn into_expand(self, _: &#scope) -> Self {
                    self
                }
            }

            impl #generics #place_expand for #name_expand #generic_names #where_clause {
                fn create_mut_place(self, scope: &#scope) -> Self {
                    Self {
                        #(#create_place_body),*
                    }
                }

                fn read_place(self, scope: &#scope) -> Self {
                    Self {
                        #(#read_place_body),*
                    }
                }
            }

            impl #generics #debug for #name_expand #generic_names #where_clause {}
            impl #generics #as_ref for #name_expand #generic_names #where_clause {
                fn __expand_ref_method(&self, _: &#scope) -> &Self {
                    self
                }
            }
            impl #generics #as_mut for #name_expand #generic_names #where_clause {
                fn __expand_ref_mut_method(&mut self, _: &#scope) -> &mut Self {
                    self
                }
            }
        }
    }

    fn deref_generics(&self) -> Generics {
        let cube_type = prelude_type("CubeType");
        let deref = prelude_type("DerefExpand");
        let mut generics = self.generics.clone();
        let mut lifetime = format_ident!("__cube_deref");
        while generics
            .lifetimes()
            .any(|param| param.lifetime.ident == lifetime)
        {
            lifetime = format_ident!("{lifetime}_");
        }
        let lifetime = syn::Lifetime::new(&format!("'{lifetime}"), lifetime.span());

        for field in self
            .fields
            .iter()
            .filter(|field| !field.comptime.is_present())
        {
            let ty = &field.ty;
            let expand_type = quote!(<#ty as #cube_type>::ExpandType);
            // The intentionally unused higher-ranked lifetime defers checking concrete
            // bounds until this impl is used. This keeps non-dereferenceable fields valid
            // without introducing associated-type equalities that conflict for aliases.
            generics.make_where_clause().predicates.push(parse_quote!(
                for<#lifetime> #expand_type: #deref<Target = #expand_type>
            ));
        }

        generics
    }

    /// The `HarnessOutput` and `TableInput` impls, built from each
    /// field's own, and the conversion from the struct to its launch argument
    /// that a harness takes it as an input with.
    pub fn generate_harness(&self) -> syn::Result<TokenStream> {
        if let Some(field) = self.fields.iter().find(|field| field.comptime.is_present()) {
            return Err(syn::Error::new_spanned(
                field.ident.as_ref().unwrap(),
                "`CubeHarness` doesn't support comptime fields, since they can't be read back",
            ));
        }

        let harness_output = prelude_type("HarnessOutput");
        let harness_input = prelude_type("HarnessInput");
        let launch_arg = prelude_type("LaunchArg");
        let cube_type = prelude_type("CubeType");
        let client = prelude_type("Client");
        let scope = prelude_type("Scope");
        let native_expand = prelude_type("NativeExpand");
        let core = core_path();
        let gate = self.harness.clone().unwrap_or_default().attr();

        let name = &self.ident;
        let name_launch = &self.name_launch;
        let names = self
            .fields
            .iter()
            .map(|field| field.ident.as_ref().unwrap())
            .collect::<Vec<_>>();
        let tys = self
            .fields
            .iter()
            .map(|field| &field.ty)
            .collect::<Vec<_>>();
        let outs = (0..names.len())
            .map(|i| format_ident!("__out_{i}"))
            .collect::<Vec<_>>();

        let (generics, generic_names, _) = self.generics.split_for_impl();
        let fields_bounded = |bound: &dyn Fn(&Type) -> TokenStream| {
            bounded_where_clause(&self.generics, self.fields.iter().cloned(), bound)
        };
        let output_where = fields_bounded(&|ty| quote![#ty: #harness_output<Host = #ty>]);
        let launch_generics = Generics {
            where_clause: self.launch_arg_where(),
            ..self.generics.clone()
        };
        let from_where = bounded_where_clause(
            &launch_generics,
            self.fields.iter().cloned(),
            |ty| quote![<#ty as #launch_arg>::RuntimeArg: ::core::convert::From<#ty>],
        );

        let table_input = prelude_type("TableInput");
        let name_expand = &self.name_expand;
        let tuple = quote![(#(#tys,)*)];
        let input_where =
            fields_bounded(&|ty| quote![#ty: #table_input<Host = #ty> + ::core::clone::Clone]);
        // A struct goes up a table as the tuple of its fields, which holds 1 to 12.
        let table = (1..=12).contains(&names.len()).then(|| {
            quote! {
                #gate
                impl #generics #table_input for #name #generic_names #input_where {
                    type Columns = <#tuple as #table_input>::Columns;
                    type Host = Self;

                    fn upload(
                        client: &#client,
                        rows: &[Self],
                    ) -> <Self::Columns as #launch_arg>::RuntimeArg {
                        let rows = rows
                            .iter()
                            .map(|row| (#(::core::clone::Clone::clone(&row.#names),)*))
                            .collect::<#core::__private::vec::Vec<_>>();
                        <#tuple as #table_input>::upload(client, &rows)
                    }

                    fn __expand_load_row(
                        scope: &#scope,
                        columns: &<Self::Columns as #cube_type>::ExpandType,
                        row: #native_expand<usize>,
                    ) -> <Self as #cube_type>::ExpandType {
                        let (#(#outs,)*) =
                            <#tuple as #table_input>::__expand_load_row(scope, columns, row);
                        #name_expand { #(#names: #outs,)* }
                    }
                }
            }
        });

        Ok(quote! {
            #gate
            impl #generics #harness_output for #name #generic_names #output_where {
                type Out = (#(<#tys as #harness_output>::Out,)*);
                type Host = Self;

                fn alloc(
                    client: &#client,
                    rows: usize,
                    lens: &mut impl ::core::iter::Iterator<Item = usize>,
                    handles: &mut #core::__private::vec::Vec<#core::server::Handle>,
                ) -> <Self::Out as #launch_arg>::RuntimeArg {
                    (#(<#tys as #harness_output>::alloc(client, rows, lens, handles),)*)
                }

                fn __expand_store(
                    scope: &#scope,
                    out: &mut <Self::Out as #cube_type>::ExpandType,
                    row: #native_expand<usize>,
                    value: <Self as #cube_type>::ExpandType,
                ) {
                    let (#(#outs,)*) = out;
                    #(<#tys as #harness_output>::__expand_store(
                        scope,
                        #outs,
                        ::core::clone::Clone::clone(&row),
                        value.#names,
                    );)*
                }

                fn read(
                    bytes: &mut impl ::core::iter::Iterator<Item = #core::bytes::Bytes>,
                    rows: usize,
                    lens: &mut impl ::core::iter::Iterator<Item = usize>,
                ) -> #core::__private::vec::Vec<Self> {
                    #(let mut #outs = <#tys as #harness_output>::read(bytes, rows, lens).into_iter();)*
                    (0..rows)
                        .map(|_| Self {
                            #(#names: #outs
                                .next()
                                .expect("every field should hold a value for every row"),)*
                        })
                        .collect()
                }
            }

            #table

            #gate
            impl #generics ::core::convert::From<#name #generic_names> for #name_launch #generic_names #from_where {
                fn from(value: #name #generic_names) -> Self {
                    Self {
                        #(#names: ::core::convert::Into::into(value.#names),)*
                    }
                }
            }

            #gate
            impl #generics #harness_input for #name #generic_names #from_where {
                type Carrier = Self;
                type Host = Self;

                fn carrier_arg(host: Self) -> <Self as #launch_arg>::RuntimeArg {
                    ::core::convert::Into::into(host)
                }

                fn __expand_from_carrier(
                    _scope: &#scope,
                    carrier: <Self as #cube_type>::ExpandType,
                ) -> <Self as #cube_type>::ExpandType {
                    carrier
                }
            }
        })
    }

    fn launch_arg_where(&self) -> Option<WhereClause> {
        if self.skip_bounds.is_present() {
            return self.generics.where_clause.clone();
        }
        let launch_arg = prelude_type("LaunchArg");
        let fields = self
            .fields
            .iter()
            .filter(|it| !it.comptime.is_present())
            .cloned();
        bounded_where_clause(&self.generics, fields, |param| quote![#param: #launch_arg])
    }
}

impl TypeField {
    pub fn expand_field(&self) -> TokenStream {
        let cube_type = prelude_type("CubeType");
        let vis = &self.vis;
        let name = self.ident.as_ref().unwrap();
        let ty = &self.ty;
        if self.comptime.is_present() {
            quote![#vis #name: #ty]
        } else {
            quote![#vis #name: <#ty as #cube_type>::ExpandType]
        }
    }

    pub fn clone_field(&self) -> TokenStream {
        let clone = prelude_type("ExpandTypeClone");
        let name = self.ident.as_ref().unwrap();
        let is_comptime = self.comptime.is_present();
        if is_comptime {
            quote![#name: self.#name.clone()]
        } else {
            quote![#name: #clone::clone_unchecked(&self.#name)]
        }
    }

    pub fn deref_field(&self) -> TokenStream {
        let deref = prelude_type("DerefExpand");
        let name = self.ident.as_ref().unwrap();
        if self.comptime.is_present() {
            quote![#name: self.#name.clone()]
        } else {
            quote![#name: #deref::__expand_deref_method(&self.#name, scope)]
        }
    }

    pub fn launch_field(&self) -> TokenStream {
        let launch_arg = prelude_type("LaunchArg");
        let vis = &self.vis;
        let name = self.ident.as_ref().unwrap();
        let ty = &self.ty;

        if !self.comptime.is_present() {
            quote![#vis #name: <#ty as #launch_arg>::RuntimeArg]
        } else {
            quote![#vis #name: #ty]
        }
    }

    pub fn launch_new_arg(&self) -> TokenStream {
        let launch_arg = prelude_type("LaunchArg");
        let name = self.ident.as_ref().unwrap();
        let ty = &self.ty;

        if !self.comptime.is_present() {
            quote![#name: <#ty as #launch_arg>::RuntimeArg]
        } else {
            quote![#name: #ty]
        }
    }

    pub fn compilation_arg_field(&self) -> TokenStream {
        let launch_arg = prelude_type("LaunchArg");
        let vis = &self.vis;
        let name = self.ident.as_ref().unwrap();
        let ty = &self.ty;

        if !self.comptime.is_present() {
            quote![#vis #name: <#ty as #launch_arg>::CompilationArg]
        } else {
            quote![#vis #name: #ty]
        }
    }

    pub fn split(&self) -> (&Visibility, &Ident, &Type, bool) {
        (
            &self.vis,
            self.ident.as_ref().unwrap(),
            &self.ty,
            self.comptime.is_present(),
        )
    }
}
