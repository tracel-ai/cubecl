use crate::{
    expression::{Block, Expression},
    parse::signature::KernelSignature,
    paths::{frontend_type, prelude_type},
    scope::{Context, DebugCapture},
    statement::{DefineKind, Statement},
};
use core::hash::Hash;
use darling::{FromMeta, ast::NestedMeta, util::Flag};
use proc_macro2::{Span, TokenStream};
use quote::{ToTokens, quote};
use std::{collections::BTreeMap, iter};
use syn::{
    AssocType, Attribute, ConstParam, Expr, GenericArgument, Generics, Ident, ItemFn, LitStr, Path,
    PathArguments, ReturnType, Signature, Type, TypeGroup, TypeParam, TypeParamBound, TypeParen,
    Visibility, parse_quote, punctuated::Punctuated, visit_mut::VisitMut,
};

use super::{desugar::Desugar, harness::HarnessGate};

#[derive(Default, FromMeta, Clone)]
pub(crate) struct KernelArgs {
    pub launch: Flag,
    pub launch_unchecked: Flag,
    pub debug_symbols: Flag,
    // Force override because macro hygiene can cause weird issues
    pub no_debug_symbols: Flag,
    pub fast_math: Option<Expr>,
    /// Round every float product and sum on its own, fusing no multiply-add.
    pub no_contraction: Flag,
    pub debug: Flag,
    pub create_dummy_kernel: Flag,
    /// Generate expansion only, for expanding existing types
    pub expand_only: Flag,
    /// Generate a harness, gated by `cfg(test)` unless another gate is given.
    pub harness: Option<HarnessGate>,
    pub cluster_dim: Option<Expr>,
    pub src_file: Option<LitStr>,
    /// Base traits for a split expand trait
    pub expand_base_traits: Option<String>,
    /// Force the expand for a trait impl
    pub force_expand: Flag,
    /// Pass define types explicitly, to allow concrete types instead of auto-generating them
    pub explicit_define: Flag,
    #[darling(default)]
    pub address_type: AddressType,
}

pub enum ExecutionMode {
    /// Checked kernels are safe.
    Checked,
    /// Unchecked kernels are unsafe.
    Unchecked,
}

#[derive(Default, FromMeta, PartialEq, Eq, Clone, Copy)]
pub(crate) enum AddressType {
    #[default]
    U32,
    U64,
    Dynamic,
}

pub fn from_tokens<T: FromMeta>(tokens: TokenStream) -> syn::Result<T> {
    let meta = NestedMeta::parse_meta_list(tokens)?;
    T::from_list(&meta).map_err(syn::Error::from)
}

impl KernelArgs {
    pub fn is_launch(&self) -> bool {
        self.launch.is_present() || self.launch_unchecked.is_present()
    }

    /// Whether and when the expansion records source locations and variable names.
    ///
    /// [`DebugCapture::Profile`] follows `cubecl-core`'s `DEBUG` profile flag, so plain `#[cube]`
    /// helpers omit debug hooks when `cubecl-core` is built with `debug = false`, even when called
    /// from a `#[cube(debug_symbols)]` kernel, unless `CUBECL_DEBUG=1` is set.
    pub fn debug_capture(&self) -> DebugCapture {
        if self.forces_full_debug_info() {
            return DebugCapture::Always;
        }
        if self.no_debug_symbols.is_present() {
            return DebugCapture::None;
        }
        DebugCapture::Profile
    }

    /// Whether the kernel asks for full debug data, whatever the cargo profile.
    pub fn forces_full_debug_info(&self) -> bool {
        self.debug_symbols.is_present()
            || (cfg!(debug_symbols) && !self.no_debug_symbols.is_present())
    }
}

#[derive(Clone)]
pub struct GenericArg {
    pub expand_ty: syn::Path,
    pub kind: DefineKind,
}

#[derive(Clone)]
pub struct GenericAnalysis {
    pub map: BTreeMap<syn::Ident, GenericArg>,
}

impl GenericAnalysis {
    pub fn process_generic_names(&self, ty: &syn::Generics) -> TokenStream {
        let mut output = quote![];

        if ty.params.is_empty() {
            return output;
        }

        for param in ty.params.iter() {
            match param {
                syn::GenericParam::Type(TypeParam { ident, .. })
                | syn::GenericParam::Const(ConstParam { ident, .. }) => {
                    if let Some(GenericArg { expand_ty, .. }) = self.map.get(ident) {
                        output.extend(quote![#expand_ty,]);
                    } else {
                        output.extend(quote![#ident,]);
                    }
                }
                other => output.extend(quote![#other,]),
            }
        }

        quote! {
            ::<#output>
        }
    }

    pub fn register_types(
        &self,
        mut name_mapping: BTreeMap<Ident, (Ident, Option<usize>)>,
        scope: TokenStream,
        has_self: bool,
        launch: bool,
    ) -> TokenStream {
        let mut output = quote![];
        let self_ = has_self.then(|| quote![self.]);

        for (
            ident,
            GenericArg {
                kind, expand_ty, ..
            },
        ) in self.map.iter()
        {
            let name = match name_mapping.remove(ident) {
                Some((name, index)) => match index {
                    Some(index) => {
                        // The defined type should be an array or vector that support indexing.
                        quote! { #self_ #name[#index].into() }
                    }
                    None => quote! { #self_ #name.into() },
                },
                None if !launch => {
                    continue;
                }
                None => match kind {
                    DefineKind::Type => quote![#ident::elem_type(&#scope)],
                    DefineKind::Size => quote![#ident::value()],
                },
            };
            match kind {
                DefineKind::Type => {
                    output.extend(quote! {
                        #scope.register_type::<#expand_ty>(#name);
                    });
                }
                DefineKind::Size => {
                    output.extend(quote! {
                        #scope.register_size::<#expand_ty>(#name);
                    });
                }
            }
        }
        if !name_mapping.is_empty() {
            for key in name_mapping.keys() {
                let err = syn::Error::new_spanned(
                    key,
                    format!("Generic `{key}` isn't defined correctly. Only `Float`, `Int` and `Numeric` generics can be defined with only a single trait bound."),
                ).into_compile_error();
                output.extend(err);
            }
        }

        output
    }

    pub fn process_ty(&self, ty: &syn::Type) -> syn::Type {
        fn process_ty_inner(ty: &mut Type, map: &BTreeMap<syn::Ident, GenericArg>) {
            match ty {
                Type::Array(type_array) => process_ty_inner(&mut type_array.elem, map),
                Type::Group(type_group) => process_ty_inner(&mut type_group.elem, map),
                Type::Paren(type_paren) => process_ty_inner(&mut type_paren.elem, map),
                Type::Path(type_path) => {
                    if let Some(GenericArg { expand_ty, .. }) =
                        type_path.path.get_ident().and_then(|ident| map.get(ident))
                    {
                        type_path.path = expand_ty.clone();
                    }
                    let generics = all_path_args_mut(&mut type_path.path);
                    for generic in generics {
                        process_generic_param_inner(generic, map);
                    }
                }
                Type::Ptr(type_ptr) => process_ty_inner(&mut type_ptr.elem, map),
                Type::Reference(type_reference) => process_ty_inner(&mut type_reference.elem, map),
                Type::Slice(type_slice) => process_ty_inner(&mut type_slice.elem, map),
                Type::Tuple(type_tuple) => {
                    for ty in type_tuple.elems.iter_mut() {
                        process_ty_inner(ty, map);
                    }
                }
                // Maybe implement this later
                Type::ImplTrait(_) => {}
                _ => {}
            }
        }

        fn process_generic_param_inner(
            arg: &mut GenericArgument,
            map: &BTreeMap<syn::Ident, GenericArg>,
        ) {
            match arg {
                GenericArgument::Type(Type::Path(path))
                    if path
                        .path
                        .get_ident()
                        .is_some_and(|ident| map.contains_key(ident)) =>
                {
                    let GenericArg { expand_ty, .. } =
                        map.get(path.path.get_ident().unwrap()).unwrap();
                    path.path = expand_ty.clone();
                }
                GenericArgument::Type(ty) => process_ty_inner(ty, map),
                GenericArgument::AssocType(AssocType {
                    generics: Some(generics),
                    ..
                }) => {
                    for arg in generics.args.iter_mut() {
                        process_generic_param_inner(arg, map);
                    }
                }
                _ => {}
            }
        }
        let mut ty = ty.clone();
        process_ty_inner(&mut ty, &self.map);
        ty
    }

    pub fn from_generics(generics: &syn::Generics, explicit_defines: bool) -> Self {
        let mut map = BTreeMap::new();
        let elem_expand = prelude_type("DynamicScalar");
        let size_expand = prelude_type("DynamicSize");
        let slot = prelude_type("GenericSlot");

        for (position, type_param) in generics.type_params().enumerate() {
            if type_param.bounds.len() > 1 {
                continue;
            }

            if let Some(syn::TypeParamBound::Trait(trait_bound)) = type_param.bounds.first()
                && let Some(bound) = trait_bound.path.get_ident()
            {
                let name = bound.to_string();
                let ident = type_param.ident.clone();
                // Keyed by position, not by kernel, so the same slot in two
                // kernels is the same type and shares instantiations.
                let position = proc_macro2::Literal::usize_unsuffixed(position);
                let marker_ty: syn::Path = parse_quote!(#slot<#position>);

                match name.as_str() {
                    "Float" | "Int" | "Numeric" | "CubePrimitive" | "Complex" => {
                        if explicit_defines {
                            map.insert(
                                ident.clone(),
                                GenericArg {
                                    expand_ty: parse_quote!(#ident),
                                    kind: DefineKind::Type,
                                },
                            );
                        } else {
                            map.insert(
                                ident,
                                GenericArg {
                                    expand_ty: parse_quote!(#elem_expand<#marker_ty>),
                                    kind: DefineKind::Type,
                                },
                            );
                        }
                    }
                    "Size" => {
                        if explicit_defines {
                            map.insert(
                                ident.clone(),
                                GenericArg {
                                    expand_ty: parse_quote!(#ident),
                                    kind: DefineKind::Size,
                                },
                            );
                        } else {
                            map.insert(
                                type_param.ident.clone(),
                                GenericArg {
                                    expand_ty: parse_quote!(#size_expand<#marker_ty>),
                                    kind: DefineKind::Size,
                                },
                            );
                        }
                    }
                    _ => {}
                };
            };
        }

        Self { map }
    }
}

pub struct Launch {
    pub args: KernelArgs,
    pub vis: Visibility,
    pub func: KernelFn,
    pub kernel_generics: Generics,
    pub launch_generics: Generics,
}

#[derive(Clone)]
pub struct KernelFn {
    pub attrs: Vec<Attribute>,
    pub vis: Visibility,
    pub sig: KernelSignature,
    pub body: KernelBody,
    pub full_name: String,
    pub span: Span,
    pub context: Context,
    pub args: KernelArgs,
    pub analysis: GenericAnalysis,
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub enum KernelBody {
    Block(Block),
    Verbatim(TokenStream),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
/// A generic type that is mapped to a runtime values that implements Into<StorageType>.
pub enum DefinedGeneric {
    /// The define annotation is on a single generic element.
    Single(Ident),
    /// The define annotation is on multiple generic elements.
    ///
    /// The runtime value that maps multiple generics must be an array.
    Multiple(Ident, usize),
}

impl DefinedGeneric {
    /// Whether the defined type contains the provided ident.
    pub fn contains_ident(&self, ident_input: &Ident) -> bool {
        self.ident() == ident_input
    }

    /// Retrieves the ident of the defined generic
    pub fn ident(&self) -> &Ident {
        match self {
            DefinedGeneric::Single(ident, ..) => ident,
            DefinedGeneric::Multiple(ident, ..) => ident,
        }
    }
}

impl KernelFn {
    pub fn from_sig_and_block(
        attrs: Vec<Attribute>,
        vis: Visibility,
        sig: Signature,
        mut block: syn::Block,
        full_name: String,
        args: &KernelArgs,
    ) -> syn::Result<Self> {
        let debug_capture = args.debug_capture();

        let span = Span::call_site();
        let sig = KernelSignature::from_signature(sig, args)?;

        let analysis =
            GenericAnalysis::from_generics(&sig.generics, args.explicit_define.is_present());

        let mut context = Context::new(sig.returns.ty(), debug_capture, false);
        context.extend(sig.parameters.clone());

        Desugar.visit_block_mut(&mut block);

        let (mut block, _) = context.in_scope(|ctx| Block::from_block(block, ctx))?;

        Self::patch_mut_owned_inputs(&mut block, &sig);

        Ok(KernelFn {
            attrs,
            vis,
            sig,
            body: KernelBody::Block(block),
            full_name,
            span,
            context,
            analysis,
            args: args.clone(),
        })
    }

    /// We need to call `PlaceExpand::create_mut_place` on mutable owned inputs since their
    /// local variables need to be identified as mut, which is done at
    /// initialization.
    ///
    /// However, we don't specify mutability during initialization when we don't
    /// need to mutate the type in the current scope; it is done in the
    /// function that receives the mutable parameter as input. Therefore, we
    /// need to adjust the mutability here.
    fn patch_mut_owned_inputs(block: &mut Block, sig: &KernelSignature) {
        let mut mappings = Vec::new();
        let place_expand = frontend_type("PlaceExpand");

        // A closure is called, never a place: it stays the parameter it was passed as.
        for s in sig.parameters.iter() {
            if s.mutability.is_some() && !is_closure_ty(&s.ty) {
                let name = s.name.clone();
                let expression = Expression::Verbatim {
                    tokens: quote! {
                        let mut #name = #place_expand::create_mut_place(#name, scope);
                    },
                };
                let stmt = Statement::Expression {
                    expression: Box::new(expression),
                    terminated: false,
                    span: None,
                };
                mappings.push(stmt);
            }
        }

        if !mappings.is_empty() {
            mappings.append(&mut block.inner);
            block.inner = mappings;
        }
    }
}

impl Launch {
    pub fn from_item_fn(function: ItemFn, args: KernelArgs) -> syn::Result<Self> {
        let ret = function.sig.output.clone();

        let vis = function.vis;
        let full_name = function.sig.ident.to_string();
        let mut func = KernelFn::from_sig_and_block(
            // When generating code, this function will be wrapped in
            // a module. By setting the visibility to pub here, we
            // ensure that the function is visible outside that
            // module.
            function.attrs,
            Visibility::Public(parse_quote![pub]),
            function.sig,
            *function.block,
            full_name,
            &args,
        )?;

        // Bail early if the user tries to have a return type in a launch kernel.
        if args.is_launch()
            && let ReturnType::Type(arrow, ty) = &ret
        {
            // Span both the arrow and the return type
            let mut ts = arrow.to_token_stream();
            ts.extend(ty.into_token_stream());

            return Err(syn::Error::new_spanned(
                ts,
                format!(
                    "This is a launch kernel and cannot have a return type. Remove `-> {}`. Use mutable output arguments instead in order to get values out from kernels.",
                    ty.into_token_stream()
                ),
            ));
        }

        let mut kernel_generics = func.sig.generics.clone();
        kernel_generics.params.clear();
        let explicit_define = args.explicit_define.is_present();

        for param in func.sig.generics.params.iter_mut() {
            // We remove generic arguments based on defined types.
            let is_defined = |ident| {
                func.sig
                    .parameters
                    .iter()
                    .any(|p| p.defines.iter().any(|d| d.contains_ident(ident)))
            };
            match param.clone() {
                syn::GenericParam::Type(TypeParam { ident, .. })
                    if is_defined(&ident) && !explicit_define => {}
                param => {
                    kernel_generics.params.push(param);
                }
            }
        }

        let mut launch_generics = kernel_generics.clone();
        launch_generics.params =
            Punctuated::from_iter(iter::once(parse_quote!['kernel]).chain(launch_generics.params));

        Ok(Launch {
            args,
            vis,
            func,
            launch_generics,
            kernel_generics,
        })
    }
}

pub fn expand_kernel_ty(mut ty: Type, is_const: bool) -> syn::Result<Type> {
    if is_const {
        Ok(ty)
    } else if let Some(closure) = expand_closure_ty(&ty)? {
        Ok(closure)
    } else {
        let cube_type = prelude_type("CubeType");
        map_type_normalized(&mut ty, &|ty| parse_quote![<#ty as #cube_type>::ExpandType])?;
        Ok(ty)
    }
}

/// The expand type of a closure parameter, `impl FnMut(A, ..) -> R` becoming
/// `impl FnMut(&Scope, <A as CubeType>::ExpandType, ..) -> <R as CubeType>::ExpandType`: the
/// closure a `#[cube]` caller passes expands to one taking the scope first, and a call of the
/// parameter passes it ([`is_closure_ty`]). `None` for a type that is not such a closure.
fn expand_closure_ty(ty: &Type) -> syn::Result<Option<Type>> {
    let mut ty = ty.clone();
    let Type::ImplTrait(impl_trait) = &mut ty else {
        return Ok(None);
    };
    let mut is_closure = false;
    for bound in impl_trait.bounds.iter_mut() {
        let Some(args) = closure_arguments_mut(bound) else {
            continue;
        };
        for input in args.inputs.iter_mut() {
            input.ty = expand_kernel_ty(input.ty.clone(), false)?;
        }
        let scope = prelude_type("Scope");
        args.inputs.insert(0, parse_quote![&#scope]);
        if let ReturnType::Type(_, output) = &mut args.output {
            **output = expand_kernel_ty(*output.clone(), false)?;
        }
        is_closure = true;
    }
    Ok(is_closure.then_some(ty))
}

/// Whether `ty` is a closure parameter's type, `impl Fn(..)`, `impl FnMut(..)` or
/// `impl FnOnce(..)`, as `#[cube]` calls it.
pub fn is_closure_ty(ty: &Type) -> bool {
    match ty {
        Type::ImplTrait(impl_trait) => impl_trait.bounds.iter().any(|bound| {
            let mut bound = bound.clone();
            closure_arguments_mut(&mut bound).is_some()
        }),
        _ => false,
    }
}

/// The parenthesized arguments of a `Fn`, `FnMut` or `FnOnce` bound.
fn closure_arguments_mut(
    bound: &mut TypeParamBound,
) -> Option<&mut syn::ParenthesizedGenericArguments> {
    let TypeParamBound::Trait(bound) = bound else {
        return None;
    };
    let last = bound.path.segments.last_mut()?;
    let is_fn = matches!(last.ident.to_string().as_str(), "Fn" | "FnMut" | "FnOnce");
    match &mut last.arguments {
        PathArguments::Parenthesized(args) if is_fn => Some(args),
        _ => None,
    }
}

pub fn map_type_normalized(ty: &mut Type, op: &impl Fn(&Type) -> Type) -> syn::Result<()> {
    match ty {
        Type::Group(type_group) => map_type_normalized(&mut type_group.elem, op)?,
        Type::ImplTrait(impl_trait) => {
            return Err(syn::Error::new_spanned(
                impl_trait,
                "`impl Trait` is not supported in kernel arguments",
            ));
        }
        // Probably won't work with inference but we can at least try
        Type::Infer(_) => {}
        // Do nothing
        Type::Macro(type_macro) if type_macro.mac.path.is_ident("comptime_type") => {}
        Type::Macro(type_macro) => {
            return Err(syn::Error::new_spanned(
                type_macro,
                "macro types are not allowed as kernel arguments",
            ));
        }
        Type::Never(_) => {}
        Type::Paren(type_paren) => map_type_normalized(&mut type_paren.elem, op)?,
        Type::Ptr(type_ptr) => map_type_normalized(&mut type_ptr.elem, op)?,
        Type::Reference(type_reference) => map_type_normalized(&mut type_reference.elem, op)?,
        Type::TraitObject(trait_object) => {
            return Err(syn::Error::new_spanned(
                trait_object,
                "trait objects (`dyn Trait`) are not allowed as kernel arguments",
            ));
        }
        // the `ExpandType` of tuple equals the expand type of each constituent, so we can
        // probably support more cases by handling each contained type separately. Won't hurt
        // at least.
        Type::Tuple(type_tuple) => {
            for ty in type_tuple.elems.iter_mut() {
                map_type_normalized(ty, op)?;
            }
        }
        Type::Verbatim(_) => {}
        other => {
            *other = op(other);
        }
    }
    Ok(())
}

pub fn all_path_args_mut(path: &mut Path) -> impl Iterator<Item = &mut GenericArgument> {
    path.segments
        .iter_mut()
        .flat_map(|it| match &mut it.arguments {
            syn::PathArguments::AngleBracketed(args) => args.args.iter_mut().collect::<Vec<_>>(),
            _ => vec![],
        })
}

pub fn strip_ref(ty: Type) -> Type {
    match ty {
        Type::Reference(reference) => strip_ref(*reference.elem),
        Type::Ptr(ptr) => strip_ref(*ptr.elem),
        Type::Group(paren) => Type::Group(TypeGroup {
            elem: Box::new(strip_ref(*paren.elem)),
            ..paren
        }),
        Type::Paren(paren) => Type::Paren(TypeParen {
            elem: Box::new(strip_ref(*paren.elem)),
            ..paren
        }),
        ty => ty,
    }
}

/// Replaces a tuple type behind any references, pointers, groups or parentheses with the
/// binding `name`, so the argument built from the type passes the tuple as a whole.
pub fn tuple_to_binding(ty: &mut Type, name: &Ident) {
    match ty {
        Type::Group(type_group) => tuple_to_binding(&mut type_group.elem, name),
        Type::Paren(type_paren) => tuple_to_binding(&mut type_paren.elem, name),
        Type::Ptr(type_ptr) => tuple_to_binding(&mut type_ptr.elem, name),
        Type::Reference(type_reference) => tuple_to_binding(&mut type_reference.elem, name),
        Type::Tuple(_) => *ty = parse_quote![#name],
        _ => {}
    }
}

pub fn anon_lifetime_to_static(mut ty: Type) -> Type {
    fn map_ty(ty: &mut Type) {
        match ty {
            Type::Array(type_array) => map_ty(&mut type_array.elem),
            Type::Group(type_group) => map_ty(&mut type_group.elem),
            Type::Paren(type_paren) => map_ty(&mut type_paren.elem),
            Type::Path(type_path) => map_path(&mut type_path.path),
            Type::Ptr(type_ptr) => map_ty(&mut type_ptr.elem),
            Type::Reference(reference)
                if reference.lifetime.as_ref().is_none_or(|l| l.ident == "_") =>
            {
                reference.lifetime = Some(parse_quote!('static));
            }
            Type::Slice(type_slice) => map_ty(&mut type_slice.elem),
            Type::Tuple(type_tuple) => {
                for ty in type_tuple.elems.iter_mut() {
                    map_ty(ty);
                }
            }
            _ => {}
        }
    }

    fn map_path(path: &mut Path) {
        for arg in path.segments.iter_mut().map(|it| &mut it.arguments) {
            if let syn::PathArguments::AngleBracketed(args) = arg {
                for arg in args.args.iter_mut() {
                    map_arg(arg)
                }
            }
        }
    }

    fn map_arg(arg: &mut GenericArgument) {
        match arg {
            GenericArgument::Lifetime(lifetime) if lifetime.ident == "_" => {
                *lifetime = parse_quote!('static);
            }
            GenericArgument::Type(ty) => map_ty(ty),
            _ => {}
        }
    }

    map_ty(&mut ty);
    ty
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(ty: &Type) -> String {
        quote::quote!(#ty).to_string()
    }

    #[test]
    fn a_closure_parameter_takes_the_scope_first() {
        let ty: Type = parse_quote!(impl FnMut(u32) -> u32);
        let expanded = expand_closure_ty(&ty).unwrap().unwrap();
        // Parsed from a string: formatting would add a trailing comma to a quoted argument list.
        let expected: Type = syn::parse_str(
            "impl FnMut(&cubecl::prelude::Scope, <u32 as cubecl::prelude::CubeType>::ExpandType) \
             -> <u32 as cubecl::prelude::CubeType>::ExpandType",
        )
        .unwrap();
        assert_eq!(tokens(&expanded), tokens(&expected));
    }

    #[test]
    fn an_impl_trait_of_no_fn_bound_is_no_closure() {
        let ty: Type = parse_quote!(impl Iterator<Item = u32>);
        assert!(!is_closure_ty(&ty));
        assert!(expand_closure_ty(&ty).unwrap().is_none());
    }

    #[test]
    fn a_fn_bound_without_arguments_is_no_closure() {
        let ty: Type = parse_quote!(impl FnMut);
        assert!(!is_closure_ty(&ty));
    }

    // Each `HashMap` is seeded separately, so a hash-ordered expansion differs between calls.
    #[test]
    fn kernel_expansion_is_deterministic() {
        let item: ItemFn = parse_quote! {
            pub fn k<A: Float, B: Int, C: Numeric, D: CubePrimitive, E: Float, N: Size, M: Size>(
                input: &Array<A>,
                output: &mut Array<B>,
                #[comptime] c: u32,
            ) {}
        };
        let expand = || {
            let args: KernelArgs = from_tokens(quote![launch]).unwrap();
            Launch::from_item_fn(item.clone(), args)
                .unwrap()
                .to_token_stream()
                .to_string()
        };

        let first = expand();
        for _ in 0..16 {
            assert_eq!(expand(), first);
        }
    }

    #[test]
    fn debug_symbols_forces_always_capture() {
        let args: KernelArgs = from_tokens(quote![debug_symbols]).unwrap();
        assert_eq!(args.debug_capture(), DebugCapture::Always);
    }

    #[test]
    fn debug_symbols_takes_precedence_over_no_debug_symbols() {
        let args: KernelArgs = from_tokens(quote![debug_symbols, no_debug_symbols]).unwrap();
        assert_eq!(args.debug_capture(), DebugCapture::Always);
    }

    #[test]
    fn no_debug_symbols_disables_debug_capture() {
        let args: KernelArgs = from_tokens(quote![no_debug_symbols]).unwrap();
        assert_eq!(args.debug_capture(), DebugCapture::None);
    }

    #[test]
    fn plain_kernel_args_follow_profile_debug_capture() {
        let args: KernelArgs = from_tokens(quote![]).unwrap();
        let expected = if cfg!(debug_symbols) {
            DebugCapture::Always
        } else {
            DebugCapture::Profile
        };
        assert_eq!(args.debug_capture(), expected);
    }
}
