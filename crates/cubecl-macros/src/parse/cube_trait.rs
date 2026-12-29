use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::{
    Attribute, FnArg, Generics, Ident, ImplItem, ItemImpl, ItemTrait, Path, Receiver, ReceiverKind,
    Signature, Token, TraitItem, Type, TypeParamBound, Visibility, parse_quote,
    punctuated::Punctuated, spanned::Spanned, visit_mut::VisitMut,
};

use crate::{
    RemoveHelpers, ReplaceDefines,
    parse::{
        StripBounds, StripDefault,
        kernel::{KernelArgs, KernelFn},
        signature::{KernelParam, KernelSignature},
    },
};

pub struct CubeTrait {
    pub attrs: Vec<Attribute>,
    pub vis: Visibility,
    pub unsafety: Option<Token![unsafe]>,
    pub name: Ident,
    pub generics: Generics,
    pub items: Vec<CubeTraitItem>,
    pub original_trait: ItemTrait,
    pub expand_supertraits: Punctuated<TypeParamBound, Token![+]>,
}

pub struct CubeTraitImpl {
    pub unsafety: Option<Token![unsafe]>,
    pub struct_name: Type,
    pub trait_name: Path,
    pub generics: Generics,
    pub items: Vec<CubeTraitImplItem>,
    pub original_items: Vec<ImplItem>,
    pub force_expand: bool,
}

pub enum CubeTraitItem {
    Fn(KernelSignature),
    DefaultFn(KernelFn),
    Method(KernelSignature),
    DefaultMethod(KernelFn),
    Other(Option<Ident>, TokenStream),
}

pub enum CubeTraitImplItem {
    Fn(KernelFn),
    Method(KernelFn),
    Other(TokenStream),
}

impl CubeTraitItem {
    pub fn from_trait_item(
        trait_ty: &Ident,
        item: TraitItem,
        args: &KernelArgs,
    ) -> syn::Result<Self> {
        let res = match item {
            TraitItem::Fn(func) => {
                let is_method = has_receiver(&func.sig);
                let name = func.sig.ident.clone();
                let full_name = quote!(#trait_ty::#name).to_string();
                let vis = Visibility::Inherited;
                if let Some(body) = func.default {
                    let mut func = KernelFn::from_sig_and_block(
                        func.attrs, vis, func.sig, body, full_name, args,
                    )?;

                    match is_method {
                        true => {
                            func.sig.name = format_ident!("__expand_{}_method", func.sig.name);
                            CubeTraitItem::DefaultMethod(func)
                        }
                        false => {
                            func.sig.name = format_ident!("__expand_{}", func.sig.name);
                            CubeTraitItem::DefaultFn(func)
                        }
                    }
                } else {
                    let mut func = KernelSignature::from_trait_fn(func, args)?;
                    match is_method {
                        true => {
                            func.name = format_ident!("__expand_{}_method", func.name);
                            CubeTraitItem::Method(func)
                        }
                        false => {
                            func.name = format_ident!("__expand_{}", func.name);
                            CubeTraitItem::Fn(func)
                        }
                    }
                }
            }
            TraitItem::Type(t) => CubeTraitItem::Other(Some(t.ident.clone()), t.to_token_stream()),
            TraitItem::Const(c) => CubeTraitItem::Other(Some(c.ident.clone()), c.to_token_stream()),
            other => CubeTraitItem::Other(None, other.to_token_stream()),
        };
        Ok(res)
    }

    pub fn func(&self) -> Option<&KernelSignature> {
        match self {
            CubeTraitItem::Fn(func) => Some(func),
            _ => None,
        }
    }

    pub fn default_func(&mut self) -> Option<&mut KernelFn> {
        match self {
            CubeTraitItem::DefaultFn(func) => Some(func),
            _ => None,
        }
    }

    pub fn method(&self) -> Option<&KernelSignature> {
        match self {
            CubeTraitItem::Method(method) => Some(method),
            _ => None,
        }
    }

    pub fn default_method(&self) -> Option<&KernelFn> {
        match self {
            CubeTraitItem::DefaultMethod(method) => Some(method),
            _ => None,
        }
    }

    pub fn other(&self) -> Option<&TokenStream> {
        match self {
            CubeTraitItem::Other(_, tokens) => Some(tokens),
            _ => None,
        }
    }

    pub fn other_ident(&self) -> Option<&Ident> {
        match self {
            CubeTraitItem::Other(ident, _) => ident.as_ref(),
            _ => None,
        }
    }

    pub fn associated_method(&self) -> Option<TokenStream> {
        match self {
            CubeTraitItem::Method(sig) | CubeTraitItem::DefaultMethod(KernelFn { sig, .. }) => {
                let method_name = sig.name.clone();
                let param_names = sig.parameters.iter().skip(1).map(|it| &it.name);

                let mut sig = sig.clone();
                sig.name =
                    format_ident!("{}", sig.name.to_string().strip_suffix("_method").unwrap());
                let this_ty = sig.parameters.remove(0).ty;

                let mut this_param = KernelParam::from_param(parse_quote!(this: #this_ty)).unwrap();
                this_param.mutability = Some(Token![mut](this_ty.span()));

                sig.parameters.insert(0, this_param);
                sig.receiver_arg = None;

                Some(quote! {
                    #sig {
                        this.#method_name(scope, #(#param_names),*)
                    }
                })
            }
            CubeTraitItem::Fn(_) | CubeTraitItem::DefaultFn(_) | CubeTraitItem::Other(..) => None,
        }
    }

    pub fn has_owned_self(&self) -> bool {
        match self {
            CubeTraitItem::Method(sig) | CubeTraitItem::DefaultMethod(KernelFn { sig, .. }) => {
                matches!(
                    sig.receiver_arg,
                    Some(FnArg::Receiver(Receiver {
                        kind: ReceiverKind::Value,
                        ..
                    }))
                )
            }
            CubeTraitItem::Fn(..) | CubeTraitItem::DefaultFn(..) | CubeTraitItem::Other(..) => {
                false
            }
        }
    }
}

impl CubeTraitImplItem {
    pub fn from_impl_item(
        struct_ty: &Type,
        item: ImplItem,
        args: &KernelArgs,
    ) -> syn::Result<Self> {
        let res = match item {
            ImplItem::Fn(func) => {
                let is_method = has_receiver(&func.sig);
                let name = func.sig.ident.clone();
                let full_name = quote!(#struct_ty::#name).to_string();

                let mut func = KernelFn::from_sig_and_block(
                    func.attrs, func.vis, func.sig, func.block, full_name, args,
                )?;
                if is_method {
                    func.sig.name = format_ident!("__expand_{}_method", func.sig.name);
                    CubeTraitImplItem::Method(func)
                } else {
                    func.sig.name = format_ident!("__expand_{}", func.sig.name);
                    CubeTraitImplItem::Fn(func)
                }
            }
            other => CubeTraitImplItem::Other(other.to_token_stream()),
        };
        Ok(res)
    }

    pub fn func(&mut self) -> Option<&mut KernelFn> {
        match self {
            CubeTraitImplItem::Fn(func) => Some(func),
            CubeTraitImplItem::Method(_) | CubeTraitImplItem::Other(_) => None,
        }
    }

    pub fn method(&mut self) -> Option<&mut KernelFn> {
        match self {
            CubeTraitImplItem::Method(method) => Some(method),
            CubeTraitImplItem::Fn(_) | CubeTraitImplItem::Other(_) => None,
        }
    }

    pub fn other(&self) -> Option<&TokenStream> {
        match self {
            CubeTraitImplItem::Other(tokens) => Some(tokens),
            CubeTraitImplItem::Fn(_) | CubeTraitImplItem::Method(_) => None,
        }
    }

    fn is_intrinsic(&self) -> bool {
        match self {
            CubeTraitImplItem::Fn(kernel_fn) => kernel_fn.context.is_intrinsic,
            CubeTraitImplItem::Method(kernel_fn) => kernel_fn.context.is_intrinsic,
            CubeTraitImplItem::Other(_) => false,
        }
    }
}

impl CubeTrait {
    pub fn from_item_trait(item: ItemTrait, args: KernelArgs) -> syn::Result<Self> {
        let mut original_trait = item.clone();
        RemoveHelpers.visit_item_trait_mut(&mut original_trait);

        let mut attrs = item.attrs;
        attrs.retain(|attr| !attr.path().is_ident("cube"));
        attrs.retain(|attr| !attr.path().is_ident("cube"));
        let vis = item.vis;
        let unsafety = item.unsafety;
        let name = item.ident;

        let mut original_generic_names = item.generics.clone();
        StripBounds.visit_generics_mut(&mut original_generic_names);

        let mut generics = item.generics;
        StripDefault.visit_generics_mut(&mut generics);

        let items = item
            .items
            .clone()
            .into_iter()
            .map(|it| CubeTraitItem::from_trait_item(&original_trait.ident, it, &args))
            .collect::<Result<_, _>>()?;
        let mut expand_supertraits = Punctuated::new();
        if let Some(base_traits) = &args.expand_base_traits {
            for base_trait in base_traits.split("+") {
                let bound: TypeParamBound = syn::parse_str(base_trait.trim())?;
                expand_supertraits.push(bound);
            }
        }

        Ok(Self {
            attrs,
            vis,
            unsafety,
            name,
            generics,
            items,
            original_trait,
            expand_supertraits,
        })
    }
}

fn has_receiver(sig: &Signature) -> bool {
    sig.inputs.iter().any(|it| matches!(it, FnArg::Receiver(_)))
}

impl CubeTraitImpl {
    pub fn from_item_impl(mut item_impl: ItemImpl, args: &KernelArgs) -> syn::Result<Self> {
        let items = item_impl
            .items
            .iter_mut()
            .map(|item| {
                let impl_item =
                    CubeTraitImplItem::from_impl_item(&item_impl.self_ty, item.clone(), args)?;
                if impl_item.is_intrinsic() {
                    *item = parse_quote! {
                        #[allow(unused_variables)]
                        #item
                    }
                }
                Ok::<CubeTraitImplItem, syn::Error>(impl_item)
            })
            .collect::<Result<_, _>>()?;

        RemoveHelpers.visit_item_impl_mut(&mut item_impl);
        ReplaceDefines.visit_item_impl_mut(&mut item_impl);

        let struct_name = *item_impl.self_ty;
        let trait_name = item_impl.trait_.unwrap().0;

        let mut attrs = item_impl.attrs;
        attrs.retain(|attr| !attr.path().is_ident("cube"));
        let unsafety = item_impl.unsafety;

        let generics = item_impl.generics;
        let force_expand = args.force_expand.is_present();

        Ok(Self {
            unsafety,
            struct_name,
            trait_name,
            generics,
            items,
            original_items: item_impl.items,
            force_expand,
        })
    }
}
