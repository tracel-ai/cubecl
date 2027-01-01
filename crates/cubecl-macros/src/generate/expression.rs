use std::collections::HashSet;

use proc_macro2::{Literal, Span, TokenStream};
use quote::{format_ident, quote, quote_spanned};
use syn::{
    GenericArgument, Ident, Member, Pat, PatIdent, PatPath, PatStruct, PatTupleStruct, Path,
    PathArguments, parse_quote, spanned::Spanned,
};

use crate::{
    expression::{Block, Expression, MatchArm},
    operator::Operator,
    parse::kernel::is_closure_ty,
    paths::{core_type, frontend_path, frontend_type, prelude_path, prelude_type},
    scope::{ClosureScope, Context, DebugCapture},
};

macro_rules! error {
    ($span:expr, $fmt:literal $(,$args:expr)*) => {
        syn::Error::new($span, format!($fmt $(,$args)*)).into_compile_error()
    };
}

fn into_expand(tokens: TokenStream) -> TokenStream {
    let into_expand = prelude_type("IntoExpand");
    quote![#into_expand::into_expand(#tokens, scope)]
}

impl Expression {
    pub fn to_tokens(&self, context: &mut Context) -> TokenStream {
        if self.sets_own_debug_pos() {
            return self.to_tokens_inner(context);
        }
        // Branches, loops and closures run their code in another order than it is generated, or
        // more than once. A position that their code sets is not known after them.
        let (pos, count) = (context.debug_pos, context.debug_pos_count);
        context.debug_pos = None;
        let tokens = self.to_tokens_inner(context);
        context.debug_pos = if context.debug_pos_count == count {
            pos
        } else {
            None
        };
        tokens
    }

    /// Whether the expression emits an op that gets the expression's own debug position.
    fn sets_own_debug_pos(&self) -> bool {
        match self {
            Expression::Unary { operator, .. } => !matches!(operator, Operator::Deref),
            Expression::Binary { .. }
            | Expression::IndexRef { .. }
            | Expression::IndexMut { .. }
            | Expression::FunctionCall { .. }
            | Expression::MethodCall { .. } => true,
            _ => false,
        }
    }

    fn to_tokens_inner(&self, context: &mut Context) -> TokenStream {
        match self {
            // `||` and `&&` short-circuit via if/else over the left operand. A comptime left
            // operand picks the branch on the host. Otherwise pure operands fall through to the
            // eager binary path below.
            Expression::Binary {
                left,
                operator: op @ (Operator::Or | Operator::And),
                right,
                span,
                ..
            } if left.is_const() || !left.is_always_pure() || !right.is_always_pure() => {
                if let Some(tokens) = comptime_short_circuit(left, *op, right, context) {
                    return tokens;
                }
                let path = frontend_path();
                let native = frontend_type("NativeExpand");
                let mut operands = Operands::new(context);
                let left = operands.track(context, |context| into_expand(left.to_tokens(context)));
                // The right operand runs in a branch, after the op.
                context.debug_pos = None;
                let right = into_expand(right.to_tokens(context));
                operands.unknown_after = true;
                let left = then_position(
                    left,
                    operands.position(context, *span),
                    context.debug_capture,
                );
                let (then_block, else_block) = match op {
                    // `a || b`  =>  if a { true } else { b }
                    Operator::Or => (quote![#native::from_lit(scope, true)], right),
                    // `a && b`  =>  if a { b } else { false }
                    Operator::And => (right, quote![#native::from_lit(scope, false)]),
                    _ => unreachable!(),
                };
                quote! {
                    #path::branch::if_else_expr_expand(scope, #left, |scope| {#then_block})
                        .or_else(scope, |scope| {#else_block})
                }
            }
            Expression::Binary {
                left,
                operator,
                right,
                span,
                ..
            } if operator.is_assign() => {
                // The target doesn't go through `IntoExpand`: a comptime target would become a
                // temporary that takes the update and is dropped. It stays plain Rust, which no
                // compound assignment accepts, so the kernel is rejected at compile time. Only the
                // method name carries the user's span, so the error points at the assignment.
                let op = format_ident!("__expand_{}_method", operator.op_name(), span = *span);
                let mut operands = Operands::new(context);
                let left = operands.track(context, |context| left.to_tokens(context));
                let right =
                    operands.track(context, |context| into_expand(right.to_tokens(context)));
                let right = then_position(
                    right,
                    operands.position(context, *span),
                    context.debug_capture,
                );
                // The value first: it may read the target, which the call borrows mutably.
                quote! {{
                    let _value = #right;
                    #left.#op(scope, _value)
                }}
            }
            Expression::Binary {
                left,
                operator,
                right,
                span,
                ..
            } => {
                let op = format_ident!("__expand_{}_method", operator.op_name());
                let mut operands = Operands::new(context);
                let left = operands.track(context, |context| into_expand(left.to_tokens(context)));
                let right =
                    operands.track(context, |context| into_expand(right.to_tokens(context)));
                let right = then_position(
                    right,
                    operands.position(context, *span),
                    context.debug_capture,
                );
                let rhs = match operator.is_cmp() {
                    true => quote![&#right],
                    false => quote![#right],
                };
                quote! {
                    #left.#op(scope, #rhs)
                }
            }
            Expression::Unary {
                input,
                operator: Operator::Deref,
                ..
            } => {
                if matches!(**input, Expression::IndexRef { .. }) {
                    let deref = prelude_type("__expand_deref");
                    let input = input.to_tokens(context);
                    quote! {{
                        #deref(scope, #input)
                    }}
                } else {
                    let input = input.to_tokens(context);
                    quote! {
                        #input.__expand_deref_method(scope)
                    }
                }
            }
            Expression::Unary {
                input,
                operator,
                span,
                ..
            } => {
                let mut operands = Operands::new(context);
                let input = operands.track(context, |context| input.to_tokens(context));
                let op = format_ident!("__expand_{}_method", operator.op_name());
                let args = args_with_position(
                    &[],
                    Vec::new(),
                    operands.position(context, *span),
                    false,
                    context.debug_capture,
                );
                quote! {
                    #input.#op(#args)
                }
            }
            Expression::Keyword { name } => {
                quote![#name::expand(scope)]
            }
            Expression::Variable(var) => {
                if var.is_const {
                    let name = &var.name;
                    let expand_elem = frontend_type("NativeExpand");
                    quote![#expand_elem::from_lit(scope, #name)]
                } else {
                    let name = &var.name;
                    quote![#name]
                }
            }
            Expression::FieldAccess { base, field, .. } => {
                let base = base
                    .as_const(context)
                    .unwrap_or_else(|| base.to_tokens(context));
                quote![#base.#field]
            }
            Expression::Literal { value, .. } => {
                let expand_elem = frontend_type("NativeExpand");
                quote![#expand_elem::from_lit(scope, #value)]
            }
            Expression::Assignment { left, right, .. } => {
                let right = into_expand(right.to_tokens(context));

                if matches!(
                    **left,
                    Expression::IndexMut { .. } | Expression::Index { .. }
                ) {
                    let assign = prelude_type("__expand_assign");
                    let left = left.to_tokens(context);
                    quote! {{
                        let _value = #right;
                        #assign(scope, #left, _value)
                    }}
                } else {
                    let left = left.to_tokens(context);
                    quote! {{
                        let _value = #right;
                        #left.__expand_assign_method(scope, _value)
                    }}
                }
            }
            Expression::Index { expr, index, span } => {
                let mut operands = Operands::new(context);
                let expr = operands.track(context, |context| expr.to_tokens(context));
                let index =
                    operands.track(context, |context| into_expand(index.to_tokens(context)));
                let index = then_position(
                    index,
                    operands.position(context, *span),
                    context.debug_capture,
                );
                quote! {
                    #expr.__expand_index_owned_method(scope, #index)
                }
            }
            Expression::IndexRef { expr, index, span } => {
                let mut operands = Operands::new(context);
                let expr = operands.track(context, |context| expr.to_tokens(context));
                let index =
                    operands.track(context, |context| into_expand(index.to_tokens(context)));
                let index = then_position(
                    index,
                    operands.position(context, *span),
                    context.debug_capture,
                );
                quote! {
                    #expr.__expand_index_method(scope, #index)
                }
            }
            Expression::IndexMut { expr, index, span } => {
                let mut operands = Operands::new(context);
                let expr = operands.track(context, |context| expr.to_tokens(context));
                let index =
                    operands.track(context, |context| into_expand(index.to_tokens(context)));
                let index = then_position(
                    index,
                    operands.position(context, *span),
                    context.debug_capture,
                );
                quote! {
                    #expr.__expand_index_mut_method(scope, #index)
                }
            }
            // A closure parameter takes the scope first ([`expand_closure_ty`]).
            Expression::FunctionCall {
                func,
                args,
                associated_type: None,
                span,
                ..
            } if closure_variable(func).is_some() => {
                let name = closure_variable(func)
                    .expect("the match guard should have found a closure parameter");
                let mut operands = Operands::new(context);
                let arg_tokens = operands.track_args(context, args);
                let args = args_with_position(
                    args,
                    arg_tokens,
                    operands.position(context, *span),
                    false,
                    context.debug_capture,
                );
                quote_spanned! {*span=>#name(#args)}
            }
            Expression::FunctionCall {
                func,
                args,
                associated_type: None,
                span,
                ..
            } => {
                let mut operands = Operands::new(context);
                let arg_tokens = operands.track_args(context, args);
                let (generics, path) =
                    operands.track(context, |context| split_generics(func, context));
                let args = args_with_position(
                    args,
                    arg_tokens,
                    operands.position(context, *span),
                    false,
                    context.debug_capture,
                );
                quote_spanned! {*span=>#path::expand #generics(#args)}
            }
            Expression::CompilerIntrinsic { func, args } => {
                let args = map_args(args, context);
                let mut path = func.clone();
                let generics = core::mem::replace(
                    &mut path.segments.last_mut().unwrap().arguments,
                    PathArguments::None,
                );
                quote! {
                    #path::expand #generics(scope, #(#args),*)
                }
            }
            Expression::FunctionCall {
                args,
                associated_type: Some((ty_path, qself, func)),
                span,
                ..
            } => {
                let span = span.resolved_at(Span::call_site());
                let call = prelude_type("CallGuard");
                let ty_path = if let Some(qself) = qself {
                    let ty = &qself.ty;
                    quote![<#ty as #ty_path>]
                } else {
                    quote![#ty_path]
                };

                let mut operands = Operands::new(context);
                let arg_tokens = operands.track_args(context, args);
                let mut name = func.clone();
                name.ident = format_ident!("__expand_{}", name.ident);
                let args = args_with_position(
                    args,
                    arg_tokens,
                    operands.position(context, span),
                    true,
                    context.debug_capture,
                );
                quote_spanned! {span=>{let _guard = #call::new(scope); #ty_path::#name(#args)}}
            }
            Expression::MethodCall {
                receiver,
                method,
                generics,
                args,
                span,
                ..
            } => {
                let span = span.resolved_at(Span::call_site());
                let call = prelude_type("CallGuard");
                let method = format_ident!("__expand_{method}_method");
                let mut operands = Operands::new(context);
                let arg_tokens = operands.track_args(context, args);
                let receiver = operands.track(context, |context| {
                    receiver
                        .as_const(context)
                        .unwrap_or_else(|| receiver.to_tokens(context))
                });
                let args = args_with_position(
                    args,
                    arg_tokens,
                    operands.position(context, span),
                    true,
                    context.debug_capture,
                );
                quote_spanned! {span=>{let _guard = #call::new(scope); #receiver.#method #generics(#args)}}
            }
            Expression::Break {
                closure_scope,
                span,
            } => {
                let branch = frontend_type("branch");
                let ret = early_exit_valueless(context, *span, closure_scope, "Breaking");
                // Break terminates the current closure scope
                quote_spanned! {*span=>
                    #branch::break_expand(scope);
                    #ret
                }
            }
            Expression::Continue {
                closure_scope,
                span,
            } => {
                let branch = frontend_type("branch");
                let ret = early_exit_valueless(context, *span, closure_scope, "Continuing");
                // Continue terminates the current closure scope
                quote_spanned! {*span=>
                    #branch::continue_expand(scope);
                    #ret
                }
            }
            Expression::Return {
                value: Some(value),
                span,
                closure_scope,
            } => {
                let value = value.to_tokens(context);
                let branch = frontend_type("branch");
                let ret_value = quote_spanned! {*span=>
                    #branch::return_with_value_expand(scope, (#value).into())
                };

                match closure_scope {
                    ClosureScope::Function | ClosureScope::Closure => quote![return #ret_value;],
                    ClosureScope::NestedWithoutValue => quote! {
                        #ret_value;
                        return;
                    },
                    ClosureScope::NestedWithValue => syn::Error::new(
                        *span,
                        "Returning from value-returning branch is not currently supported",
                    )
                    .into_compile_error(),
                }
            }
            Expression::Return {
                value: None,
                span,
                closure_scope,
            } => {
                let branch = frontend_type("branch");
                let ret = early_exit_valueless(context, *span, closure_scope, "Returning");
                // Return terminates the current closure scope
                quote_spanned! {*span=>
                    #branch::return_expand(scope);
                    #ret
                }
            }
            Expression::Cast { from, to } => {
                let cast = prelude_type("Cast");
                let from = into_expand(from.to_tokens(context));
                let to = quote_spanned![to.span()=> <#to as #cast>];
                quote! {
                    #to::__expand_cast_from(scope, #from)
                }
            }
            Expression::ForLoop {
                range,
                unroll,
                var_name,
                var_ty,
                block,
                scope,
                likely_uniform,
            } => {
                let for_ty = frontend_type("branch");

                let range = range.to_tokens(context);
                let unroll = unroll
                    .as_ref()
                    .and_then(|it| it.as_const(context))
                    .unwrap_or(quote![false]);
                let block = context.in_fn_mut(scope, |ctx| block.to_tokens(ctx));
                let var_ty = var_ty.as_ref().map(|it| quote![: #it]);

                quote![#for_ty::for_expand_with_likely_uniform(scope, #range, #unroll, #likely_uniform, |scope, #var_name #var_ty| {#block})]
            }
            Expression::WhileLoop {
                cond,
                cond_scope,
                body,
                scope,
                likely_uniform,
            } => {
                let loop_ty = frontend_type("WhileBuilder");
                let cond = context.in_fn_mut(cond_scope, |ctx| cond.to_tokens(ctx));
                let block = context.in_fn_mut(scope, |ctx| body.to_tokens(ctx));
                quote![#loop_ty::new_with_likely_uniform(scope, #likely_uniform, |scope| #cond).with_body(scope, |scope| {#block})]
            }
            Expression::Loop {
                block,
                scope,
                likely_uniform,
            } => {
                let loop_ty = frontend_type("branch");
                let block = context.in_fn_mut(scope, |ctx| block.to_tokens(ctx));

                quote![#loop_ty::loop_expand_with_likely_uniform(scope, #likely_uniform, |scope| {#block})]
            }
            Expression::If {
                condition,
                then_block,
                else_branch,
                ..
            } if condition.is_const() => {
                let as_const = condition.as_const(context).unwrap();
                let then_block = then_block.to_tokens(context);
                let else_branch = else_branch
                    .as_ref()
                    .map(|it| it.to_tokens(context))
                    .map(|it| quote![else {#it}]);
                quote![if #as_const #then_block #else_branch]
            }
            Expression::If {
                condition,
                then_block,
                else_branch: Some(else_branch),
                likely_uniform,
            } if then_block.ret.is_some() && else_branch.needs_terminator() => {
                if let Some(tokens) = struct_if_return_tokens(
                    condition,
                    then_block,
                    else_branch,
                    *likely_uniform,
                    context,
                ) {
                    tokens
                } else {
                    let path = frontend_path();
                    let condition = into_expand(condition.to_tokens(context));
                    let then_block = then_block.to_tokens(context);
                    let else_branch = else_branch.to_tokens(context);
                    quote! {
                        #path::branch::if_else_expr_expand_with_likely_uniform(scope, #condition, #likely_uniform, |scope| {#then_block})
                            .or_else(scope, |scope| {#else_branch})
                    }
                }
            }
            Expression::If {
                condition,
                then_block,
                else_branch: Some(else_branch),
                likely_uniform,
            } => {
                let path = frontend_path();
                let condition = into_expand(condition.to_tokens(context));
                let then_block = then_block.to_tokens(context);
                let else_branch = else_branch.to_tokens(context);
                quote! {
                    #path::branch::if_else_expand(scope, #condition, #likely_uniform, |scope| {#then_block})
                        .or_else(scope, |scope| {#else_branch})
                }
            }
            Expression::If {
                condition,
                then_block,
                likely_uniform,
                ..
            } => {
                let path = frontend_path();
                let condition = into_expand(condition.to_tokens(context));
                let then_block = then_block.to_tokens(context);
                quote! {
                    #path::branch::if_expand(scope, #condition, #likely_uniform, |scope| {#then_block})
                }
            }
            Expression::Switch {
                value,
                cases,
                default,
            } => {
                let branch = frontend_type("branch");
                let switch = match default.ret.is_some() {
                    true => quote![switch_expand_expr],
                    false => quote![switch_expand],
                };
                let value = into_expand(value.to_tokens(context));
                let default = default.to_tokens(context);
                let blocks = cases
                    .iter()
                    .map(|(val, block)| {
                        let val_tokens = val
                            .as_const(context)
                            .unwrap_or_else(|| val.to_tokens(context));
                        let block = block.to_tokens(context);
                        quote![.case(scope, #val_tokens, |scope| {#block})]
                    })
                    .collect::<Vec<_>>();
                quote! {
                    #branch::#switch(scope, #value, |scope| {#default})
                        #(#blocks)*
                        .finish(scope)
                }
            }
            Expression::Path { path, qself } => {
                if let Some(qself) = qself {
                    let ty = &qself.ty;
                    quote![<#ty as #path>]
                } else {
                    quote![#path]
                }
            }
            Expression::Range {
                start,
                end,
                inclusive,
                span,
            } => {
                let start = start.as_ref().map(|start| start.to_tokens(context));
                let end = end.as_ref().map(|end| end.to_tokens(context));

                match (start, end, *inclusive) {
                    (Some(start), Some(end), false) => {
                        let range = prelude_type("RangeExpand");
                        quote! {#range::new(#start.into(), #end.into())}
                    }
                    (Some(start), None, false) => {
                        let range = prelude_type("RangeFromExpand");
                        quote! {#range::new(#start.into())}
                    }
                    (None, None, _) => {
                        let range = prelude_type("RangeFullExpand");
                        quote! {#range{}}
                    }
                    (Some(start), Some(end), true) => {
                        let range = prelude_type("RangeInclusiveExpand");
                        quote! {#range::new(#start.into(), #end.into())}
                    }
                    (None, Some(end), false) => {
                        let range = prelude_type("RangeToExpand");
                        quote! {#range::new(#end.into())}
                    }
                    (None, Some(end), true) => {
                        let range = prelude_type("RangeToInclusiveExpand");
                        quote! {#range::new(#end.into())}
                    }
                    _ => error!(*span, "Slice range not yet supported"),
                }
            }

            Expression::Array { span, elements } => {
                if let Some(constant) = self.as_const(context) {
                    constant
                } else {
                    let expand = frontend_type("NativeExpand");
                    let elements = elements.iter().map(|it| it.to_tokens(context));
                    quote_spanned![*span=>#expand::<[_; _]>::__expand_construct(scope, [#(#elements),*])]
                }
            }
            Expression::Tuple { elements, .. } => {
                if let Some(constant) = self.as_const(context) {
                    constant
                } else {
                    let elements = elements.iter().map(|it| it.to_tokens(context));
                    quote![(#(#elements,)*)]
                }
            }
            Expression::ArrayInit { init, len } => {
                let expand = frontend_type("NativeExpand");
                let init = init.to_tokens(context);

                quote![#expand::<[_; _]>::__expand_construct(scope, [#init; #len])]
            }
            Expression::VerbatimTerminated { tokens } => tokens.clone(),
            Expression::Reference { inner } => {
                if let Some(as_const) = inner.as_const(context) {
                    quote![&#as_const]
                } else if let Some(name) = closure_variable(inner) {
                    // A closure parameter has no expand form: it is borrowed as it is.
                    quote![&#name]
                } else if let Expression::FieldAccess { .. } = **inner {
                    // A field of a cube type is either an expand value, whose reference is the
                    // value itself, or a `#[cube(comptime)]` host value, which has no expand form:
                    // a plain borrow is right for both, so `&self.place.space` reads a comptime
                    // field without `comptime!(...clone())`.
                    let inner = inner.to_tokens(context);
                    quote![&#inner]
                } else {
                    let inner = inner.to_tokens(context);
                    quote![#inner.__expand_ref_method(scope)]
                }
            }
            Expression::MutReference { inner } => {
                if let Some(as_const) = inner.as_const(context) {
                    quote![&mut #as_const]
                } else if let Some(name) = closure_variable(inner) {
                    quote![&mut #name]
                } else {
                    let inner = inner.to_tokens(context);
                    quote![#inner.__expand_ref_mut_method(scope)]
                }
            }
            Expression::StructInit { path, fields } => {
                cube_struct_literal(path, init_fields(fields, context))
            }
            Expression::Closure {
                params,
                body,
                scope,
                has_early_return: false,
                span,
            } => {
                // Without knowing the closure type, we need to assume it's `FnMut`
                let body = context.in_fn_mut(scope, |ctx| body.to_tokens(ctx));
                quote_spanned! {*span=>
                    |scope, #(#params),*| {#body}
                }
            }
            Expression::Closure {
                params,
                body,
                scope,
                has_early_return: true,
                span,
            } => {
                let branch = frontend_type("branch");
                // Without knowing the closure type, we need to assume it's `FnMut`
                let body = context.in_fn_mut(scope, |ctx| body.to_tokens(ctx));
                quote_spanned! {*span=>
                    |scope, #(#params),*| #branch::setup_early_return(scope, |scope| {#body})
                }
            }
            Expression::Verbatim { tokens, .. } => tokens.clone(),
            Expression::Block(block) => block.to_tokens(context),
            Expression::Unsafe(unsafe_token, block) => {
                let block = block.to_tokens(context);
                quote![#unsafe_token { #block }]
            }
            Expression::RuntimeMatch {
                expr,
                arms,
                default,
                has_value,
            } => {
                let branch = frontend_type("branch");

                let match_ = match has_value {
                    true => quote![match_expand_expr],
                    false => quote![match_expand],
                };

                let expr = expr
                    .as_const(context)
                    .unwrap_or_else(|| expr.to_tokens(context));

                let arms = arms
                    .iter()
                    .map(|arm| arm.to_tokens(context, true, false))
                    .collect::<Vec<_>>();

                let default = default
                    .as_ref()
                    .map(|arm| arm.to_tokens(context, true, false))
                    .map(|(_, block)| quote![.default(scope, |scope, value| #block)]);

                let cases = arms
                    .iter()
                    .enumerate()
                    .map(|(i, (pat, block))| -> Option<_> {
                        let _ = variant_name(pat)?;
                        let discriminant = format_ident!("_disc_{i}");
                        let block = match inner_pat(pat) {
                            Some(inner) => {
                                quote! {{
                                    let #inner = value;
                                    #block
                                }}
                            }
                            None => block.clone(),
                        };
                        Some((discriminant, block))
                    })
                    .collect::<Option<Vec<_>>>();

                if let Some(mut cases) = cases {
                    let match_value = Ident::new("__match_value", Span::mixed_site());
                    let discriminants = arms.iter().enumerate().map(|(i, (pat, _))| {
                        let name = variant_name(pat).expect("Already checked");
                        let ident = format_ident!("_disc_{i}");
                        quote![let #ident = #match_value.discriminant_of_value(#name);]
                    });

                    // Needed so type inference can actually work
                    let (disc0, block0) = cases.remove(0);
                    let cases = cases
                        .iter()
                        .map(|(disc, block)| quote![.case(scope, #disc, |scope, value| #block)]);
                    quote! {
                        {
                            // The scrutinee may be a call, so it is expanded once.
                            let #match_value = #expr;
                            #(#discriminants)*
                            #branch::#match_(scope, #match_value, #disc0, |scope, value| #block0)
                                #(#cases)*
                                #default
                                .finish(scope)
                        }
                    }
                } else {
                    let arms = arms.iter().map(|(pat, block)| quote![#pat => #block]);

                    quote! { match #expr { #(#arms,)* } }
                }
            }
            Expression::Match {
                runtime_variants,
                expr,
                arms,
            } => {
                let is_const = self.is_const();

                let expr = expr
                    .as_const(context)
                    .unwrap_or_else(|| expr.to_tokens(context));

                let arms = arms
                    .iter()
                    .map(|arm| arm.to_tokens(context, *runtime_variants, is_const))
                    .map(|(pat, block)| quote![#pat => #block])
                    .collect::<Vec<_>>();

                quote! { match #expr { #(#arms,)* } }
            }
            Expression::RuntimeIfLet {
                expr,
                arm,
                else_branch,
            } => {
                let name = variant_name(&arm.pat);
                let if_expand = prelude_type("if_expand");
                let if_else_expand = prelude_type("if_else_expand");
                let if_else_expr_expand = prelude_type("if_else_expr_expand");
                let into_runtime = prelude_type("IntoRuntime");
                let value = Ident::new("__if_let_value", Span::mixed_site());

                if let Some(name) = name {
                    let expr = expr
                        .as_const(context)
                        .unwrap_or_else(|| expr.to_tokens(context));

                    let (pat, block) = arm.to_tokens(context, true, false);

                    // Expanded once, as in a match. Only a pattern that binds the value consumes
                    // it.
                    let (bind_value, block) = match inner_pat(&pat) {
                        Some(inner) => (
                            quote![let #value = #expr;],
                            quote! {{
                                let #inner = #value.runtime_value();
                                #block
                            }},
                        ),
                        None => (quote![let #value = &#expr;], block),
                    };

                    let expand = match else_branch {
                        Some(else_branch) if else_branch.needs_terminator() => {
                            let else_branch = else_branch.to_tokens(context);
                            quote! {
                                #if_else_expr_expand(scope, __cond, |scope| {#block}).or_else(scope, |scope| {#else_branch})
                            }
                        }
                        Some(else_branch) => {
                            let else_branch = else_branch.to_tokens(context);
                            quote! {
                                #if_else_expand(scope, __cond, false, |scope| {#block}).or_else(scope, |scope| {#else_branch});
                            }
                        }
                        None => quote![#if_expand(scope, __cond, false, |scope| {#block});],
                    };

                    quote! {{
                        #bind_value
                        let __disc = #into_runtime::__expand_runtime_method(
                            #value.discriminant_of_value(#name),
                            scope,
                        );
                        let __cond = #value.discriminant().__expand_eq_method(scope, &__disc);

                        #expand
                    }}
                } else {
                    let is_const = self.is_const();
                    let expr = expr
                        .as_const(context)
                        .unwrap_or_else(|| expr.to_tokens(context));
                    let (pat, body) = arm.to_tokens(context, true, is_const);
                    let else_branch = else_branch
                        .as_ref()
                        .map(|it| it.to_tokens(context))
                        .map(|it| quote![else #it]);
                    quote! { if let #pat = #expr #body #else_branch }
                }
            }
            Expression::IfLet {
                runtime_variants,
                expr,
                arm,
                else_branch,
            } => {
                let is_const = self.is_const();
                let expr = expr
                    .as_const(context)
                    .unwrap_or_else(|| expr.to_tokens(context));
                let (pat, body) = arm.to_tokens(context, *runtime_variants, is_const);
                let else_branch = else_branch
                    .as_ref()
                    .map(|it| it.to_tokens(context))
                    .map(|it| quote![else #it]);
                quote! { if let #pat = #expr #body #else_branch }
            }
            Expression::Comment { content } => {
                let frontend_path = frontend_path();
                quote![#frontend_path::cube_comment::expand(scope, #content)]
            }
            Expression::PanickingMacro { ident, tokens } => {
                quote![#ident!(#tokens)]
            }
            Expression::Terminate {
                closure_scope,
                span,
            } => {
                let ret = early_exit_valueless(context, *span, closure_scope, "Terminating");
                // Terminate ends the current scope
                quote_spanned! {*span=>
                    cubecl::frontend::branch::terminate_expand(scope);
                    #ret
                }
            }
            Expression::AssertConstant { inner } => inner.to_tokens(context),
            Expression::ExpressionMacro { ident, args } => {
                let prelude = prelude_path();
                let expand = format_ident!("__expand_{}", ident);
                let args = args
                    .iter()
                    .map(|expr| expr.to_tokens(context))
                    .enumerate()
                    .map(|(i, arg)| {
                        let name = format_ident!("_{i}");
                        quote![let #name = #arg;]
                    });
                let arg_uses = (0..args.len()).map(|i| format_ident!("_{i}"));
                quote! {
                    {
                        #(
                            #args
                        )*
                        #prelude::#expand!(scope, #(#arg_uses),*)
                    }
                }
            }
            Expression::Asm(asm) => asm.to_tokens(context),
            Expression::RawMacro { path, args } => {
                quote! {#path!(scope, #args)}
            }
            Expression::ReadPlace { inner } => {
                let helper = prelude_type("PlaceHelper");
                let inner = inner.to_tokens(context);
                quote! {
                    #helper(#inner).__expand_read_place(scope)
                }
            }
        }
    }
}

/// Return for ops that cannot produce values, returns an error if a value is required
fn early_exit_valueless(
    context: &Context,
    span: Span,
    closure_scope: &ClosureScope,
    op: &str,
) -> TokenStream {
    match closure_scope {
        ClosureScope::Function if context.return_type != parse_quote![()] => syn::Error::new(
            span,
            format!(
                "{op} at the top level of a value-returning function is currently not supported"
            ),
        )
        .into_compile_error(),
        // Closure type is inferred so just try to return a no-value and accept the worsened error message.
        // There's no good to actually check if it has a return value.
        ClosureScope::Closure | ClosureScope::Function | ClosureScope::NestedWithoutValue => {
            quote![return;]
        }
        ClosureScope::NestedWithValue => syn::Error::new(
            span,
            format!("{op} in a value-returning branch is not currently supported"),
        )
        .into_compile_error(),
    }
}

impl MatchArm {
    pub fn to_tokens(
        &self,
        context: &mut Context,
        runtime_variants: bool,
        is_const: bool,
    ) -> (Pat, TokenStream) {
        let mut pat = self.pat.clone();

        // If using runtime variants, we need to replace the variant Name with
        // NameExpand.
        if runtime_variants {
            Self::expand_pat(&mut pat);
        }

        let expr = if is_const {
            self.expr.as_const(context).unwrap()
        } else {
            self.expr.to_tokens(context)
        };

        (pat, expr)
    }

    fn expand_pat(pat: &mut Pat) {
        match pat {
            Pat::Ident(ident) if ident.ident == "None" => {
                *pat = Pat::Path(parse_quote![OptionExpand::None]);
            }
            Pat::Ident(PatIdent {
                subpat: Some((_, pat)),
                ..
            }) => {
                Self::expand_pat(pat);
            }
            // Match simple ident like x in Enum::Variant(x).
            // Useful for recursive call.
            Pat::Ident(_) => {}
            // Match path::Enum::Ident
            Pat::Path(pat) => {
                let mut path = pat.path.clone();
                append_expand_to_enum_name(&mut path);
                pat.path = path;
            }
            // Match path::Enum::Variant {a, b, c}
            Pat::Struct(pat) => {
                let mut path = pat.path.clone();
                append_expand_to_enum_name(&mut path);
                pat.path = path;
            }
            // Match path::Enum::Variant(a, b, c)
            Pat::TupleStruct(pat) => {
                let mut path = pat.path.clone();
                append_expand_to_enum_name(&mut path);
                pat.path = path;
            }
            // Match Pat1 | Pat2 | ...
            Pat::Or(pat) => {
                pat.cases.iter_mut().for_each(Self::expand_pat);
            }
            // Match (Pat1, Pat2, ...)
            Pat::Tuple(pat) => {
                pat.elems.iter_mut().for_each(Self::expand_pat);
            }
            // Match the underscore pattern _
            Pat::Wild(_) => {}
            _ => {
                panic!("unsupported pattern in match for {pat:?}");
                // NOTE: From the documentation https://docs.rs/syn/latest/syn/enum.Pat.html
                //       I don't think we should support any other patterns.
                //       Users can always use a big if, else if, else pattern
                // instead.       Currently, the goal is to
                // support CubeType enums.
            }
        }
    }
}

// Replace something like `some_path::Enum::Variant` with
// `some_path::EnumExpand::Variant`.
fn append_expand_to_enum_name(path: &mut Path) {
    if path.segments.len() >= 2 {
        let segment = path.segments.get_mut(path.segments.len() - 2).unwrap(); // Safe because of the if
        segment.ident = Ident::new(&format!("{}Expand", segment.ident), Span::call_site());
    } else if path.is_ident("Some") || path.is_ident("None") {
        // Insert CubeOption for prelude use of `Some` and `None`
        *path = parse_quote!(OptionExpand::#path);
    } else {
        panic!("Found single path {path:?}");
    }
}

impl Block {
    pub fn to_tokens(&self, context: &mut Context) -> TokenStream {
        // A block is the body of a branch, a loop or a closure: its start position is not known.
        context.debug_pos = None;
        let inner = self.statements_to_tokens(context);
        let ret = if let Some(ret) = self.ret.as_ref() {
            let position = debug_position(context, self.ret_span);
            let as_const = ret.as_const(context);
            let ret = if let Some(as_const) = as_const {
                quote![#as_const]
            } else {
                ret.to_tokens(context)
            };
            quote![#position #ret]
        } else {
            quote![()]
        };
        quote! {{
                #(#inner)*
                #ret
        }}
    }

    pub fn to_tokens_runtime_return(&self, context: &mut Context) -> TokenStream {
        // A block is the body of a branch, a loop or a closure: its start position is not known.
        context.debug_pos = None;
        let inner = self.statements_to_tokens(context);
        let ret = if let Some(ret) = self.ret.as_ref() {
            let position = debug_position(context, self.ret_span);
            let ret = if let Expression::PanickingMacro { .. } = &**ret {
                ret.to_tokens(context)
            } else if context.has_early_return {
                let tokens = into_expand(ret.to_tokens(context));
                let branch = frontend_type("branch");
                quote! {#branch::return_with_value_expand(scope, #tokens)}
            } else {
                into_expand(ret.to_tokens(context))
            };
            quote![#position #ret]
        } else {
            quote![]
        };
        quote! {
            {
                #(#inner)*
                #ret
            }
        }
    }

    /// The tokens of each statement, each after the debug position of its statement.
    fn statements_to_tokens(&self, context: &mut Context) -> Vec<TokenStream> {
        self.inner
            .iter()
            .map(|statement| {
                let position = debug_position(context, statement.span());
                let tokens = statement.to_tokens(context);
                quote![#position #tokens]
            })
            .collect()
    }
}

fn split_generics(path: &Expression, context: &mut Context) -> (PathArguments, TokenStream) {
    let mut path = match path {
        Expression::Path { path, .. } => path.clone(),
        _ => return (PathArguments::None, path.to_tokens(context)),
    };
    let generics = if let Some(last) = path.segments.last_mut() {
        core::mem::replace(&mut last.arguments, PathArguments::None)
    } else {
        PathArguments::None
    };
    (generics, quote![#path])
}

fn map_args(args: &[Expression], context: &mut Context) -> Vec<TokenStream> {
    args.iter().map(|value| map_arg(value, context)).collect()
}

fn map_arg(value: &Expression, context: &mut Context) -> TokenStream {
    let tokens = value
        .as_const(context)
        .unwrap_or_else(|| value.to_tokens(context));
    if is_closure(value) {
        tokens
    } else {
        quote_spanned![tokens.span()=> (#tokens).into()]
    }
}

fn is_closure(expr: &Expression) -> bool {
    match expr {
        Expression::Reference { inner } | Expression::MutReference { inner } => is_closure(inner),
        Expression::Closure { .. } => true,
        _ => closure_variable(expr).is_some(),
    }
}

/// The name of the closure parameter `expr` reads, if it reads one.
fn closure_variable(expr: &Expression) -> Option<&Ident> {
    match expr {
        Expression::Variable(var) if var.ty.as_ref().is_some_and(is_closure_ty) => Some(&var.name),
        _ => None,
    }
}

/// Both arms build the same struct. Lower to field assigns so the struct does
/// not need `RuntimeAssign` (`CubeTypeMut`).
fn struct_if_return_tokens(
    condition: &Expression,
    then_block: &Block,
    else_branch: &Expression,
    likely_uniform: bool,
    context: &mut Context,
) -> Option<TokenStream> {
    let (then_path, then_fields) = match then_block.ret.as_deref() {
        Some(Expression::StructInit { path, fields }) => (path, fields),
        _ => return None,
    };
    let (else_path, else_fields, else_block) = match else_branch {
        Expression::StructInit { path, fields } => (path, fields, None),
        Expression::Block(block) => match block.ret.as_deref() {
            Some(Expression::StructInit { path, fields }) => (path, fields, Some(block)),
            _ => return None,
        },
        _ => return None,
    };
    if then_path != else_path || then_fields.len() != else_fields.len() {
        return None;
    }
    if path_has_fn_generics(then_path) {
        return None;
    }
    let then_members: HashSet<_> = then_fields.iter().map(|(member, _)| member).collect();
    let else_members: HashSet<_> = else_fields.iter().map(|(member, _)| member).collect();
    if then_members != else_members {
        return None;
    }

    let frontend = frontend_path();
    let condition = into_expand(condition.to_tokens(context));
    let then_stmts = then_block.statements_to_tokens(context);
    let then_struct = Expression::StructInit {
        path: then_path.clone(),
        fields: then_fields.clone(),
    }
    .to_tokens(context);
    let else_stmts = else_block
        .map(|block| block.statements_to_tokens(context))
        .unwrap_or_default();
    let else_struct = Expression::StructInit {
        path: else_path.clone(),
        fields: else_fields.clone(),
    }
    .to_tokens(context);

    let members: Vec<_> = then_fields.iter().map(|(member, _)| member).collect();
    let slot_fields = members.iter().map(|member| {
        quote! {
            #member: (&&#frontend::branch::StructField::of(&witness.#member)).slot(scope, &witness.#member)
        }
    });
    let slot_struct = cube_struct_literal(then_path, slot_fields);
    let assign_fields = members.iter().map(|member| {
        quote! {
            (&&#frontend::branch::StructField::of(&val.#member)).assign(scope, &mut out.#member, val.#member);
        }
    });
    let assign = quote! { |out, val, scope| { #(#assign_fields)* } };

    Some(quote! {{
        use #frontend::branch::{ComptimeStructField as _, RuntimeStructField as _};
        #frontend::branch::if_else_struct_lit_expand(
            scope,
            #condition,
            #likely_uniform,
            |scope| {
                #(#then_stmts)*
                #then_struct
            },
            |witness, scope| #slot_struct,
            #assign,
        )
        .or_else(
            scope,
            |scope| {
                #(#else_stmts)*
                #else_struct
            },
            #assign,
        )
    }})
}

fn path_has_fn_generics(path: &Path) -> bool {
    matches!(
        path.segments.last().map(|segment| &segment.arguments),
        Some(PathArguments::Parenthesized(_))
    )
}

fn cube_struct_literal(path: &Path, fields: impl Iterator<Item = TokenStream>) -> TokenStream {
    let cube_type = prelude_type("CubeType");
    let path_last = path.segments.last().unwrap();
    let turbofish = &path_last.arguments;

    let generics = match turbofish {
        PathArguments::None => None,
        PathArguments::AngleBracketed(params) => {
            let params = params.args.iter().map(|p| match p {
                GenericArgument::Type(syn::Type::Path(ty)) => {
                    if let Some(segment) = ty.path.segments.last() {
                        GenericArgument::Type(syn::Type::Path(syn::TypePath {
                            qself: ty.qself.clone(),
                            path: syn::Path::from(segment.clone()),
                            attrs: Default::default(),
                        }))
                    } else {
                        p.clone()
                    }
                }
                _ => p.clone(),
            });
            Some(quote![<#(#params),*>])
        }
        args => {
            return error!(
                args.span(),
                "Fn generics not supported when constructing runtime structs"
            );
        }
    };

    let mut path_simplified = path.clone();
    if let PathArguments::AngleBracketed(params) =
        &mut path_simplified.segments.last_mut().unwrap().arguments
    {
        params.args.iter_mut().for_each(|p| {
            if let GenericArgument::Type(syn::Type::Path(ty)) = p {
                ty.path = syn::Path::from(ty.path.segments.last().unwrap().clone());
            }
        });
    }

    let fields: Vec<_> = fields.collect();
    quote! {
        {
            type _Ty #generics = <#path_simplified as #cube_type>::ExpandType;
            _Ty #turbofish { #(#fields),* }
        }
    }
}

fn init_fields<'a>(
    fields: &'a [(Member, Expression)],
    context: &'a mut Context,
) -> impl Iterator<Item = TokenStream> + 'a {
    fields.iter().map(|(pat, it)| {
        let it = if let Some(as_const) = it.as_const(context) {
            let it = quote_spanned![as_const.span()=> #as_const];
            return quote! {
                #pat: {
                    #it.into()
                }
            };
        } else {
            it.to_tokens(context)
        };
        quote! {
            #pat: {
                #it
            }
        }
    })
}

/// The line and column of `span`, or `None` outside of a procedural macro.
fn span_pos(span: Span) -> Option<(usize, usize)> {
    proc_macro::is_available().then(|| {
        let span = span.unwrap();
        (span.line(), span.column())
    })
}

/// A call that moves the debug position to `span`. `None` when debug symbols are off, or when
/// the generated code is already at that position.
fn debug_pos_call(context: &mut Context, span: Span) -> Option<TokenStream> {
    if !context.debug_capture.is_enabled() {
        return None;
    }
    let pos = span_pos(span);
    if pos.is_some() && pos == context.debug_pos {
        return None;
    }
    context.debug_pos = pos;
    context.debug_pos_count += 1;
    let debug_pos = frontend_type("debug_pos_expand");
    // `scope` keeps the span of the macro: tokens of a `macro_rules!` body have another hygiene.
    let scope = quote![scope];
    let call = if let Some((line, column)) = pos {
        let line = Literal::usize_unsuffixed(line);
        let column = Literal::usize_unsuffixed(column);
        quote![#debug_pos(#scope, #line, #column)]
    } else {
        quote_spanned! {span=> #debug_pos(#scope, line!(), column!())}
    };
    Some(call)
}

/// Moves the debug position to the statement at `span`. Ops that no expression of the statement
/// emits, for example the copy of a `let mut`, get this position.
fn debug_position(context: &mut Context, span: Option<Span>) -> TokenStream {
    let capture = context.debug_capture;
    span.and_then(|span| debug_pos_call(context, span))
        .map(|call| capture.gate_stmt(quote![#call;]))
        .unwrap_or_default()
}

/// `left && right` or `left || right` over a comptime `left`, as a host `if` that emits no op and no
/// branch: `if left { right } else { false }` and `if left { true } else { right }`. The value is
/// comptime when `right` is. `None` when `left` has no host value, as for a compiler intrinsic.
fn comptime_short_circuit(
    left: &Expression,
    op: Operator,
    right: &Expression,
    context: &mut Context,
) -> Option<TokenStream> {
    if !left.is_const() {
        return None;
    }
    let left = left.as_const(context)?;
    let native = frontend_type("NativeExpand");
    // The right operand runs only on one side of the host `if`.
    let (pos, count) = (context.debug_pos, context.debug_pos_count);
    let right = into_expand(right.to_tokens(context));
    context.debug_pos = if context.debug_pos_count == count {
        pos
    } else {
        None
    };
    let tokens = match op {
        Operator::Or => quote![if #left { #native::from_lit(scope, true) } else { #right }],
        _ => quote![if #left { #right } else { #native::from_lit(scope, false) }],
    };
    Some(tokens)
}

/// The debug position of the operands of one expression.
///
/// The expression's op gets its position after the operands run, so ops of an operand never
/// leave their position on it, and no position must be restored. The call goes in the last
/// argument that runs before the op. The macro generates the operands in another order than
/// they run, so the position after them is known only when at most one operand sets one.
struct Operands {
    start: Option<(usize, usize)>,
    changed: usize,
    last: Option<(usize, usize)>,
    /// An operand, for example a closure, can set positions after the op.
    unknown_after: bool,
}

impl Operands {
    fn new(context: &Context) -> Self {
        Self {
            start: context.debug_pos,
            changed: 0,
            last: None,
            unknown_after: false,
        }
    }

    /// Generates one operand. It can run before or after the other operands, so it starts at a
    /// known position only while no other operand sets one.
    fn track<T>(&mut self, context: &mut Context, operand: impl FnOnce(&mut Context) -> T) -> T {
        context.debug_pos = if self.changed == 0 { self.start } else { None };
        let (pos, count) = (context.debug_pos, context.debug_pos_count);
        let tokens = operand(context);
        if context.debug_pos_count != count || context.debug_pos != pos {
            self.changed += 1;
            self.last = context.debug_pos;
            self.unknown_after |= context.debug_pos.is_none();
        }
        tokens
    }

    /// Generates the arguments of a call. A closure runs inside the call, after the op's position.
    fn track_args(&mut self, context: &mut Context, args: &[Expression]) -> Vec<TokenStream> {
        args.iter()
            .map(|arg| self.track(context, |context| map_arg(arg, context)))
            .collect()
    }

    /// The call that moves the debug position to `span` after the operands, if one is needed.
    fn position(self, context: &mut Context, span: Span) -> Option<TokenStream> {
        context.debug_pos = match self.changed {
            0 => self.start,
            1 => self.last,
            _ => None,
        };
        let call = debug_pos_call(context, span);
        if self.unknown_after {
            context.debug_pos = None;
        }
        call
    }
}

/// `arg`, an argument that runs last before the op, with the `position` call after it.
fn then_position(
    arg: TokenStream,
    position: Option<TokenStream>,
    capture: DebugCapture,
) -> TokenStream {
    let Some(position) = position else {
        return arg;
    };
    let private = core_type("__private");
    // A tuple keeps the temporaries of `arg` until the end of the statement.
    match capture {
        DebugCapture::Profile => quote![#private::__cube_debug_then_pos!(#arg; #position)],
        DebugCapture::Always => quote![(#arg, #position).0],
        DebugCapture::None => arg,
    }
}

/// The arguments of a call, `scope` first, with `position` after the last one that is not a
/// closure. Creating a closure emits no op, and a closure in a `let` would lose its signature.
fn args_with_position(
    args: &[Expression],
    mut tokens: Vec<TokenStream>,
    position: Option<TokenStream>,
    with_call_start: bool,
    capture: DebugCapture,
) -> TokenStream {
    let scope = match with_call_start {
        true => quote![{
            scope.start_call_args();
            scope
        }],
        false => quote![scope],
    };
    let Some(position) = position else {
        return quote![#scope, #(#tokens),*];
    };
    let Some(last) = args.iter().rposition(|arg| !is_closure(arg)) else {
        let pos_stmt = capture.gate_stmt(quote![#position;]);
        return quote![{ #pos_stmt #scope }, #(#tokens),*];
    };
    tokens[last] = then_position(core::mem::take(&mut tokens[last]), Some(position), capture);
    quote![#scope, #(#tokens),*]
}

fn variant_name(pat: &Pat) -> Option<String> {
    match pat {
        Pat::Ident(pat) => Some(pat.ident.to_string()),
        Pat::Paren(pat) => variant_name(&pat.pat),
        Pat::Path(PatPath { path, .. })
        | Pat::Struct(PatStruct { path, .. })
        | Pat::TupleStruct(PatTupleStruct { path, .. }) => {
            path.segments.last().map(|it| it.ident.to_string())
        }
        _ => None,
    }
}

pub(crate) fn inner_pat(pat: &Pat) -> Option<Pat> {
    match pat {
        Pat::Ident(_) => None,
        Pat::Paren(pat) => inner_pat(&pat.pat),
        Pat::Path(PatPath { .. }) => None,
        Pat::TupleStruct(pat) => pat.elems.first().cloned(),
        _ => None,
    }
}
