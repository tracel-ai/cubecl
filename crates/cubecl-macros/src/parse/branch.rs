use inflections::case::is_pascal_case;
use quote::quote;
use syn::{
    Expr, ExprForLoop, ExprIf, ExprLoop, ExprMatch, ExprWhile, Ident, Pat, parse_quote,
    spanned::Spanned,
};

use crate::{
    expression::{Block, Expression, MatchArm},
    parse::{
        expression::{add_variables_from_pat, is_runtime_compatible_variant, unwrap_noop},
        helpers::{is_comptime_attr, is_likely_uniform_attr},
    },
    scope::{ClosureScope, Context},
    statement::Statement,
};

use super::{helpers::Unroll, statement::parse_pat};

pub fn expand_for_loop(
    mut for_loop: ExprForLoop,
    context: &mut Context,
) -> syn::Result<Expression> {
    let span = for_loop.span();
    let unroll = Unroll::from_attributes(&for_loop.attrs, context)?;
    let likely_uniform = for_loop.attrs.iter().any(is_likely_uniform_attr);
    let var = parse_pat(*for_loop.pat)?;
    let is_mut_owned = !var.is_ref && var.mutability.is_some();

    if let Some(Unroll {
        always_true: true, ..
    }) = unroll
        && var.ident != "_"
    {
        let var_name = &var.ident;
        for_loop.body.stmts.insert(
            0,
            parse_quote![let #var_name = #var_name.into_lit_unchecked().comptime();],
        );
    };

    let unroll = unroll.map(|it| it.value);
    let right = Expression::from_expr_value(*for_loop.expr.clone(), context)
        .map_err(|_| syn::Error::new(span, "Unsupported for loop expression"))?;

    if right.is_const() && !matches!(right, Expression::Range { .. }) {
        return expand_for_in_loop(var.ident, right, for_loop.body, context);
    }

    let (block, scope) = context.in_scope(|context| {
        context.push_variable(var.ident.clone(), var.ty.clone(), false, is_mut_owned);
        let mut body = for_loop.body;
        if is_mut_owned {
            let var = &var.ident;
            body.stmts.insert(0, parse_quote![let mut #var = #var;]);
        }
        context.in_closure_scope(ClosureScope::NestedWithoutValue, |context| {
            Block::from_block(body, context)
        })
    })?;

    Ok(Expression::ForLoop {
        range: Box::new(right),
        unroll: unroll.map(Box::new),
        var_name: var.ident,
        var_ty: var.ty,
        block,
        scope,
        likely_uniform,
    })
}

fn expand_for_in_loop(
    var_name: Ident,
    right: Expression,
    block: syn::Block,
    context: &mut Context,
) -> syn::Result<Expression> {
    let statements = block
        .stmts
        .into_iter()
        .map(|stmt| Statement::from_stmt(stmt, context))
        .collect::<Result<Vec<_>, _>>()?;

    let right = right.to_tokens(context);
    let statements = statements.into_iter().map(|it| it.to_tokens(context));
    let for_loop = Expression::VerbatimTerminated {
        tokens: quote! {
            for #var_name in #right {
                #(#statements)*
            }
        },
    };
    Ok(for_loop)
}

pub fn expand_while_loop(while_loop: ExprWhile, context: &mut Context) -> syn::Result<Expression> {
    let likely_uniform = while_loop.attrs.iter().any(is_likely_uniform_attr);
    let (cond, cond_scope) =
        context.in_scope(|ctx| Expression::from_expr_value(*while_loop.cond, ctx))?;
    let (body, scope) = context.in_scope(|ctx| {
        ctx.in_closure_scope(ClosureScope::NestedWithoutValue, |ctx| {
            Block::from_block(while_loop.body, ctx)
        })
    })?;
    Ok(Expression::WhileLoop {
        cond: Box::new(cond),
        cond_scope,
        body,
        scope,
        likely_uniform,
    })
}

pub fn expand_loop(loop_expr: ExprLoop, context: &mut Context) -> syn::Result<Expression> {
    let likely_uniform = loop_expr.attrs.iter().any(is_likely_uniform_attr);
    let (block, scope) = context.in_scope(|ctx| {
        ctx.in_closure_scope(ClosureScope::NestedWithoutValue, |ctx| {
            Block::from_block(loop_expr.body, ctx)
        })
    })?;
    Ok(Expression::Loop {
        block,
        scope,
        likely_uniform,
    })
}

pub fn expand_if(if_expr: ExprIf, context: &mut Context) -> syn::Result<Expression> {
    let span = if_expr.span();
    let likely_uniform = if_expr.attrs.iter().any(is_likely_uniform_attr);
    let condition = Expression::from_branch_selector_value(*if_expr.cond, context)
        .map_err(|_| syn::Error::new(span, "Unsupported if condition"))?;

    let compute_branches = |context: &mut Context, closure_scope: ClosureScope| -> syn::Result<_> {
        let (then_block, _) = context.in_scope(|ctx| {
            ctx.in_closure_scope(closure_scope, |ctx| {
                Block::from_block(if_expr.then_branch.clone(), ctx)
            })
        })?;
        let else_branch = if let Some((_, else_branch)) = if_expr.else_branch.clone() {
            let (expr, _) = context.in_scope(|ctx| {
                ctx.in_closure_scope(closure_scope, |ctx| {
                    Expression::from_expr(*else_branch, ctx)
                })
            })?;
            Some(Box::new(expr))
        } else {
            None
        };
        Ok((then_block, else_branch))
    };

    let closure_scope = match condition.is_const() {
        true => context.current_closure_scope(),
        false => ClosureScope::NestedWithoutValue,
    };

    let (then_block, else_branch) = compute_branches(context, closure_scope)?;

    let has_result =
        then_block.ret.is_some() && else_branch.as_ref().is_some_and(|it| it.needs_terminator());

    // Need to compute to figure out if we have a result - if we do, recompute with the new closure scope
    let (then_block, else_branch) = match has_result {
        true => compute_branches(context, ClosureScope::NestedWithValue)?,
        false => (then_block, else_branch),
    };

    Ok(Expression::If {
        condition: Box::new(condition),
        then_block,
        else_branch,
        likely_uniform,
    })
}

pub fn expand_if_let(if_expr: ExprIf, context: &mut Context) -> syn::Result<Expression> {
    let is_comptime = if_expr.attrs.iter().any(is_comptime_attr);

    let Expr::Let(let_expr) = unwrap_noop(*if_expr.cond.clone()) else {
        unreachable!()
    };

    let expr = Expression::from_expr_value(*let_expr.expr.clone(), context)?;
    let runtime_variants = !expr.is_const();

    let runtime_branch =
        is_runtime_compatible_variant(&let_expr.pat) && !expr.is_const() && !is_comptime;

    let compute_branches = |context: &mut Context, closure_scope: ClosureScope| -> syn::Result<_> {
        let (then_block, _) = context.in_scope(|ctx| {
            if !expr.is_const() {
                add_variables_from_pat(&let_expr.pat, ctx);
            }
            ctx.in_closure_scope(closure_scope, |ctx| {
                Block::from_block(if_expr.then_branch.clone(), ctx)
            })
        })?;

        let else_branch = if let Some((_, else_branch)) = if_expr.else_branch.clone() {
            let (expr, _) = context.in_scope(|ctx| {
                ctx.in_closure_scope(closure_scope, |ctx| {
                    Expression::from_expr(*else_branch, ctx)
                })
            })?;
            Some(Box::new(expr))
        } else {
            None
        };
        Ok((then_block, else_branch))
    };

    let closure_scope = match runtime_branch {
        true => ClosureScope::NestedWithoutValue,
        false => context.current_closure_scope(),
    };

    let (then_block, else_branch) = compute_branches(context, closure_scope)?;

    let has_result =
        then_block.ret.is_some() && else_branch.as_ref().is_some_and(|it| it.needs_terminator());

    // Need to compute to figure out if we have a result - if we do, recompute with the new closure scope
    let (then_block, else_branch) = match has_result && runtime_branch {
        true => compute_branches(context, ClosureScope::NestedWithValue)?,
        false => (then_block, else_branch),
    };

    let arm = MatchArm {
        pat: *let_expr.pat,
        expr: Box::new(Expression::Block(then_block)),
    };

    if runtime_branch {
        Ok(Expression::RuntimeIfLet {
            expr: Box::new(expr),
            arm,
            else_branch,
        })
    } else {
        Ok(Expression::IfLet {
            runtime_variants,
            expr: Box::new(expr),
            arm,
            else_branch,
        })
    }
}

pub fn numeric_match(mat: ExprMatch, context: &mut Context) -> Option<Expression> {
    fn parse_pat(pat: Pat) -> Option<Vec<Expression>> {
        match pat {
            Pat::Lit(lit) => Some(vec![Expression::Literal { value: lit.lit }]),
            Pat::Or(or) => {
                let pats = or
                    .cases
                    .into_iter()
                    .map(parse_pat)
                    .collect::<Option<Vec<_>>>()?;
                Some(pats.into_iter().flatten().collect())
            }
            Pat::Wild(_) => Some(vec![]),
            Pat::Path(pat)
                if !is_pascal_case(&pat.path.segments.last().unwrap().ident.to_string()) =>
            {
                Some(vec![Expression::Path {
                    path: pat.path,
                    qself: pat.qself,
                }])
            }
            Pat::Ident(pat) if !is_pascal_case(&pat.ident.to_string()) => {
                Some(vec![Expression::Path {
                    path: syn::Path::from(pat.ident),
                    qself: None,
                }])
            }
            _ => None,
        }
    }

    fn parse_body(expr: Expr, context: &mut Context) -> Option<Block> {
        context.in_closure_scope(ClosureScope::NestedWithoutValue, |context| match expr {
            Expr::Block(block) => Block::from_block(block.block, context).ok(),
            expr => {
                let ret_span = Some(expr.span());
                let expr = Expression::from_expr(expr, context).ok()?;
                Some(Block {
                    ret: Some(Box::new(expr)),
                    inner: vec![],
                    ret_span,
                })
            }
        })
    }

    let value = Box::new(Expression::from_expr_value(*mat.expr, context).ok()?);

    let arms = mat
        .arms
        .into_iter()
        .map(|arm| (!matches!(arm.pat, Pat::Guard(..))).then_some(arm))
        .collect::<Option<Vec<_>>>()?;

    let mut switch_arms = Vec::new();
    let mut default = None;

    for arm in arms {
        let pat = parse_pat(arm.pat)?;
        if pat.is_empty() {
            default = Some(arm.body)
        } else {
            switch_arms.extend(pat.into_iter().map(|lit| (lit, arm.body.clone())));
        }
    }

    let default = parse_body(*default?, context)?;

    let cases = switch_arms
        .into_iter()
        .map(|(lit, body)| Some((lit, parse_body(*body, context)?)))
        .collect::<Option<Vec<_>>>()?;

    Some(Expression::Switch {
        value,
        cases,
        default,
    })
}

impl Block {
    pub fn from_block(block: syn::Block, context: &mut Context) -> syn::Result<Self> {
        let mut statements = block
            .stmts
            .into_iter()
            .map(|stmt| Statement::from_stmt(stmt, context))
            .collect::<Result<Vec<_>, _>>()?;
        // Pop implicit return if it exists so we can assign it as the block output
        let (ret, ret_span) = match statements.pop() {
            Some(Statement::Expression {
                expression,
                terminated: false,
                span,
            }) if expression.needs_terminator() => (Some(expression), span),
            Some(stmt) => {
                statements.push(stmt);
                (None, None)
            }
            _ => (None, None),
        };
        Ok(Self {
            inner: statements,
            ret,
            ret_span,
        })
    }
}
