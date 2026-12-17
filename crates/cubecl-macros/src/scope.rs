use std::{
    mem::replace,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
};

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Ident, Type, parse_quote};

use crate::{parse::signature::KernelParam, paths::core_type};

pub const KEYWORDS: [&str; 31] = [
    "ABSOLUTE_POS",
    "ABSOLUTE_POS_X",
    "ABSOLUTE_POS_Y",
    "ABSOLUTE_POS_Z",
    "UNIT_POS",
    "UNIT_POS_X",
    "UNIT_POS_Y",
    "UNIT_POS_Z",
    "CUBE_POS",
    "CUBE_POS_X",
    "CUBE_POS_Y",
    "CUBE_POS_Z",
    "CUBE_DIM",
    "CUBE_DIM_X",
    "CUBE_DIM_Y",
    "CUBE_DIM_Z",
    "CUBE_COUNT",
    "CUBE_COUNT_X",
    "CUBE_COUNT_Y",
    "CUBE_COUNT_Z",
    "PLANE_DIM",
    "PLANE_POS",
    "UNIT_POS_PLANE",
    "CUBE_CLUSTER_DIM",
    "CUBE_CLUSTER_DIM_X",
    "CUBE_CLUSTER_DIM_Y",
    "CUBE_CLUSTER_DIM_Z",
    "CUBE_POS_CLUSTER",
    "CUBE_POS_CLUSTER_X",
    "CUBE_POS_CLUSTER_Y",
    "CUBE_POS_CLUSTER_Z",
];

pub type Scope = usize;
type ManagedScope = Vec<ManagedVar>;

#[derive(Clone, Copy, Debug)]
pub enum ClosureScope {
    Function,
    Closure,
    NestedWithoutValue,
    NestedWithValue,
}

/// How a `#[cube]` expansion emits source locations and local variable debug names.
///
/// [`DebugCapture::Profile`] follows `cubecl-core`'s `DEBUG` profile flag, so plain `#[cube]`
/// helpers omit debug hooks when `cubecl-core` is built with `debug = false`, even when called
/// from a `#[cube(debug_symbols)]` kernel, unless `CUBECL_DEBUG=1` is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugCapture {
    /// Emit no debug hooks (`#[cube(no_debug_symbols)]`).
    None,
    /// Emit debug hooks gated on `cubecl-core`'s `DEBUG` profile flag (`#[cube]`).
    Profile,
    /// Emit debug hooks unconditionally, even in release builds (`#[cube(debug_symbols)]` or
    /// `CUBECL_DEBUG=1`).
    Always,
}

impl DebugCapture {
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Wraps `stmt` according to the capture policy: omitted for [`Self::None`], gated behind
    /// `cubecl-core`'s profile macro for [`Self::Profile`], and emitted verbatim for
    /// [`Self::Always`].
    pub fn gate_stmt(self, stmt: TokenStream) -> TokenStream {
        let private = core_type("__private");
        match self {
            Self::Profile => quote![#private::__cube_debug_stmt! { #stmt }],
            Self::Always => stmt,
            Self::None => TokenStream::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Context {
    pub return_type: Type,
    scopes: Vec<ManagedScope>,
    closure_scopes: Vec<ClosureScope>,
    level: usize,
    mut_scope_idx: usize,
    pub debug_capture: DebugCapture,
    pub is_intrinsic: bool,
    /// The debug position (line and column) that the generated code has set at this point, in the
    /// order it runs. `None` when it is not known, for example after a branch or a closure.
    pub debug_pos: Option<(usize, usize)>,
    /// The number of debug positions the generated code sets so far.
    pub debug_pos_count: usize,
    /// Flag that the function has an early return, used to avoid setting up return flags when
    /// they're not necessary
    pub has_early_return: bool,
    /// Set while parsing the right operand of `&&` or `||`: there a `comptime!` block makes the
    /// operator short-circuit with a branch, while a bare comptime value lets it be a plain `and`,
    /// so the wrapper changes the kernel and is never redundant.
    pub in_short_circuit_operand: bool,
    /// Set while parsing a `comptime!` that is the whole condition of an `if` or the whole value
    /// of a `match`. There the macro picks a comptime branch for any comptime value, a lone
    /// comptime local included, so the wrapper is redundant around one.
    pub in_branch_selector: bool,
}

impl Context {
    pub fn new(return_type: Type, debug_capture: DebugCapture, is_intrinsic: bool) -> Self {
        let mut root_scope = ManagedScope::default();
        root_scope.extend(KEYWORDS.iter().map(|it| {
            let name = format_ident!("{it}");
            let ty = parse_quote![u32];
            ManagedVar {
                name,
                ty: Some(ty),
                is_const: false,
                is_mut_owned: false,
                is_keyword: true,
                use_count: AtomicUsize::new(0).into(),
                level: 0,
            }
        }));
        Self {
            return_type,
            scopes: vec![root_scope],
            closure_scopes: vec![ClosureScope::Function],
            level: 0,
            mut_scope_idx: 0,
            debug_capture,
            is_intrinsic,
            debug_pos: None,
            debug_pos_count: 0,
            has_early_return: false,
            in_short_circuit_operand: false,
            in_branch_selector: false,
        }
    }

    pub fn push_variable(
        &mut self,
        name: Ident,
        ty: Option<Type>,
        is_const: bool,
        is_mut_owned: bool,
    ) -> ManagedVar {
        let var = ManagedVar {
            name,
            ty,
            is_const,
            is_mut_owned,
            is_keyword: false,
            use_count: AtomicUsize::new(0).into(),
            level: self.scopes.len() - 1,
        };
        self.scopes
            .last_mut()
            .expect("scopes should at least have a root scope")
            .push(var.clone());
        var
    }

    pub fn in_scope<T>(
        &mut self,
        with: impl FnOnce(&mut Self) -> syn::Result<T>,
    ) -> syn::Result<(T, usize)> {
        self.push_scope();
        let res = with(self)?;
        self.pop_scope();
        Ok((res, self.scopes.len()))
    }

    pub fn in_closure_scope<T>(
        &mut self,
        scope: ClosureScope,
        with: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.closure_scopes.push(scope);
        let res = with(self);
        self.closure_scopes.pop();
        res
    }

    pub fn current_closure_scope(&self) -> ClosureScope {
        *self
            .closure_scopes
            .last()
            .expect("Should have root closure")
    }

    /// Mutable closures (for loops) have different behaviour because outer vars
    /// must be cloned
    pub fn in_fn_mut<T>(&mut self, scope: &Scope, with: impl FnOnce(&mut Self) -> T) -> T {
        let level = replace(&mut self.level, *scope);
        let old_mut_idx = replace(&mut self.mut_scope_idx, self.level);
        let res = with(self);
        self.level = level;
        self.mut_scope_idx = old_mut_idx;
        res
    }

    /// Whether `name` is a local the macro already holds as a comptime value, without counting it as
    /// a use.
    #[cfg(feature = "warn-redundant-comptime")]
    pub fn is_const_variable(&self, name: &Ident) -> bool {
        self.scopes
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
            .find(|var| name == &var.name)
            .is_some_and(|var| var.is_const && !var.is_keyword)
    }

    pub fn variable(&self, name: &Ident) -> Option<ManagedVar> {
        // Walk through each scope backwards until we find the variable.
        let scopes = self.scopes.iter().rev();
        let mut vars = scopes.flat_map(|scope| scope.iter().rev());

        vars.find(|var| name == &var.name).map(|var| {
            var.use_count.fetch_add(1, Ordering::AcqRel);
            var.clone()
        })
    }

    pub fn extend(&mut self, vars: impl IntoIterator<Item = KernelParam>) {
        self.scopes
            .last_mut()
            .expect("scopes should at least have a root scope")
            .extend(vars.into_iter().map(Into::into))
    }
}

impl Context {
    fn push_scope(&mut self) {
        self.level += 1;
        self.scopes.push(ManagedScope::default());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
        self.level -= 1;
    }
}

#[derive(Clone, Debug)]
pub struct ManagedVar {
    pub name: Ident,
    pub ty: Option<Type>,
    pub is_const: bool,
    pub is_mut_owned: bool,
    pub is_keyword: bool,
    use_count: Rc<AtomicUsize>,
    level: usize,
}

impl ManagedVar {
    #[allow(unused, reason = "May need to free variables, test performance")]
    pub fn try_consume(&self, context: &mut Context) -> bool {
        let count = self.use_count.fetch_sub(1, Ordering::AcqRel);
        self.level >= context.mut_scope_idx && count <= 1
    }
}

impl From<KernelParam> for ManagedVar {
    fn from(value: KernelParam) -> Self {
        ManagedVar {
            name: value.name,
            ty: Some(value.ty),
            is_const: value.is_const,
            is_keyword: false,
            use_count: AtomicUsize::new(0).into(),
            is_mut_owned: value.mutability.is_some(),
            level: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DebugCapture;
    use quote::quote;

    #[test]
    fn debug_capture_is_enabled_except_for_none() {
        assert!(!DebugCapture::None.is_enabled());
        assert!(DebugCapture::Profile.is_enabled());
        assert!(DebugCapture::Always.is_enabled());
    }

    #[test]
    fn gate_stmt_omits_statement_for_none() {
        let gated = DebugCapture::None.gate_stmt(quote![foo();]);
        assert!(gated.is_empty(), "{gated}");
    }

    #[test]
    fn gate_stmt_wraps_statement_for_profile() {
        let gated = DebugCapture::Profile.gate_stmt(quote![foo();]).to_string();
        assert!(gated.contains("__cube_debug_stmt"), "{gated}");
        assert!(gated.contains("foo () ;"), "{gated}");
    }

    #[test]
    fn gate_stmt_keeps_statement_verbatim_for_always() {
        let stmt = quote![foo();];
        assert_eq!(
            DebugCapture::Always.gate_stmt(stmt.clone()).to_string(),
            stmt.to_string()
        );
    }
}
