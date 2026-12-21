//! Expansion-time erasure of a recipe, so a tile holds one whatever its type.

use core::marker::PhantomData;
use std::sync::Arc;

use cubecl::frontend::{
    AsMutExpand, AsRefExpand, CubeDebug, ExpandTypeClone, IntoExpand, PlaceExpand,
};
use cubecl::ir::{ElemType, ExpandValue, Scope};
use cubecl::prelude::*;

use super::constant::{Constant, ConstantExpand};
use super::{FactorReads, Recipe, RecipeCoords, RecipeCoordsExpand, RecipeExpand, SeparableExpand};
use crate::Dimension;
use crate::tile::held::read_as;

/// A recipe as a tile holds it: its values, at the element it computes them in.
#[doc(hidden)]
trait RecipeCall {
    fn call(&self, scope: &Scope, coordinates: &RecipeCoordsExpand) -> ExpandValue;
    fn element(&self, scope: &Scope) -> ElemType;
}

/// A separable recipe as a tile holds it.
#[doc(hidden)]
trait SeparableCall: RecipeCall {
    fn call_factors(&self, scope: &Scope) -> usize;
    fn call_factor_reads(&self, scope: &Scope, factor: usize, dimension: Dimension) -> bool;
    fn call_factor(
        &self,
        scope: &Scope,
        coordinates: &RecipeCoordsExpand,
        factor: usize,
    ) -> ExpandValue;
}

/// A recipe computing values of `T`, its element held beside it.
struct Computing<T: Numeric, R> {
    recipe: R,
    _computes: PhantomData<T>,
}

impl<T: Numeric, R: RecipeExpand<T>> RecipeCall for Computing<T, R> {
    fn call(&self, scope: &Scope, coordinates: &RecipeCoordsExpand) -> ExpandValue {
        self.recipe
            .__expand_evaluate_method(scope, coordinates)
            .expand
    }
    fn element(&self, scope: &Scope) -> ElemType {
        T::elem_type(scope)
    }
}

impl<T: Numeric, R> SeparableCall for Computing<T, R>
where
    R: SeparableExpand<T> + RecipeExpand<T> + FactorReads,
{
    fn call_factors(&self, scope: &Scope) -> usize {
        self.recipe.__expand_factors_method(scope)
    }
    fn call_factor_reads(&self, scope: &Scope, factor: usize, dimension: Dimension) -> bool {
        self.recipe.factor_reads(scope, factor, dimension)
    }
    fn call_factor(
        &self,
        scope: &Scope,
        coordinates: &RecipeCoordsExpand,
        factor: usize,
    ) -> ExpandValue {
        self.recipe
            .__expand_factor_method(scope, coordinates, factor)
            .expand
    }
}

/// Expansion-time type erasure for a [`Recipe`]: it computes at its own element, and a read names
/// the element it wants. It is never a GPU virtual call.
#[derive(Clone)]
pub struct ErasedRecipe;

#[derive(Clone)]
pub struct ErasedRecipeExpand {
    state: Arc<dyn RecipeCall>,
    separable: Option<Arc<dyn SeparableCall>>,
    /// The identity the recipe is everywhere, where it is one: what an op it is handed to may
    /// skip.
    identity: Option<Identity>,
}

/// A value an operation leaves its other operand unchanged by.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Identity {
    /// Of a sum ([`Procedural::zero`](super::Procedural::zero)).
    Zero,
    /// Of a product ([`Procedural::one`](super::Procedural::one)).
    One,
}

impl Identity {
    fn value(self) -> i64 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
        }
    }
}

#[cube]
impl ErasedRecipe {
    /// `recipe`, computing at `T`.
    pub fn new<T: Numeric, R: Recipe<T> + 'static>(recipe: R) -> ErasedRecipe {
        intrinsic!(|_| ErasedRecipeExpand {
            state: Arc::new(Computing::<T, _> {
                recipe,
                _computes: PhantomData,
            }),
            separable: None,
            identity: None,
        })
    }

    /// A recipe that is `identity` everywhere, computing at `T`, and says so.
    // `T` is read by the expansion, which is where a type has its element.
    #[allow(clippy::extra_unused_type_parameters)]
    pub fn everywhere<T: Numeric>(#[comptime] identity: Identity) -> ErasedRecipe {
        intrinsic!(|scope| {
            let everywhere = ConstantExpand::<T> {
                value: T::from_int(identity.value()).into_expand(scope),
            };
            ErasedRecipeExpand {
                identity: Some(identity),
                ..Self::__expand_new::<T, Constant<T>>(scope, everywhere)
            }
        })
    }

    /// `recipe`, computing at `T`, keeping its factorization.
    pub fn new_separable<T: Numeric, R: super::Separable<T> + 'static>(recipe: R) -> ErasedRecipe
    where
        R::ExpandType: SeparableExpand<T> + FactorReads,
    {
        intrinsic!(|_| {
            let recipe = Arc::new(Computing::<T, _> {
                recipe,
                _computes: PhantomData,
            });
            ErasedRecipeExpand {
                state: recipe.clone(),
                separable: Some(recipe),
                identity: None,
            }
        })
    }

    /// The value at `coordinates`, as `E`.
    pub fn evaluate<E: Numeric>(&self, coordinates: &RecipeCoords) -> E {
        intrinsic!(|scope| {
            let value = self.state.call(scope, coordinates);
            read_as::<E>(scope, value, self.state.element(scope))
        })
    }

    /// One factor per contracted dimension if the recipe is separable, else `None`.
    pub fn factorization(&self) -> comptime_type!(Option<usize>) {
        intrinsic!(|scope| self
            .separable
            .as_ref()
            .map(|separable| separable.call_factors(scope)))
    }

    /// The identity this recipe is everywhere, where it is one.
    pub fn identity(&self) -> comptime_type!(Option<Identity>) {
        intrinsic!(|_| self.identity)
    }

    /// Factor `factor` at `coordinates`, as `E`.
    pub fn factor<E: Numeric>(&self, coordinates: &RecipeCoords, #[comptime] factor: usize) -> E {
        intrinsic!(|scope| {
            let value = match &self.separable {
                Some(separable) => separable.call_factor(scope, coordinates, factor),
                None => self.own_factor(scope, coordinates, factor),
            };
            read_as::<E>(scope, value, self.state.element(scope))
        })
    }

    /// Whether one separable factor reads `dimension` from its recipe coordinates.
    pub fn factor_reads(
        &self,
        #[comptime] factor: usize,
        #[comptime] dimension: Dimension,
    ) -> comptime_type!(bool) {
        intrinsic!(|scope| match &self.separable {
            Some(separable) => separable.call_factor_reads(scope, factor, dimension),
            None => true,
        })
    }
}

impl ErasedRecipeExpand {
    /// The identity this recipe is everywhere, where it is one: what an op it is handed to may
    /// skip.
    pub fn identity(&self) -> Option<Identity> {
        self.identity
    }
}

impl ErasedRecipeExpand {
    /// Factor `factor` of an unfactorized recipe, which is its own factor zero.
    fn own_factor(
        &self,
        scope: &Scope,
        coordinates: &RecipeCoordsExpand,
        factor: usize,
    ) -> ExpandValue {
        assert_eq!(factor, 0, "recipe states no factorization beyond itself");
        self.state.call(scope, coordinates)
    }
}

impl CubeType for ErasedRecipe {
    type ExpandType = ErasedRecipeExpand;
}
impl IntoExpand for ErasedRecipeExpand {
    type Expand = Self;
    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}
impl ExpandTypeClone for ErasedRecipeExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}
impl PlaceExpand for ErasedRecipeExpand {
    fn create_mut_place(self, _: &Scope) -> Self {
        self
    }
    fn read_place(self, _: &Scope) -> Self {
        self
    }
}
impl CubeDebug for ErasedRecipeExpand {}
impl AsRefExpand for ErasedRecipeExpand {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}
impl AsMutExpand for ErasedRecipeExpand {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}
