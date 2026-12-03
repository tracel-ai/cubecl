use cubecl::prelude::*;

use crate::Dimension;

use super::{Reads, Recipe, RecipeCoords, RecipeExpand};

/// A one-dimensional affine coordinate expression, `offset + coefficient * coordinate[dimension]`.
#[derive(CubeType, Clone)]
pub struct AffineCoordinate<T: Numeric> {
    pub offset: T,
    pub coefficient: T,
    #[cube(comptime)]
    pub dimension: Dimension,
}

#[cube]
impl<T: Numeric> AffineCoordinate<T> {
    /// The term along `dimension`, its coordinate scaled by `coefficient` and moved by `offset`.
    pub fn along(#[comptime] dimension: Dimension, offset: T, coefficient: T) -> Self {
        AffineCoordinate::<T> {
            offset,
            coefficient,
            dimension,
        }
    }
}

#[cube]
impl<T: Numeric> Recipe<T> for AffineCoordinate<T> {
    fn evaluate(&self, coordinates: &RecipeCoords) -> T {
        self.offset + self.coefficient * T::cast_from(coordinates.along(self.dimension))
    }
}

impl<T: Numeric> Reads for AffineCoordinateExpand<T> {
    fn reads(&self, _scope: &Scope, dimension: Dimension) -> bool {
        self.dimension == dimension
    }
}
