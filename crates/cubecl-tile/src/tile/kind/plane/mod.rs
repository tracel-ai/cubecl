//! What one plane holds of a tile: the encodings ([`cmma`], [`mma`], [`wgmma`], [`registers`],
//! [`lines`]), the grid of them a plane owns ([`base`], [`matrix_grid`]), and the `ldmatrix`
//! load ([`load_matrix`]).

pub(crate) mod base;
pub(crate) mod cells;
pub(crate) mod cmma;
pub(crate) mod lines;
pub(crate) mod load_matrix;
pub(crate) mod matrix_grid;
pub(crate) mod mma;
pub(crate) mod registers;
pub(crate) mod wgmma;

pub(crate) use base::*;
pub(crate) use cells::*;
pub(crate) use cmma::*;
pub(crate) use lines::*;
pub(crate) use load_matrix::LOAD_MATRIX;
pub(crate) use matrix_grid::*;
pub(crate) use mma::*;
pub(crate) use registers::*;
pub(crate) use wgmma::*;
