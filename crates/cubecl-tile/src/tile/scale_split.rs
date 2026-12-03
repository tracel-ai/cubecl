//! How a contraction splits one operand's scales between the decode of its values and the sum it
//! contracts them into ([`ScaleSplit`]).

use cubecl::ir::{ElemType, FragmentPositions, TargetProperties};
use cubecl::quant::scheme::ScaleDtype;

use crate::{CodeDecode, ExactArithmetic, ScaleMultiply};

/// One level of an operand's scales, as a split reads it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ScaleLevel {
    /// Whether the level is one value over the whole operand, addressing none of its dimensions:
    /// constant along the contracted one, so the sum may take it.
    pub whole: bool,
    /// Whether it holds words of block scales, which only the block-scaled instruction reads.
    pub words: bool,
    /// The dtype a scale of it is stored as, `None` where it is no scale dtype.
    pub dtype: Option<ScaleDtype>,
}

/// Whether a decode of an operand reads its values through the products of the `e2m1`
/// magnitudes with each scale ([`ScaleMultiply::Products`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ProductsRead {
    /// Through the table of products: `e2m1` words decoded into an 8-bit float.
    Table,
    /// Decoded and multiplied, or read where no table is built: the sum's view of its operands.
    Decoded,
}

/// One contraction operand's scale arithmetic: the levels the decode of its values multiplies
/// in, how, and the lift the sum carries for it. Every other level rides the sum.
///
/// It reads nothing but the operand, the element its decode lands in and the target, so a stage
/// fill, which knows neither the sum nor its instruction, and the sum it feeds compute the same
/// split.
///
/// # Assumptions
///
/// - The sum the operand is contracted into is opened over it by
///   [`Tile::accumulator`](crate::Tile::accumulator) or
///   [`Tile::rescaled_accumulator`](crate::Tile::rescaled_accumulator), which take the sum's part.
/// - A stage its fill decodes holds the element the other operand contracts at
///   ([`FragmentSource::element`](crate::FragmentSource)).
///
/// # Guarantees
///
/// - The levels the decode keeps, the levels the sum takes and `2^sum_lift_log2` multiply to the
///   operand's whole factor and lift.
/// - Under [`ScaleMultiply::Narrow`], every decoded value is the exact product in the stage
///   element.
/// - A fill and the sum it feeds compute the same split, whatever [`ProductsRead`] each reads:
///   the two differ only in `multiply`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ScaleSplit {
    /// The innermost levels the decode keeps: every level up to the outermost that varies over
    /// the operand, a level one value over it lying inside such a level included.
    pub kept_level_count: usize,
    /// Whether the decode also takes every level past those, each one value over the operand,
    /// into the one scalar it multiplies a block by: where the sum would reach its cells only
    /// through shared memory.
    pub folds_whole_levels: bool,
    pub multiply: ScaleMultiply,
    /// The power of two of the values' lift that the sum carries rather than the decode.
    pub sum_lift_log2: i32,
}

impl ScaleSplit {
    /// The split of an operand's scale `levels`, innermost first, its values decoded as `codes`,
    /// into a stage of `stage` where its reader stated one, on a device of `arithmetic`, read as
    /// `products` says, on `target`.
    ///
    /// A level one value over the operand is folded into a decode that multiplies in `f32` or
    /// looks products up only where the target hides which unit holds a fragment's cell, so a
    /// sum would reach its cells through scratch alone. Everywhere else the sum takes it.
    pub fn of(
        levels: &[ScaleLevel],
        codes: CodeDecode,
        stage: Option<ElemType>,
        arithmetic: ExactArithmetic,
        products: ProductsRead,
        target: &TargetProperties,
    ) -> Self {
        let kept = levels
            .iter()
            .rposition(|level| !level.whole)
            .map_or(0, |outermost| outermost + 1);
        let multiply = ScaleSplit::multiply_of(&levels[..kept], codes, stage, arithmetic, products);
        let folds = !matches!(multiply, ScaleMultiply::Narrow { .. })
            && target.mma.fragment_positions == FragmentPositions::Hidden
            && !levels.first().is_some_and(|level| level.words);
        ScaleSplit {
            kept_level_count: kept,
            folds_whole_levels: folds,
            multiply,
            sum_lift_log2: ScaleSplit::sum_lift_log2_of(multiply, codes),
        }
    }

    /// The split of an operand of `level_count` levels whose reader holds only the innermost,
    /// as lane runs and steps load it: the decode multiplies it in the landing element by the
    /// scale alone, exact where their refusals keep it, and the sum takes nothing.
    pub fn innermost(level_count: usize) -> Self {
        ScaleSplit {
            kept_level_count: level_count,
            folds_whole_levels: false,
            multiply: match level_count {
                0 => ScaleMultiply::Unscaled,
                _ => ScaleMultiply::Narrow { scale_lift_log2: 0 },
            },
            sum_lift_log2: 0,
        }
    }

    /// The split of an operand of `level_count` levels whose sum takes none, read as `products`
    /// says: its decode keeps them all, as a sum in memory or a decode for no sum reads them.
    pub fn whole(level_count: usize, products: ProductsRead) -> Self {
        let multiply = match (products, level_count) {
            (ProductsRead::Table, _) => ScaleMultiply::Products,
            (ProductsRead::Decoded, 0) => ScaleMultiply::Unscaled,
            (ProductsRead::Decoded, _) => ScaleMultiply::Wide,
        };
        ScaleSplit {
            kept_level_count: level_count,
            folds_whole_levels: true,
            multiply,
            sum_lift_log2: 0,
        }
    }

    /// Whether the sum takes anything of an operand whose scales are `levels` under this split:
    /// a level, or part of the lift.
    pub fn sends_to_sum(&self, levels: &[ScaleLevel]) -> bool {
        self.sum_lift_log2 != 0
            || levels
                .iter()
                .enumerate()
                .any(|(index, level)| !self.keeps(index, level))
    }

    /// Whether the decode keeps the `index`-th level, innermost first, which is `level`.
    pub fn keeps(&self, index: usize, level: &ScaleLevel) -> bool {
        index < self.kept_level_count || (self.folds_whole_levels && level.whole)
    }

    /// How the decode multiplies its `kept` levels in.
    fn multiply_of(
        kept: &[ScaleLevel],
        codes: CodeDecode,
        stage: Option<ElemType>,
        arithmetic: ExactArithmetic,
        products: ProductsRead,
    ) -> ScaleMultiply {
        if kept.is_empty() {
            return ScaleMultiply::Unscaled;
        }
        if products == ProductsRead::Table {
            return ScaleMultiply::Products;
        }
        let narrow = match (kept, stage) {
            ([level], Some(stage)) => level
                .dtype
                .and_then(|dtype| codes.narrow_scale_lift(dtype, stage, arithmetic)),
            _ => None,
        };
        narrow.map_or(ScaleMultiply::Wide, |scale_lift_log2| {
            ScaleMultiply::Narrow { scale_lift_log2 }
        })
    }

    /// The part of the lift of values decoded as `codes` that the sum carries under `multiply`.
    fn sum_lift_log2_of(multiply: ScaleMultiply, codes: CodeDecode) -> i32 {
        match multiply {
            ScaleMultiply::Narrow { scale_lift_log2 } => {
                codes.placed().lift_log2() - scale_lift_log2
            }
            ScaleMultiply::Unscaled | ScaleMultiply::Products | ScaleMultiply::Wide => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CodePlacement, Minifloat};
    use cubecl::ir::FloatKind;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn hidden() -> TargetProperties {
        TargetProperties::default()
    }

    fn stated() -> TargetProperties {
        let mut target = TargetProperties::default();
        target.mma.fragment_positions = FragmentPositions::AsElementPositions;
        target
    }

    const NVFP4: CodeDecode = CodeDecode::HalfPairs {
        format: Minifloat::E2M1,
        placement: CodePlacement::Paired,
        lifted: true,
    };
    const Q8S: CodeDecode = CodeDecode::SignExtended { bits: 8 };

    fn arithmetic(f16: bool) -> ExactArithmetic {
        ExactArithmetic { f16, bf16: false }
    }

    fn block(dtype: ScaleDtype) -> ScaleLevel {
        ScaleLevel {
            whole: false,
            words: false,
            dtype: Some(dtype),
        }
    }

    fn global() -> ScaleLevel {
        ScaleLevel {
            whole: true,
            words: false,
            dtype: Some(ScaleDtype::F32),
        }
    }

    #[test]
    fn split_nvfp4_narrow_sends_global_and_lift_to_sum() {
        let levels = [block(ScaleDtype::UE4M3), global()];
        let split = ScaleSplit::of(
            &levels,
            NVFP4,
            Some(F16),
            arithmetic(true),
            ProductsRead::Decoded,
            &hidden(),
        );
        assert_eq!(
            split,
            ScaleSplit {
                kept_level_count: 1,
                folds_whole_levels: false,
                multiply: ScaleMultiply::Narrow { scale_lift_log2: 7 },
                sum_lift_log2: 7,
            }
        );
        assert!(!split.keeps(1, &levels[1]));
    }

    #[test]
    fn split_wide_folds_whole_outer_level_where_positions_are_hidden() {
        let levels = [block(ScaleDtype::UE8M0), global()];
        let split = ScaleSplit::of(
            &levels,
            NVFP4,
            Some(F16),
            arithmetic(true),
            ProductsRead::Decoded,
            &hidden(),
        );
        assert_eq!(split.multiply, ScaleMultiply::Wide);
        assert!(split.keeps(1, &levels[1]));
        assert_eq!(split.sum_lift_log2, 0);
    }

    #[test]
    fn split_wide_sends_whole_outer_level_to_sum_where_positions_are_stated() {
        let levels = [block(ScaleDtype::UE8M0), global()];
        let split = ScaleSplit::of(
            &levels,
            NVFP4,
            Some(F16),
            arithmetic(true),
            ProductsRead::Decoded,
            &stated(),
        );
        assert_eq!(split.multiply, ScaleMultiply::Wide);
        assert!(!split.keeps(1, &levels[1]));
    }

    #[test]
    fn split_unscaled_folds_whole_levels_where_positions_are_hidden() {
        let levels = [global()];
        let split = ScaleSplit::of(
            &levels,
            Q8S,
            None,
            arithmetic(true),
            ProductsRead::Decoded,
            &hidden(),
        );
        assert_eq!(split.multiply, ScaleMultiply::Unscaled);
        assert!(split.keeps(0, &levels[0]));
    }

    #[test]
    fn split_without_narrow_multiply_keeps_wide() {
        let split = ScaleSplit::of(
            &[block(ScaleDtype::UE4M3)],
            NVFP4,
            Some(F16),
            arithmetic(false),
            ProductsRead::Decoded,
            &stated(),
        );
        assert_eq!(split.multiply, ScaleMultiply::Wide);
    }

    #[test]
    fn split_without_a_stated_stage_keeps_wide() {
        let split = ScaleSplit::of(
            &[block(ScaleDtype::UE4M3)],
            NVFP4,
            None,
            arithmetic(true),
            ProductsRead::Decoded,
            &stated(),
        );
        assert_eq!(split.multiply, ScaleMultiply::Wide);
    }

    #[test]
    fn split_products_keeps_todays_table() {
        let split = ScaleSplit::of(
            &[block(ScaleDtype::UE4M3), global()],
            NVFP4,
            Some(F16),
            arithmetic(true),
            ProductsRead::Table,
            &hidden(),
        );
        assert_eq!(split.multiply, ScaleMultiply::Products);
        assert!(split.folds_whole_levels);
    }

    #[test]
    fn split_of_whole_levels_alone_is_unscaled() {
        let levels = [global()];
        let split = ScaleSplit::of(
            &levels,
            Q8S,
            None,
            arithmetic(true),
            ProductsRead::Decoded,
            &stated(),
        );
        assert_eq!(split.multiply, ScaleMultiply::Unscaled);
        assert!(!split.keeps(0, &levels[0]));
    }

    #[test]
    fn split_keeps_no_fold_into_block_scale_words() {
        let words = ScaleLevel {
            words: true,
            ..block(ScaleDtype::UE4M3)
        };
        let split = ScaleSplit::of(
            &[words, global()],
            CodeDecode::FromBits(Minifloat::E2M1),
            None,
            arithmetic(true),
            ProductsRead::Decoded,
            &hidden(),
        );
        assert!(!split.folds_whole_levels);
    }

    /// A level one value over the operand that lies inside one that varies stays in the decode
    /// with it: the sum takes only the levels outside every varying one.
    #[test]
    fn split_keeps_whole_levels_inside_a_varying_one() {
        let levels = [global(), block(ScaleDtype::UE4M3), global()];
        let split = ScaleSplit::of(
            &levels,
            CodeDecode::Plain,
            None,
            arithmetic(true),
            ProductsRead::Decoded,
            &stated(),
        );
        assert_eq!(split.kept_level_count, 2);
        assert!(split.keeps(0, &levels[0]) && !split.keeps(2, &levels[2]));
    }

    /// Narrow sends the global and part of the lift; a whole split and a fold send nothing.
    #[test]
    fn sends_to_sum_names_what_the_sum_must_take() {
        let levels = [block(ScaleDtype::UE4M3), global()];
        let narrow = ScaleSplit::of(
            &levels,
            NVFP4,
            Some(F16),
            arithmetic(true),
            ProductsRead::Decoded,
            &hidden(),
        );
        assert!(narrow.sends_to_sum(&levels));
        let folded = ScaleSplit::of(
            &levels,
            NVFP4,
            Some(F16),
            arithmetic(false),
            ProductsRead::Decoded,
            &hidden(),
        );
        assert!(!folded.sends_to_sum(&levels));
        let stated = ScaleSplit::of(
            &levels,
            NVFP4,
            Some(F16),
            arithmetic(false),
            ProductsRead::Decoded,
            &stated(),
        );
        assert!(stated.sends_to_sum(&levels));
        assert!(!ScaleSplit::whole(levels.len(), ProductsRead::Decoded).sends_to_sum(&levels));
    }

    #[test]
    fn whole_split_keeps_every_level() {
        let levels = [block(ScaleDtype::UE4M3), global()];
        let split = ScaleSplit::whole(levels.len(), ProductsRead::Decoded);
        assert!(split.keeps(0, &levels[0]) && split.keeps(1, &levels[1]));
        assert_eq!(split.multiply, ScaleMultiply::Wide);
        assert_eq!(split.sum_lift_log2, 0);
    }
}
