//! IR snippet builders shared by the tests of the range analysis and the bounds elider.

use alloc::{format, string::String, vec::Vec};
use cubecl_ir::{dialect::memory::IndexOp, prelude::*};
use pliron::graph::walkers::{IRNode, uninterruptible::immutable::walk_op};

pub const BUFFER: &str = "cube.ptr <cube.runtime_array [cube.f32], Global <0>>";
pub const ELEMENT: &str = "cube.ptr <cube.f32, Global <0>>";
pub const S_LESS_THAN: &str = "s_less_than";
pub const U_LESS_THAN: &str = "u_less_than";
pub const I_ADD: &str = "i_add";
pub const U_LESS_THAN_OR_EQUAL: &str = "u_less_than_or_equal";
pub const LEN: &str = "len";
pub const AT: &str = "at";
pub const BELOW: &str = "below";
pub const U_REM: &str = "u_rem";
pub const I_EQUAL: &str = "i_equal";
pub const SHIFTED: &str = "shifted";
pub const I_SUB: &str = "i_sub";
pub const TILE_CAP: i128 = 1024;
pub const CAP: &str = "cap";
pub const ROWS_SMALL: &str = "rows_small";
pub const STRIDE_SMALL: &str = "stride_small";
pub const ROW_SMALL: &str = "row_small";
pub const COL_SMALL: &str = "col_small";
pub const ROW_IN_ROWS: &str = "row_in_rows";
pub const COL_IN_STRIDE: &str = "col_in_stride";
pub const AREA: &str = "area";
pub const I_MUL: &str = "i_mul";
pub const AREA_FITS: &str = "area_fits";
pub const ROW_START: &str = "row_start";
pub const VALUE_0: i128 = 0;
pub const VALUE_10: i128 = 10;
pub const LANES: i128 = 4;
pub const HALF_LANES: i128 = 2;
pub const LAST_LANE: i128 = 3;
pub const NEXT_LANE: i128 = 4;

pub const PAIR_TO_INDEX: &str = "<(cube.index, cube.index) -> (cube.index)>";
pub const PAIR_TO_BOOL: &str = "<(cube.index, cube.index) -> (cube.bool)>";

pub fn constant(name: &str, value: i128) -> String {
    format!("{name} = builtin.constant <cube.index {value}> : cube.index;")
}

pub fn compare(name: &str, op: &str, lhs: &str, rhs: &str) -> String {
    format!("{name} = cmp.{op} ({lhs}, {rhs}) [] []: {PAIR_TO_BOOL};")
}

pub fn arithmetic(name: &str, op: &str, lhs: &str, rhs: &str) -> String {
    format!("{name} = math.{op} ({lhs}, {rhs}) [] []: {PAIR_TO_INDEX};")
}

pub fn read(index: &str) -> String {
    format!("p = memory.index buf[{index}] : {ELEMENT};")
}

/// `body` inside one `if` per condition, the first condition outermost.
pub fn guarded(conditions: &[&str], body: &str) -> String {
    conditions
        .iter()
        .enumerate()
        .rev()
        .fold(String::from(body), |inner, (depth, condition)| {
            format!(
                r#"branch.if {condition} then {{
                  ^guard_then{depth}():
                    {inner}
                    branch.yield ()
                }} else {{
                  ^guard_else{depth}():
                    branch.yield ()
                }};"#
            )
        })
}

pub fn index_ops(ctx: &Context, root: Ptr<Operation>) -> Vec<Ptr<Operation>> {
    let mut ops = Vec::new();
    walk_op(ctx, &mut ops, &WALKCONFIG_ANY, root, |ctx, ops, node| {
        if let IRNode::Operation(op) = node
            && op.is_op::<IndexOp>(ctx)
        {
            ops.push(op);
        }
    });
    ops
}

/// `row * stride + col` against `rows * stride <= len`, where `col_vs_stride` relates `col`
/// to `stride`. `names` are the values `[row, col, rows, stride]`.
pub fn tiled_index(col_vs_stride: &str, names: [&str; 4]) -> String {
    let [row, col, rows, stride] = names;
    let facts = [
        constant(CAP, TILE_CAP),
        compare(ROWS_SMALL, U_LESS_THAN, rows, CAP),
        compare(STRIDE_SMALL, U_LESS_THAN, stride, CAP),
        compare(ROW_SMALL, U_LESS_THAN, row, CAP),
        compare(COL_SMALL, U_LESS_THAN, col, CAP),
        compare(ROW_IN_ROWS, U_LESS_THAN, row, rows),
        compare(COL_IN_STRIDE, col_vs_stride, col, stride),
        arithmetic(AREA, I_MUL, rows, stride),
        compare(AREA_FITS, U_LESS_THAN_OR_EQUAL, AREA, LEN),
        arithmetic(ROW_START, I_MUL, row, stride),
        arithmetic(AT, I_ADD, ROW_START, col),
    ]
    .join("\n");
    let guards = [
        ROWS_SMALL,
        STRIDE_SMALL,
        ROW_SMALL,
        COL_SMALL,
        ROW_IN_ROWS,
        COL_IN_STRIDE,
        AREA_FITS,
    ];
    format!("{facts}\n{}", guarded(&guards, &read(AT)))
}
