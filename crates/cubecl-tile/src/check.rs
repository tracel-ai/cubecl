//! `check!`: a cube function run on the device over the product of its parameters' values, in one
//! launch per combination of comptime values, each output judged on the host.

/// A type whose parameters a check fills with values of its own where it names none.
pub trait CheckDomain: Sized {
    /// Small values, the neighbors of powers of two, and the edges of the type.
    fn values() -> Vec<Self>;
}

impl CheckDomain for u32 {
    fn values() -> Vec<u32> {
        let powers = [8, 16, 32, 256, 65536, 1 << 31];
        (0..6)
            .chain(powers.into_iter().flat_map(|p| [p - 1, p, p + 1]))
            .chain([u32::MAX - 1, u32::MAX])
            .collect()
    }
}

impl CheckDomain for i32 {
    fn values() -> Vec<i32> {
        let positive = u32::values()
            .into_iter()
            .filter_map(|v| i32::try_from(v).ok());
        positive.flat_map(|v| [v, -1 - v]).collect()
    }
}

/// A test module `$name` that calls the body once per combination of its parameters' values.
///
/// The output equals the expected value, or the body's fields named in `-> (..)` satisfy the
/// property after `holds`. Comptime parameters stand in brackets, each domain reads the parameters
/// before it, and `where` keeps the inputs it holds for. The test's module imports `TestRuntime`.
macro_rules! check {
    (fn $name:ident $([$($c:ident: $ct:ident = $cd:expr),+])?
        ($($p:ident: $t:ident $(= $d:expr)?),+)
        -> $o:ident { $($body:tt)+ }
        $(where { $kept:expr })?
        == $expected:expr) => {
        check! { @test $name ($($p,)+)
            [$($(($c: $ct = $cd))+)?] [$(($p: $t = $($d)?))+] [$($($c: $ct)+)?]
            at output [output: $o]
            [$(let $p = $p[at];)+ output[at] = $($body)+;]
            [$($kept)?] [output == $expected] stringify!($expected) }
    };
    (fn $name:ident $([$($c:ident: $ct:ident = $cd:expr),+])?
        ($($p:ident: $t:ident $(= $d:expr)?),+)
        -> ($first:ident: $ft:ident $(, $o:ident: $ot:ident)*) { $($body:tt)+ }
        $(where { $kept:expr })?
        holds $holds:expr) => {
        check! { @test $name ($($p,)+)
            [$($(($c: $ct = $cd))+)?] [$(($p: $t = $($d)?))+] [$($($c: $ct)+)?]
            at $first [$first: $ft $($o: $ot)*]
            [
                $(let $p = $p[at];)+
                let result = $($body)+;
                $first[at] = result.$first;
                $($o[at] = result.$o;)*
            ]
            [$($kept)?] [$holds] stringify!($holds) }
    };
    (@test $name:ident $row:tt
        $comptime:tt [$(($p:ident: $t:ident = $($d:expr)?))+] [$($c:ident: $ct:ident)*]
        $at:ident $first:ident [$($o:ident: $ot:ident)+]
        [$($call:tt)+]
        [$($kept:expr)?] [$holds:expr] $stated:expr) => {
        mod $name {
            use super::*;

            #[cube(harness)]
            fn rows($(#[comptime] $c: $ct,)* $($p: &[$t],)+ $($o: &mut [$ot]),+) {
                for $at in 0..$first.len() {
                    $($call)+
                }
            }

            #[test]
            #[allow(unused_variables)]
            fn check() {
                check!(@each $comptime {
                    let mut inputs = Vec::new();
                    check!(@each [$(($p: $t = $($d)?))+] {
                        if true $(&& $kept)? {
                            inputs.push($row);
                        }
                    });
                    assert!(!inputs.is_empty(), "a check should have an input");
                    $(let mut $o = vec![<$ot>::default(); inputs.len()];)+
                    rows::harness::<TestRuntime>(
                        $($c,)*
                        $(&inputs.iter().map(|&$row| $p).collect::<Vec<$t>>(),)+
                        $(&mut $o),+
                    );
                    for (row, &$row) in inputs.iter().enumerate() {
                        $(let $o = $o[row];)+
                        assert!(
                            $holds,
                            "{:?} with {:?} gave {:?}, not {}",
                            ($((stringify!($p), $p),)+),
                            ($((stringify!($c), $c),)*),
                            ($((stringify!($o), $o),)+),
                            $stated,
                        );
                    }
                });
            }
        }
    };
    (@each [] $body:block) => { $body };
    (@each [($p:ident: $t:ident = $($d:expr)?) $($rest:tt)*] $body:block) => {
        for $p in check!(@domain $t $($d)?) {
            let $p: $t = $p;
            check!(@each [$($rest)*] $body);
        }
    };
    (@domain $t:ident) => { <$t as crate::check::CheckDomain>::values() };
    (@domain $t:ident $d:expr) => { $d };
}
