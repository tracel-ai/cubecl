use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_runtime::runtime::Runtime;

use crate::FastDivmod;

#[cube(launch_unchecked)]
fn kernel_div_mod(
    divisor: FastDivmod<u32>,
    input: &[u32],
    quotients: &mut [u32],
    remainders: &mut [u32],
) {
    if ABSOLUTE_POS < input.len() {
        let (q, r) = divisor.div_mod(input[ABSOLUTE_POS]);
        quotients[ABSOLUTE_POS] = q;
        remainders[ABSOLUTE_POS] = r;
    }
}

/// `FastDivmod<u32>` has to agree with plain integer division over the whole `u32` range, not
/// just for dividends below `2^31`: u32 addressing is used for buffers of up to `u32::MAX`
/// elements, so indices past `2^31` reach the layouts that divide with it.
pub fn test_fast_divmod_u32_full_range<R: Runtime>(client: Client) {
    let divisors = [
        1,
        2,
        3,
        5,
        7,
        10,
        1000,
        (1 << 31) - 1,
        1 << 31,
        (1 << 31) + 1,
        3_000_000_000,
        u32::MAX,
    ];
    let dividends: Vec<u32> = [
        0,
        1,
        2,
        999,
        (1 << 31) - 1,
        1 << 31,
        (1 << 31) + 1,
        3 << 30,
        (3 << 30) + 1,
        3_000_000_000,
        u32::MAX - 1,
        u32::MAX,
    ]
    .to_vec();

    let mut bad = vec![];
    for divisor in divisors {
        let (quotients, remainders) = launch(&client, divisor, &dividends);
        for (i, &n) in dividends.iter().enumerate() {
            let (q, r) = (quotients[i], remainders[i]);
            if q != n / divisor || r != n % divisor {
                bad.push(format!(
                    "  {n} divmod {divisor}: device ({q}, {r}), expected ({}, {})",
                    n / divisor,
                    n % divisor
                ));
            }
        }
    }
    if !bad.is_empty() {
        panic!("{} results disagree\n{}", bad.len(), bad.join("\n"));
    }
}

fn launch(client: &Client, divisor: u32, dividends: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let len = dividends.len();
    let input = client.create_from_slice(u32::as_bytes(dividends));
    let quotients = client.empty(size_of_val(dividends));
    let remainders = client.empty(size_of_val(dividends));

    unsafe {
        kernel_div_mod::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(len as u32),
            divisor,
            BufferArg::from_raw_parts(input, len),
            BufferArg::from_raw_parts(quotients.clone(), len),
            BufferArg::from_raw_parts(remainders.clone(), len),
        )
    };

    (
        u32::from_bytes(&client.read_one_unchecked(quotients)).to_vec(),
        u32::from_bytes(&client.read_one_unchecked(remainders)).to_vec(),
    )
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_fast_divmod {
    () => {
        mod fast_divmod {
            use super::*;

            #[$crate::tests::test_log::test]
            fn u32_full_range() {
                let client = TestRuntime::client(&Default::default());
                cubecl_std::tests::fast_divmod::test_fast_divmod_u32_full_range::<TestRuntime>(
                    client,
                );
            }
        }
    };
}
