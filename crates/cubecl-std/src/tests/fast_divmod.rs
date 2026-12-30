use cubecl_core as cubecl;
use cubecl_core::ir::UIntKind;
use cubecl_core::prelude::*;
use cubecl_runtime::runtime::Runtime;

use crate::FastDivmod;

#[cube(launch_unchecked, address_type = "dynamic")]
fn kernel_div_mod_usize(
    divisor: FastDivmod<usize>,
    input: &[u64],
    quotients: &mut [u64],
    remainders: &mut [u64],
) {
    if ABSOLUTE_POS < input.len() {
        let (q, r) = divisor.div_mod(usize::cast_from(input[ABSOLUTE_POS]));
        quotients[ABSOLUTE_POS] = u64::cast_from(q);
        remainders[ABSOLUTE_POS] = u64::cast_from(r);
    }
}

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

pub fn test_fast_divmod_u64_full_range<R: Runtime>(client: Client) {
    if !client.properties().supports_type(UIntKind::U64) {
        return;
    }
    let divisors = [
        1,
        2,
        3,
        7,
        1000,
        u32::MAX as u64,
        1 << 32,
        (1 << 32) + 1,
        (1 << 63) - 1,
        1 << 63,
        (1 << 63) + 1,
        u64::MAX,
    ];
    let dividends: Vec<u64> = [
        0,
        1,
        2,
        999,
        u32::MAX as u64,
        1 << 32,
        (1 << 32) + 1,
        (1 << 63) - 1,
        1 << 63,
        (1 << 63) + 1,
        3 << 62,
        u64::MAX - 1,
        u64::MAX,
    ]
    .to_vec();

    let mut bad = vec![];
    for divisor in divisors {
        let (quotients, remainders) = launch_u64(&client, divisor, &dividends);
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

fn launch_u64(client: &Client, divisor: u64, dividends: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let len = dividends.len();
    let input = client.create_from_slice(u64::as_bytes(dividends));
    let quotients = client.empty(size_of_val(dividends));
    let remainders = client.empty(size_of_val(dividends));

    unsafe {
        kernel_div_mod_usize::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(len as u32),
            AddressType::U64,
            divisor as usize,
            BufferArg::from_raw_parts(input, len),
            BufferArg::from_raw_parts(quotients.clone(), len),
            BufferArg::from_raw_parts(remainders.clone(), len),
        )
    };

    (
        u64::from_bytes(&client.read_one_unchecked(quotients)).to_vec(),
        u64::from_bytes(&client.read_one_unchecked(remainders)).to_vec(),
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

            #[$crate::tests::test_log::test]
            fn u64_full_range() {
                let client = TestRuntime::client(&Default::default());
                cubecl_std::tests::fast_divmod::test_fast_divmod_u64_full_range::<TestRuntime>(
                    client,
                );
            }
        }
    };
}
