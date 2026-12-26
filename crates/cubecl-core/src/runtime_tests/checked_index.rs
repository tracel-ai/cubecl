//! What a checked launch guarantees of an index past the end of a buffer: it reaches the buffer's
//! own elements and nothing else.
//!
//! Every test binds the middle one of three parts of one allocation, and indexes past it by no
//! more than a part. An index nothing stops then lands in the last part, which the test owns too:
//! it reads or changes a word there, and never leaves the allocation.

use crate as cubecl;
use crate::prelude::*;
use alloc::vec::Vec;
use cubecl_ir::settings::{ExecutionMode, KernelSettings};
use cubecl_runtime::{runtime::Runtime, server::Handle};

/// The words in a part. Its bytes are the largest offset alignment a device asks for.
const PART_WORDS: usize = 64;
/// The word at position `i` of the allocation is `FIRST_WORD + i`.
const FIRST_WORD: u32 = 1000;
/// What a kernel writes.
const WRITTEN: u32 = 7;
/// Scalars in a vector.
const VECTOR_SIZE: usize = 4;
/// Indices past a buffer of `PART_WORDS` words, all of them in the part after it.
const PAST_WORDS: [usize; 3] = [PART_WORDS, PART_WORDS + 5, 2 * PART_WORDS - 1];
/// Indices past a buffer of `PART_WORDS` words seen as vectors, all of them in the part after it.
const PAST_VECTORS: [usize; 3] = [
    PART_WORDS / VECTOR_SIZE,
    PART_WORDS / VECTOR_SIZE + 1,
    2 * PART_WORDS / VECTOR_SIZE - 1,
];

#[cube(launch)]
fn read_word(input: &[u32], index: u32, output: &mut [u32]) {
    output[0] = input[index as usize];
}

#[cube(launch)]
fn write_word(output: &mut [u32], index: u32) {
    output[index as usize] = WRITTEN;
}

#[cube(launch)]
fn add_to_word(output: &[Atomic<u32>], index: u32) {
    output[index as usize].fetch_add(WRITTEN);
}

#[cube(launch)]
fn read_vector<N: Size>(input: &[Vector<u32, N>], index: u32, output: &mut [Vector<u32, N>]) {
    output[0] = input[index as usize];
}

#[cube(launch)]
fn write_vector<N: Size>(output: &mut [Vector<u32, N>], index: u32) {
    output[index as usize] = Vector::new(WRITTEN);
}

/// Writes through a slice whose end is past the end of its buffer.
#[cube(launch)]
fn write_in_slice(output: &mut [u32], start: u32, end: u32, index: u32) {
    let slice = output.slice_mut(start as usize, end as usize);
    slice[index as usize] = WRITTEN;
}

/// Writes through a view of the words as vectors.
#[cube(launch)]
fn write_words_as_vector<N: Size>(output: &mut [u32], index: u32) {
    let vectors = output.as_vectorized_mut().with_vector_size_mut::<N>();
    vectors[index as usize] = Vector::new(WRITTEN);
}

/// Writes through a view of the vectors as words.
#[cube(launch)]
fn write_vectors_as_word<N: Size>(output: &mut [Vector<u32, N>], index: u32) {
    let words = output.with_vector_size_mut::<Const<1>>();
    words[index as usize] = Vector::new(WRITTEN);
}

/// Three parts of `PART_WORDS` words in one allocation.
struct Parts {
    client: Client,
    whole: Handle,
}

impl Parts {
    fn new(client: &Client) -> Self {
        Self {
            client: client.clone(),
            whole: client.create_from_slice(u32::as_bytes(&words(0..3 * PART_WORDS))),
        }
    }

    /// The middle part, declared to hold `len` words.
    fn middle(&self, len: usize) -> BufferArg {
        let part_bytes = (PART_WORDS * size_of::<u32>()) as u64;
        let middle = self.whole.clone();
        let middle = middle.offset_start(part_bytes).offset_end(part_bytes);
        unsafe { BufferArg::from_raw_parts(middle, len) }
    }

    /// The words a kernel changed, by their position from the start of the middle part.
    fn changed(&self) -> Vec<isize> {
        let bytes = self.client.read_one_unchecked(self.whole.clone());
        let actual = u32::from_bytes(&bytes);
        assert_eq!(
            actual.len(),
            3 * PART_WORDS,
            "a failed launch reads nothing"
        );
        words(0..3 * PART_WORDS)
            .iter()
            .zip(actual)
            .enumerate()
            .filter(|(_, (before, after))| before != after)
            .map(|(position, _)| position as isize - PART_WORDS as isize)
            .collect()
    }
}

/// The words the allocation holds at `positions` before a kernel runs.
fn words(positions: core::ops::Range<usize>) -> Vec<u32> {
    positions.map(|i| FIRST_WORD + i as u32).collect()
}

/// What `launch` changes at each of `indices`, each in an allocation of its own.
fn changed_at<const COUNT: usize>(
    client: &Client,
    indices: [usize; COUNT],
    launch: impl Fn(&Parts, u32),
) -> [(usize, Vec<isize>); COUNT] {
    indices.map(|index| {
        let parts = Parts::new(client);
        launch(&parts, index as u32);
        (index, parts.changed())
    })
}

/// Each index should have changed the words `expected` gives for it, and no other.
fn assert_changed<const COUNT: usize>(
    changed: [(usize, Vec<isize>); COUNT],
    expected: impl Fn(usize) -> core::ops::Range<usize>,
) {
    let expected = changed
        .each_ref()
        .map(|(index, _)| (*index, expected(*index).map(|word| word as isize).collect()));
    assert_eq!(changed, expected, "(index, words changed) from the buffer");
}

/// The last element of `element_words` words in a buffer of `len` words.
fn last(len: usize, element_words: usize) -> core::ops::Range<usize> {
    len - element_words..len
}

const ONE_UNIT: CubeCount = CubeCount::Static(1, 1, 1);

pub fn test_checked_read_past_the_end<R: Runtime>(client: Client) {
    let read = PAST_WORDS.map(|index| {
        let output = client.empty(size_of::<u32>());
        read_word::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            Parts::new(&client).middle(PART_WORDS),
            index as u32,
            unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
        );
        let bytes = client.read_one_unchecked(output);
        (index, u32::from_bytes(&bytes).to_vec())
    });

    let last = words(PART_WORDS..2 * PART_WORDS)[PART_WORDS - 1];
    let expected = PAST_WORDS.map(|index| (index, alloc::vec![last]));
    assert_eq!(read, expected, "(index, word read)");
}

pub fn test_checked_vector_read_past_the_end<R: Runtime>(client: Client) {
    let read = PAST_VECTORS.map(|index| {
        let output = client.empty(VECTOR_SIZE * size_of::<u32>());
        read_vector::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            VECTOR_SIZE,
            Parts::new(&client).middle(PART_WORDS),
            index as u32,
            unsafe { BufferArg::from_raw_parts(output.clone(), VECTOR_SIZE) },
        );
        let bytes = client.read_one_unchecked(output);
        (index, u32::from_bytes(&bytes).to_vec())
    });

    let last = words(2 * PART_WORDS - VECTOR_SIZE..2 * PART_WORDS);
    let expected = PAST_VECTORS.map(|index| (index, last.clone()));
    assert_eq!(read, expected, "(index, vector read)");
}

pub fn test_checked_write_past_the_end<R: Runtime>(client: Client) {
    let changed = changed_at(&client, PAST_WORDS, |parts, index| {
        write_word::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            parts.middle(PART_WORDS),
            index,
        )
    });
    assert_changed(changed, |_| last(PART_WORDS, 1));
}

pub fn test_checked_vector_write_past_the_end<R: Runtime>(client: Client) {
    let changed = changed_at(&client, PAST_VECTORS, |parts, index| {
        write_vector::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            VECTOR_SIZE,
            parts.middle(PART_WORDS),
            index,
        )
    });
    assert_changed(changed, |_| last(PART_WORDS, VECTOR_SIZE));
}

pub fn test_checked_atomic_past_the_end<R: Runtime>(client: Client) {
    let changed = changed_at(&client, PAST_WORDS, |parts, index| {
        add_to_word::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            parts.middle(PART_WORDS),
            index,
        )
    });
    assert_changed(changed, |_| last(PART_WORDS, 1));
}

/// The bound is the length the launch declares, not the memory behind it.
pub fn test_checked_write_past_the_declared_length<R: Runtime>(client: Client) {
    let declared = PART_WORDS / 2;
    let changed = changed_at(&client, [declared, PART_WORDS], |parts, index| {
        write_word::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            parts.middle(declared),
            index,
        )
    });
    assert_changed(changed, |_| last(declared, 1));
}

/// No index is inside an empty buffer. One reaches the first element its memory would hold.
pub fn test_checked_write_in_an_empty_buffer<R: Runtime>(client: Client) {
    let changed = changed_at(&client, [0, 1, PART_WORDS], |parts, index| {
        write_word::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            parts.middle(0),
            index,
        )
    });
    assert_changed(changed, |_| 0..1);
}

/// A slice is as safe as the buffer it is cut from, wherever its bounds are.
pub fn test_checked_write_past_a_slice<R: Runtime>(client: Client) {
    let start = PART_WORDS / 2;
    let changed = changed_at(&client, [start - 1, start, PART_WORDS], |parts, index| {
        write_in_slice::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            parts.middle(PART_WORDS),
            start as u32,
            2 * PART_WORDS as u32,
            index,
        )
    });
    assert_changed(changed, |_| last(PART_WORDS, 1));
}

/// Words seen as vectors are bounded in vectors: the last vector is reached, and none past it.
pub fn test_checked_write_of_words_as_vectors<R: Runtime>(client: Client) {
    if !client.properties().features.memory_reinterpret {
        return;
    }
    let last_vector = PART_WORDS / VECTOR_SIZE - 1;
    let indices = [0, last_vector, last_vector + 1, 2 * last_vector];
    let changed = changed_at(&client, indices, |parts, index| {
        write_words_as_vector::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            VECTOR_SIZE,
            parts.middle(PART_WORDS),
            index,
        )
    });
    assert_changed(changed, |index| {
        let first = index.min(last_vector) * VECTOR_SIZE;
        first..first + VECTOR_SIZE
    });
}

/// Vectors seen as words are bounded in words: the last word is reached, and none past it.
pub fn test_checked_write_of_vectors_as_words<R: Runtime>(client: Client) {
    if !client.properties().features.memory_reinterpret {
        return;
    }
    let last_word = PART_WORDS - 1;
    let indices = [0, last_word, last_word + 1, 2 * last_word];
    let changed = changed_at(&client, indices, |parts, index| {
        write_vectors_as_word::launch(
            &client,
            ONE_UNIT,
            CubeDim::new_1d(1),
            VECTOR_SIZE,
            parts.middle(PART_WORDS),
            index,
        )
    });
    assert_changed(changed, |index| {
        let word = index.min(last_word);
        word..word + 1
    });
}

/// Validation reports an index past the end, and stops it as a check does.
pub fn test_validated_write_past_the_end<R: Runtime>(client: Client) {
    let changed = changed_at(&client, PAST_WORDS, |parts, index| {
        let settings = KernelSettings::new(
            *CubeDim::new_1d(1),
            ExecutionMode::Validate,
            AddressType::U32,
        );
        let mut launcher = KernelLauncher::new(settings.clone());
        let output = <[u32] as LaunchArg>::register(parts.middle(PART_WORDS), &mut launcher);
        <u32 as LaunchArg>::register(index, &mut launcher);
        let kernel = write_word::WriteWord::new(
            settings,
            client.properties_shared(),
            client.target_properties_shared(),
            output,
            (),
        );
        launcher.launch(ONE_UNIT, kernel, &client);
    });
    assert_changed(changed, |_| last(PART_WORDS, 1));
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_checked_index {
    () => {
        mod checked_index {
            use super::*;

            $crate::testgen_checked_index!(
                test_checked_read_past_the_end,
                test_checked_vector_read_past_the_end,
                test_checked_write_past_the_end,
                test_checked_vector_write_past_the_end,
                test_checked_atomic_past_the_end,
                test_checked_write_past_the_declared_length,
                test_checked_write_in_an_empty_buffer,
                test_checked_write_past_a_slice,
                test_checked_write_of_words_as_vectors,
                test_checked_write_of_vectors_as_words,
                test_validated_write_past_the_end
            );
        }
    };
    ($($test:ident),*) => {
        $(
            #[$crate::runtime_tests::test_log::test]
            fn $test() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::checked_index::$test::<TestRuntime>(client);
            }
        )*
    };
}
