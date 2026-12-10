//! What a client reads about its stream's graph capture: [`Client::is_capturing`] is true from
//! `graph_prepare` until the capture ends, for every client of the capturing stream and for no
//! other stream.
//!
//! Not part of `testgen_all`: a capture holds its stream for the whole window, so a runtime calls
//! these from its graph tests, one capture at a time.

use crate::{self as cubecl};
use cubecl::prelude::*;
use cubecl_environment::stream::StreamId;
use cubecl_runtime::runtime::Runtime;

#[cube(launch)]
fn add_one(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

/// A capture is visible to every client of the stream that prepared it, through the planning runs
/// and the recorded run, and to no other stream.
///
/// Code that has to decide the same way in the planning runs and the recording reads it before every
/// launch, possibly through a client other than the one that prepared, so each client of the
/// stream has to see it; a neighbour that saw it would take the capture's path for nothing.
pub fn a_capture_is_seen_by_every_client_of_its_stream<R: Runtime>() {
    let client = R::client(&Default::default());
    let other_client = R::client(&Default::default());
    let owner = StreamId { value: 3_000_001 };
    let neighbour = StreamId { value: 3_000_002 };
    let capturing = |client: &Client, stream: StreamId| stream.executes(|| client.is_capturing());

    let n = 4usize;
    let (input, output) = owner.executes(|| {
        (
            client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0])),
            client.empty(n * core::mem::size_of::<f32>()),
        )
    });
    let run = || {
        add_one::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(&client, n),
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            unsafe { BufferArg::from_raw_parts(output.clone(), n) },
        );
    };
    owner.executes(|| {
        run();
        client.read_one(output.clone()).unwrap();
    });

    assert!(!capturing(&client, owner), "no capture before prepare");
    owner
        .executes(|| client.graph_prepare())
        .expect("graph_prepare");
    assert!(capturing(&client, owner), "the planning run is part of it");
    assert!(
        capturing(&other_client, owner),
        "every client of the stream sees it"
    );
    assert!(
        !capturing(&client, neighbour),
        "another stream isn't capturing"
    );

    owner.executes(|| {
        run();
        client.graph_end_run().expect("graph_end_run");
        client.start_capture().expect("start_capture");
    });
    assert!(
        capturing(&other_client, owner),
        "the recorded run is part of it"
    );
    assert!(!capturing(&other_client, neighbour));

    let graph = owner.executes(|| {
        run();
        client.stop_capture()
    });
    graph.expect("stop_capture");
    assert!(
        !capturing(&client, owner),
        "the capture ends with stop_capture"
    );
    assert!(!capturing(&other_client, owner));
}

/// A capture prepared but never opened ends at `stop_capture`, which is the only call left to a
/// caller whose planning failed: the stream stops reporting it, and a whole capture then lands
/// on it, sealed and replayed.
pub fn a_prepared_capture_ends_at_stop_capture<R: Runtime>() {
    let client = R::client(&Default::default());
    let owner = StreamId { value: 3_000_003 };
    let capturing = || owner.executes(|| client.is_capturing());

    owner
        .executes(|| client.graph_prepare())
        .expect("graph_prepare");
    assert!(capturing(), "the planning run is part of the capture");
    owner
        .executes(|| client.stop_capture())
        .expect_err("nothing recorded, so there is no graph to seal");
    assert!(!capturing(), "the capture ended with stop_capture");

    let n = 4usize;
    let (input, output) = owner.executes(|| {
        (
            client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0])),
            client.empty(n * core::mem::size_of::<f32>()),
        )
    });
    let run = || {
        add_one::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(&client, n),
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            unsafe { BufferArg::from_raw_parts(output.clone(), n) },
        );
    };

    let out = owner.executes(|| {
        let (graph, ()) = client
            .capture(run)
            .expect("the stream can be captured again");
        unsafe { graph.replay() }.expect("replay enqueues");
        client.read_one(output.clone()).unwrap()
    });
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
    assert!(!capturing());
}

/// A work that panics inside [`Client::capture`] leaves no capture behind: left prepared, the
/// stream would discard every launch after it. The stream runs its launches again, and captures
/// again.
pub fn a_work_that_panics_leaves_no_capture<R: Runtime>() {
    let client = R::client(&Default::default());
    let owner = StreamId { value: 3_000_004 };
    let n = 4usize;
    let (input, output) = owner.executes(|| {
        (
            client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0])),
            client.empty(n * core::mem::size_of::<f32>()),
        )
    });
    let run = || {
        add_one::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(&client, n),
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            unsafe { BufferArg::from_raw_parts(output.clone(), n) },
        );
    };

    let panicked = owner.executes(|| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            client.capture(|| {
                run();
                panic!("the work fails");
            })
        }))
    });
    assert!(panicked.is_err(), "the work's panic reaches the caller");
    assert!(
        !owner.executes(|| client.is_capturing()),
        "the capture ended with the panic"
    );

    let out = owner.executes(|| {
        run();
        client.read_one(output.clone()).unwrap()
    });
    assert_eq!(
        f32::from_bytes(&out),
        &[2.0, 3.0, 4.0, 5.0],
        "the stream runs its launches again"
    );
}

/// Capturing a window that enqueues no device work seals and replays as a no-op.
pub fn an_empty_capture_seals_and_replays<R: Runtime>() {
    let client = R::client(&Default::default());
    let (graph, ()) = client.capture(|| {}).expect("empty capture should succeed");
    unsafe { graph.replay() }.expect("empty replay should succeed");
    unsafe { graph.replay() }.expect("second empty replay should succeed");
}
