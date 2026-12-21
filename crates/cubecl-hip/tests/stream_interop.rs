#![cfg(target_os = "linux")]

use cubecl_hip::{HipRuntime, compute::HipServer};
use cubecl_server::{runtime::Runtime, server::ServerError};

#[test]
fn external_copy_orders_writes_and_replays() {
    let client = HipRuntime::client(&Default::default());
    let source = client.create_from_slice(&[1u8, 2, 3, 4]);
    let dest = client.empty(4);
    // SAFETY: the two distinct four-byte bindings stay on the supplied stream.
    let copy = || unsafe {
        client.enqueue_external::<HipServer, _>(
            std::slice::from_ref(&source),
            std::slice::from_ref(&dest),
            |stream, inputs, outputs, recording| {
                let status =
                    cubecl_hip_sys::hipMemcpyDtoDAsync(outputs[0].ptr, inputs[0].ptr, 4, stream);
                if status != 0 {
                    return Err(ServerError::graph_state(format!(
                        "HIP copy failed ({status})"
                    )));
                }
                Ok(recording)
            },
        )
    };
    assert!(!copy().unwrap());
    assert_eq!(&client.read_one(dest.clone()).unwrap()[..], &[1, 2, 3, 4]);
    client.graph_prepare().unwrap();
    assert!(!copy().unwrap());
    client.graph_end_run().unwrap();
    client.start_capture().unwrap();
    assert!(copy().unwrap());
    let graph = client.stop_capture().unwrap();
    client.write(
        &source,
        cubecl_common::bytes::Bytes::from_elems(vec![5u8, 6, 7, 8]),
    );
    // SAFETY: all bindings remain live and exclusive to this stream through readback.
    unsafe { graph.replay().unwrap() };
    assert_eq!(&client.read_one(dest).unwrap()[..], &[5, 6, 7, 8]);
}

#[test]
fn a_tainted_input_skips_the_callback_and_refuses_capture() {
    let client = HipRuntime::client(&Default::default());
    let bad = client.empty(4);
    let output = client.empty(4);
    // SAFETY: neither callback dereferences a device pointer.
    unsafe {
        let failed = client.enqueue_external::<HipServer, ()>(
            &[],
            std::slice::from_ref(&bad),
            |_, _, _, _| Err(ServerError::graph_state("external failure")),
        );
        assert!(failed.is_err());
        client.graph_prepare().unwrap();
        client.graph_end_run().unwrap();
        client.start_capture().unwrap();
        let skipped = client.enqueue_external::<HipServer, ()>(
            &[bad],
            std::slice::from_ref(&output),
            |_, _, _, _| panic!("tainted input reached callback"),
        );
        assert!(matches!(skipped, Err(ServerError::Skipped)));
        assert!(client.stop_capture().is_err());
        assert!(client.read_one(output).is_err());
    }
}
