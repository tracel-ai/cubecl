use crate::device::{
    DeviceId, DeviceService, DeviceServiceStage, ServerUtilitiesHandle,
    handle::{
        CallError, DeviceHandleSpec, ServiceCloseError, ServiceCreationError, SpawnedCall, exit,
    },
};
use crate::future::channel::oneshot;
use crate::stream::StreamId;
use core::time::Duration;
use hashbrown::{HashMap, HashSet};
use std::{
    any::{Any, TypeId},
    boxed::Box,
    cell::RefCell,
    panic::{AssertUnwindSafe, catch_unwind},
    vec::Vec,
};

use custom_channel::DeviceClient;

// For debugging and benchmarking.
//
// use normal_channel::DeviceClient;

/// A handle to a specific device context.
///
/// This struct allows sending closures to be executed on a dedicated
/// thread for the specific device, ensuring thread-safe access to
/// the device's state (`S`).
///
/// The `ChannelDeviceHandle` acts as a proxy; it doesn't hold the state `S`
/// itself, but rather a communication channel to the thread where `S` lives.
pub struct ChannelDeviceHandle {
    state: ChannelDeviceState,
}

impl DeviceHandleSpec for ChannelDeviceHandle {
    const BLOCKING: bool = false;

    /// Registers a new service instance for the device and returns a handle.
    ///
    /// If the service type `S` is already initialized on the device's runner thread,
    /// this will return an error.
    fn insert<S: DeviceService>(
        device_id: DeviceId,
        service: S,
    ) -> Result<Self, ServiceCreationError> {
        let state = ChannelDeviceState::init(device_id, Some(service))?;

        Ok(Self { state })
    }

    /// Creates a handle for an existing device or starts a new `DeviceRunner` if one
    /// does not exist for the given `device_id`.
    fn new<S: DeviceService>(device_id: DeviceId) -> Self {
        let state = ChannelDeviceState::init::<S>(device_id, None).unwrap();

        Self { state }
    }

    fn try_get<S: DeviceService>(device_id: DeviceId) -> Option<Self> {
        let key = (
            RunnerId {
                device: device_id,
                stage: S::stage(),
            },
            TypeId::of::<S>(),
        );
        let guard = CHANNELS.lock();
        guard
            .as_ref()
            .and_then(|registry| registry.channels.get(&key))
            .cloned()
            .map(|state| Self { state })
    }

    fn device_id(&self) -> DeviceId {
        self.state.client.runner_id().device
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.state.utilities()
    }

    /// Runs `task` on the device thread, blocking until it returns.
    fn submit_blocking<'a, R: Send, T: FnOnce(&mut dyn Any) -> R + Send + 'a>(
        &self,
        task: T,
    ) -> Result<R, CallError> {
        let state = self.state.service.clone();
        let current = StreamId::current();
        self.run_scoped(move || state.act_on(|s| current.executes(|| task(s.as_mut()))))?
    }

    /// Asynchronously dispatches a task to the device thread.
    fn submit<T: FnOnce(&mut dyn Any) + Send + 'static>(&self, task: T) {
        self.submit_inner::<_, SEND_NO_FLUSH>(task)
            .expect("Can't have an error when submitting a task");
    }

    fn spawn<R: Send + 'static, T: FnOnce(&mut dyn Any) -> R + Send + 'static>(
        &self,
        task: T,
    ) -> SpawnedCall<R> {
        let state = self.state.service.clone();
        let current = StreamId::current();
        let (sender, receiver) = oneshot::channel();
        let call = move || {
            let result = catch_unwind(AssertUnwindSafe(|| {
                state.act_on(|s| current.executes(|| task(s.as_mut())))
            }))
            .unwrap_or_else(|payload| Err(CallError::from_panic(payload)));
            let _ = sender.send(answer_with_unanswered_panic(result));
        };
        match self.send::<_, SEND_FLUSH>(call) {
            Ok(()) => SpawnedCall::running(receiver),
            Err(error) => SpawnedCall::done(Err(error)),
        }
    }

    fn flush_queue(&self) {
        if !is_device_runner_thread(self.state.client.runner_id()) {
            self.state.client.flush();
        }
    }

    /// Runs `task` on the device thread while propagating the caller's
    /// `StreamId`, blocking until it returns.
    fn exclusive<R: Send, T: FnOnce() -> R + Send>(&self, task: T) -> Result<R, CallError> {
        let current = StreamId::current();
        self.run_scoped(move || current.executes(task))
    }

    fn shutdown(device_id: DeviceId) {
        shutdown_device(device_id);
    }

    fn close<S: DeviceService>(device_id: DeviceId) -> Result<(), ServiceCloseError> {
        close_service_of::<S>(device_id, Release::Drop, SHUTDOWN_JOIN_TIMEOUT)
    }

    fn release<S: DeviceService>(device_id: DeviceId) -> Result<(), ServiceCloseError> {
        release_service_of::<S>(device_id, SHUTDOWN_JOIN_TIMEOUT)
    }
}

const SEND_FLUSH: bool = true;
const SEND_NO_FLUSH: bool = false;

impl ChannelDeviceHandle {
    /// Asynchronously dispatches a task to the device thread.
    fn submit_inner<T: FnOnce(&mut dyn Any) + Send + 'static, const FLUSH: bool>(
        &self,
        task: T,
    ) -> Result<(), CallError> {
        let state = self.state.service.clone();

        let current = StreamId::current();

        let func_init = move || {
            // Nobody waits on an asynchronous task, so a closed service has nobody to tell.
            if state
                .act_on(|state| current.executes(|| task(state.as_mut())))
                .is_err()
            {
                log::debug!("a task sent to a closed device service was dropped");
            }
        };

        self.send::<_, FLUSH>(func_init)
    }

    /// Dispatches a `FnOnce() -> R` on the device thread and blocks on
    /// its result. `task` may borrow from the caller's stack.
    fn run_scoped<'a, R: Send, T: FnOnce() -> R + Send + 'a>(
        &self,
        task: T,
    ) -> Result<R, CallError> {
        type Outcome<R> = Result<R, CallError>;

        /// Builds a `'static` shim that consumes `*slot` on the device
        /// thread. The caller has to keep `*slot` alive until the shim has run,
        /// `run_scoped` does this by joining the call.
        ///
        /// The task runs in its own frame and the outcome is sent from the one
        /// above: references into the caller's frame stay protected for as long
        /// as the call holding them runs, so sending any earlier would let the
        /// caller pop that frame while a protector is still live.
        fn create_shim<R: Send, F: FnOnce() -> R + Send>(
            slot: &mut Option<(F, oneshot::Sender<Outcome<R>>)>,
        ) -> impl FnOnce() + Send + 'static {
            // `*mut ()` so the shim is `'static`.
            struct Ptr(*mut ());
            // SAFETY: pointee is `Send` by the bounds on `F` and `R`;
            // uniqueness of access is upheld by the deref below.
            unsafe impl Send for Ptr {}

            let ptr = Ptr(slot as *mut _ as *mut ());
            move || {
                let _ = &ptr; // capture whole ptr so the closure is Send.
                // SAFETY:
                // - Caller keeps `*slot` alive through the shim's run.
                // - `unwrap_unchecked`: the shim is `FnOnce` run at most
                //   once, so `*slot` is always `Some` on entry.
                // `Option::take` flips `*slot` to `None`, keeping drop
                // correct if the shim ran, panicked, or was never enqueued.
                let (task, sender) = unsafe {
                    (*(ptr.0 as *mut Option<(F, oneshot::Sender<Outcome<R>>)>))
                        .take()
                        .unwrap_unchecked()
                };
                let result = catch_unwind(AssertUnwindSafe(task)).map_err(CallError::from_panic);
                let _ = sender.send(answer_with_unanswered_panic(result));
            }
        }

        let (sender, recv) = oneshot::channel();
        let mut slot = Some((task, sender));
        // Send the erased shim to the device thread.
        self.send::<_, SEND_FLUSH>(create_shim(&mut slot))?;
        SpawnedCall::running(recv).join()
    }

    /// Dispatches a task to the runner.
    ///
    /// If the current thread is already the runner for this device, it executes
    /// immediately to prevent deadlocks and allow for recursive calls.
    fn send<T: FnOnce() + Send + 'static, const FLUSH: bool>(
        &self,
        task: T,
    ) -> Result<(), CallError> {
        if is_device_runner_thread(self.state.client.runner_id()) {
            // Capture the panic payload so it surfaces in the returned `CallError`.
            if let Err(payload) = catch_unwind(AssertUnwindSafe(task)) {
                let err = CallError::from_panic(payload);
                log::warn!("Task failed: {err:?}");
                return Err(err);
            }
        } else {
            self.state.client.enqueue(task)?;

            // We use const boolean to avoid branching in a hot loop.
            if FLUSH {
                self.state.client.flush();
            }
        };

        Ok(())
    }
}

/// Helper to verify if the current execution context is the device's runner thread.
fn is_device_runner_thread(runner_key: &RunnerId) -> bool {
    SERVER_THREAD.with_borrow(|state| state.as_ref() == Some(runner_key))
}

/// Whether the current thread is a runner for `device_id`, on any stage.
fn is_device_thread(device_id: DeviceId) -> bool {
    SERVER_THREAD.with_borrow(|state| state.as_ref().is_some_and(|id| id.device == device_id))
}

std::thread_local! {
    /// The ID of the device this thread is responsible for.
    static SERVER_THREAD: RefCell<Option<RunnerId>> = const { RefCell::new(None) };

    /// Heterogeneous map of service states owned by this thread.
    static STATES: RefCell<HashMap<TypeId, ServiceSlot>> = RefCell::new(HashMap::new());

    /// The first panic of a task nobody waits on, held for the next call that does
    /// ([`answer_with_unanswered_panic`]).
    static UNANSWERED_PANIC: RefCell<Option<CallError>> = const { RefCell::new(None) };
}

/// Drops every service and held panic on the current runner thread before its thread body
/// returns.
///
/// Rust destroys thread-locals in reverse order of first use on that thread. `STATES` is
/// touched as the runner starts its first service, whereas libraries invoked later inside
/// tasks (such as persistence caches or allocators) initialize their own thread-locals
/// afterwards and therefore have them destroyed *before* `STATES`. Clearing `STATES` while
/// the thread body is still running ensures service destructors run while every thread-local
/// on the thread is still alive.
fn teardown_runner_thread_locals() {
    let slots = STATES.with(|states| match states.try_borrow_mut() {
        Ok(mut map) => core::mem::take(&mut *map),
        Err(_) => HashMap::new(),
    });
    if exit::is_exiting() {
        core::mem::forget(slots);
    } else {
        for (_, slot) in slots {
            let _ = catch_unwind(AssertUnwindSafe(|| drop(slot)));
        }
    }
    let held_panic = UNANSWERED_PANIC.with_borrow_mut(Option::take);
    let _ = catch_unwind(AssertUnwindSafe(|| drop(held_panic)));
    SERVER_THREAD.with_borrow_mut(|cell| *cell = None);
}

/// `result` as the answer of a call that waits on this runner, or the panic of a task nobody
/// waited on, queued before it, which this answer then reports in its place.
///
/// A task submitted without waiting, such as a kernel's launch, has no caller to answer: left
/// in a log, its panic turns the work it was for into a silent no-op, and the next sync or read
/// reports success. So the first such panic is held on its runner and answers the next call
/// that waits on it. The call's own panic wins over a held one, which stays for the call after.
fn answer_with_unanswered_panic<R>(result: Result<R, CallError>) -> Result<R, CallError> {
    match result {
        Ok(value) => match UNANSWERED_PANIC.with_borrow_mut(Option::take) {
            Some(error) => {
                drop(value);
                Err(error)
            }
            None => Ok(value),
        },
        Err(error) => Err(error),
    }
}

/// A service's place on its runner thread.
enum ServiceSlot {
    Open(RefCell<Box<dyn Any + 'static>>),
    /// Closed by [`close_service`]: every call to it is refused, and it is never started again,
    /// since the runtime under it is being torn down.
    Closed,
}

/// Why a service did not start on its runner, answered to the call that asked for it.
enum StartFailure {
    /// Refused before the service was built, for the reason given.
    Refused(&'static str),
    /// Building the service panicked. The payload travels to the caller, whose thread drops it,
    /// as it does the panic of any call it waits on.
    Panicked(CallError),
}

impl StartFailure {
    fn into_creation_error<S>(self) -> ServiceCreationError {
        match self {
            Self::Refused(reason) => ServiceCreationError::new(reason.into()),
            Self::Panicked(error) => ServiceCreationError::new(std::format!(
                "the initialization of the device service {} panicked: {}",
                core::any::type_name::<S>(),
                error.message().unwrap_or("a payload that is not a string")
            )),
        }
    }
}

/// Starts `S` on this runner, from `service` or else from `S::init`, and keeps it in `services`.
///
/// A panic while building it is caught here and answered to the call that asked for it. Left to
/// unwind into the runner, it would be held as the panic of a task nobody waits on, and answered
/// to the next call of whichever other service this runner serves.
fn start_service<S: DeviceService>(
    services: &mut HashMap<TypeId, ServiceSlot>,
    device_id: DeviceId,
    service: Option<S>,
) -> Result<ServerUtilitiesHandle, StartFailure> {
    let (service, utilities) = catch_unwind(AssertUnwindSafe(|| {
        let service = service.unwrap_or_else(|| S::init(device_id));
        let utilities = service.utilities();
        (service, utilities)
    }))
    .map_err(|payload| StartFailure::Panicked(CallError::from_panic(payload)))?;
    services.insert(
        TypeId::of::<S>(),
        ServiceSlot::Open(RefCell::new(Box::new(service))),
    );
    Ok(utilities)
}

/// Internal runner logic to manage background thread spawning.
struct DeviceRunner {}

/// A simple wrapper over a client and a service that is cached with [`CHANNELS`].
#[derive(Clone)]
struct ChannelDeviceState {
    client: DeviceClient,
    service: ChannelService,
}

/// Cached reference to a device service's state.
///
/// Holds only the `TypeId` for looking up the state in thread-local STATES.
/// This avoids sharing the state across threads.
#[derive(Clone)]
struct ChannelService {
    type_id: TypeId,
    utilities: ServerUtilitiesHandle,
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
struct RunnerId {
    device: DeviceId,
    stage: DeviceServiceStage,
}

/// A registered runner: the client used to reach it plus the join handle of
/// its server thread, kept so [`shutdown_device`] can wait for the exit.
struct RunnerEntry {
    client: DeviceClient,
    thread: std::thread::JoinHandle<()>,
}

static RUNNERS: spin::Mutex<Option<HashMap<RunnerId, RunnerEntry>>> = spin::Mutex::new(None);
/// Device/service map. The lock is held across the entire `init` sequence so `S::init` runs
/// once per `(DeviceId, TypeId)` pair. This serializes channel creation across all
/// backends.
///
/// Lock order is `CHANNELS` then `RUNNERS`, never the reverse.
static CHANNELS: spin::Mutex<Option<Registry>> = spin::Mutex::new(None);

/// The cached device/service states, plus the runners currently being wound down.
///
/// One lock covers both because [`ChannelDeviceState::init`] and [`shutdown_device`] have
/// to agree on a single ordering: a shutdown that swept the map has to be visible to
/// every `init` that has not yet inserted into it. Sharing the lock `init` already takes
/// also means the check costs it a set lookup rather than another acquisition, and
/// handle creation is warm enough to care.
#[derive(Default)]
struct Registry {
    /// Cached state per `(RunnerId, TypeId)`.
    channels: HashMap<(RunnerId, TypeId), ChannelDeviceState>,
    /// Runners [`shutdown_device`] has swept out of both registries but not yet joined.
    /// An `init` that lands on one waits for the join instead of caching a client of a
    /// runner that is about to go away, which would park it forever, or spawning a
    /// second runner with the same [`RunnerId`] while the first is still draining.
    shutting_down: HashSet<RunnerId>,
}

/// How long [`shutdown_device`] waits for a runner thread before giving up on it.
///
/// A runner only exits once every client is gone, so a task parked in another device's
/// queue, or a cycle between two runners shutting each other down, can hold it forever.
/// Leaking the thread with a warning beats hanging the process with no diagnostic.
const SHUTDOWN_JOIN_TIMEOUT: Duration = Duration::from_secs(30);
/// Number of `yield_now` calls before the join wait drops to sleeping, so a normal
/// shutdown still returns promptly.
const SHUTDOWN_JOIN_YIELD_BUDGET: u32 = 1024;
/// Poll interval once the yield budget is exhausted.
const SHUTDOWN_JOIN_POLL: Duration = Duration::from_micros(200);

impl ChannelDeviceState {
    pub fn init<S: DeviceService>(
        device_id: DeviceId,
        service: Option<S>,
    ) -> Result<Self, ServiceCreationError> {
        let type_id = TypeId::of::<S>();
        let runner_id = RunnerId {
            device: device_id,
            stage: S::stage(),
        };
        let key = (runner_id, type_id);

        // Hold the `CHANNELS` lock across the entire init sequence so that the
        // "check missing, insert new" transition is atomic. Without this, two
        // concurrent callers for the same key would both observe a missing entry,
        // both run `S::init`, and race to insert.
        //
        // Taking the lock also means waiting out any in-flight `shutdown_device` for
        // this runner. The check belongs under the lock: `shutdown_device` marks the
        // runner while holding it, so testing it here is what closes the window where
        // we would otherwise cache a client of a runner that is already being joined,
        // parking that runner forever.
        let mut guard_channel = loop {
            let mut guard = CHANNELS.lock();
            let shutting_down = guard
                .get_or_insert_with(Registry::default)
                .shutting_down
                .contains(&runner_id);

            if !shutting_down {
                break guard;
            }

            if is_device_thread(runner_id.device) {
                // Waiting is not an option: the shutdown covers every runner of this
                // device, including the one running this very code, and it cannot finish
                // until we return. Device-scoped for the same reason the self-join assert
                // in `shutdown_device` is: the runners of a device are joined in an
                // unspecified order, so waiting on a sibling stage can deadlock too.
                return Err(ServiceCreationError::new(
                    "Cannot create a device handle from a runner thread of a device that \
                     is shutting down."
                        .into(),
                ));
            }

            drop(guard);
            std::thread::yield_now();
        };
        let channels = &mut guard_channel.get_or_insert_with(Registry::default).channels;

        if let Some(existing) = channels.get(&key) {
            if service.is_some() {
                // `insert(device, service)` cannot replace an existing state.
                return Err(ServiceCreationError::new(
                    "Service already initialized.".into(),
                ));
            }
            return Ok(existing.clone());
        }

        // A single device runner can serve multiple [`DeviceService`].
        let device_client = {
            let mut guard = RUNNERS.lock();
            let runners = guard.get_or_insert_with(HashMap::new);
            runners
                .entry(runner_id)
                .or_insert_with(|| DeviceRunner::start(runner_id))
                .client
                .clone()
        };

        let (callback, recv) = oneshot::channel();

        // The service initialization function.
        let initialize_service = move || {
            STATES.with(|state| {
                let mut map = match state.try_borrow_mut() {
                    Ok(map) => map,
                    Err(err) => panic!(
                        "The device service {:?} is already borrowed: {err}",
                        core::any::type_name::<S>()
                    ),
                };

                let started = match map.get(&type_id) {
                    Some(ServiceSlot::Closed) => {
                        Err(StartFailure::Refused("the service was closed"))
                    }
                    Some(ServiceSlot::Open(_)) if service.is_some() => {
                        Err(StartFailure::Refused("Service already initialized."))
                    }
                    Some(ServiceSlot::Open(state)) => Ok(state
                        .borrow()
                        .downcast_ref::<S>()
                        .expect("State type mismatch in the device registry")
                        .utilities()),
                    // Refused before `S::init`, which would reach a runtime being torn down.
                    None if exit::is_exiting() => {
                        Err(StartFailure::Refused("the process is exiting"))
                    }
                    None => start_service(&mut map, device_id, service),
                };
                callback
                    .send(started.map(|utilities| ChannelService { type_id, utilities }))
                    .unwrap();
            });
        };

        // Same reason in [`send]` we need to call the function directly if we are on the runner
        // thread.
        if is_device_runner_thread(&runner_id) {
            if let Err(err) = catch_unwind(AssertUnwindSafe(initialize_service)) {
                return Err(ServiceCreationError::new(std::format!(
                    "Service initialization failed: {err:?}"
                )));
            };
        } else {
            device_client.enqueue(initialize_service).unwrap();
            device_client.flush();
        };

        // The initialization drops its callback unanswered only by panicking.
        let service = recv.recv().map_err(|_| {
            ServiceCreationError::new(std::format!(
                "the initialization of the device service {} panicked; its panic is logged",
                core::any::type_name::<S>()
            ))
        })?;

        let channel = service.map(|service| {
            let channel = Self {
                client: device_client,
                service,
            };
            channels.insert(key, channel.clone());
            channel
        });
        // Released before `into_creation_error` drops any captured panic payload, and before
        // asking for the exit close, which may close the service right away and wait on its
        // runner, whose queued work may need a handle of its own.
        drop(guard_channel);

        let channel = channel.map_err(StartFailure::into_creation_error::<S>)?;

        // Asked here, once per service, rather than by each handle: started, the service has
        // loaded its runtime's libraries, so the close runs ahead of their exit teardown.
        #[cfg(multi_threading)]
        exit::close_at_exit(device_id, type_id, close_at_exit::<S>);

        Ok(channel)
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.service.utilities.clone()
    }
}

impl ChannelService {
    /// Borrows the service state from thread-local storage and passes it to `f`, or refuses
    /// with [`CallError::is_closed`] once the service is closed.
    /// Panics if the state is already borrowed (re-entrant access).
    fn act_on<R>(&self, f: impl FnOnce(&mut Box<dyn Any + 'static>) -> R) -> Result<R, CallError> {
        STATES.with_borrow(
            |map| match map.get(&self.type_id).expect("Service state not found") {
                ServiceSlot::Open(cell) => {
                    let mut guard = cell
                        .try_borrow_mut()
                        .expect("Service state is already borrowed");
                    Ok(f(&mut guard))
                }
                ServiceSlot::Closed => Err(CallError::closed()),
            },
        )
    }
}

impl DeviceRunner {
    /// Spawns a new thread, marks it with the `device_id`, and returns the
    /// client together with the thread's join handle.
    pub fn start(runner_id: RunnerId) -> RunnerEntry {
        let (sender_init, recv_init) = oneshot::channel();
        let (client, thread) = DeviceClient::new(runner_id, move || {
            SERVER_THREAD.with_borrow_mut(|cell| *cell = Some(runner_id));
            sender_init.send(()).unwrap();
        });

        if recv_init.recv().is_err() {
            panic!("Failed to synchronize device runner thread initialization");
        }

        RunnerEntry { client, thread }
    }
}

/// Stops every runner thread of `device_id`, blocking until they exit.
///
/// Queued tasks run before the threads stop. Live handles keep their runner alive, so
/// this blocks until the last handle for the device is dropped. New handles created for
/// the device afterwards spawn fresh runner threads.
///
/// # Scope
///
/// This is device-wide, not service-wide: it tears down *every* [`DeviceService`] on
/// `device_id` and both [`DeviceServiceStage`]s, not just the service the caller went
/// through. [`DeviceId`] is also not unique across runtimes, `type_id` is assigned per
/// runtime, so two backends can name the same id. Shutting down "device 0" therefore
/// reaches every service any runtime registered under that id.
///
/// # Notes
///
/// If a runner does not stop within [`SHUTDOWN_JOIN_TIMEOUT`] the thread is leaked with a
/// warning rather than blocking forever. That bounds the failure modes the ownership
/// rules cannot rule out: a task holding this device's handle parked in *another*
/// device's unflushed queue, or two runners shutting each other down.
pub(crate) fn shutdown_device(device_id: DeviceId) {
    // A runner joining itself would deadlock. Cycles through another device cannot be
    // caught here, the join timeout is what bounds those.
    SERVER_THREAD.with_borrow(|current| {
        if let Some(runner) = current {
            assert_ne!(
                runner.device, device_id,
                "cannot shut down a device from its own runner thread"
            );
        }
    });

    // Both registries are swept under both locks, and the runners are marked as shutting
    // down before either lock is released. A gap between the sweeps would let a
    // concurrent `init` observe a half-swept state: clone a client from a `RunnerEntry`
    // that is about to be joined and cache it in the registry, which parks the runner
    // forever since nothing but this function removes that entry.
    let (channels, runners) = {
        let mut guard_channel = CHANNELS.lock();
        let registry = guard_channel.get_or_insert_with(Registry::default);

        let runners: Vec<(RunnerId, RunnerEntry)> = match RUNNERS.lock().as_mut() {
            Some(map) => map
                .extract_if(|runner_id, _| runner_id.device == device_id)
                .collect(),
            None => Vec::new(),
        };

        let channels: Vec<ChannelDeviceState> = registry
            .channels
            .extract_if(|(runner_id, _), _| runner_id.device == device_id)
            .map(|(_, state)| state)
            .collect();

        // Marked before the lock is released, so an `init` racing with this sweep either
        // got in before it, and its entry is in `channels` above, or waits for the join.
        for (runner_id, _) in runners.iter() {
            registry.shutting_down.insert(*runner_id);
        }

        (channels, runners)
    };

    // Dropped outside the locks: each cached state holds a client clone that must go away
    // before the servers can exit.
    drop(channels);

    // Its services are gone, so there is nothing left to close at exit. A service started on
    // the device again asks anew.
    #[cfg(multi_threading)]
    exit::forget_device(device_id);

    // One runner's service may hold another's client. Drop them all before joining.
    let threads: Vec<_> = runners
        .into_iter()
        .map(|(runner_id, runner)| {
            runner.client.request_shutdown();
            drop(runner.client);
            (runner_id, runner.thread)
        })
        .collect();

    for (runner_id, thread) in threads {
        join_runner(runner_id, thread);

        // Cleared even on a timeout, otherwise every later handle for this device would
        // wait on a runner that is never coming back.
        if let Some(registry) = CHANNELS.lock().as_mut() {
            registry.shutting_down.remove(&runner_id);
        }
    }

    // A concurrent `shutdown_device` for the same device may still be joining. This call
    // promises the runners are gone once it returns, so wait that one out too.
    wait_for_device_shutdown(device_id);
}

/// What a close does with the service it takes out of its runner.
#[derive(Clone, Copy, Debug)]
enum Release {
    /// Drops it, freeing what it holds.
    Drop,
    /// Leaks it. The process is exiting and frees everything anyway, while a drop would run the
    /// runtime's teardown as its libraries are being torn down too.
    Leak,
    /// Drops it and frees its place, so the next handle starts it anew.
    Reset,
}

impl Release {
    /// Takes the service `type_id` out of `services`, leaving it closed unless it is reset.
    fn take_from(
        self,
        services: &mut HashMap<TypeId, ServiceSlot>,
        type_id: TypeId,
    ) -> Option<ServiceSlot> {
        match self {
            Release::Drop | Release::Leak => services.insert(type_id, ServiceSlot::Closed),
            Release::Reset => services.remove(&type_id),
        }
    }
}

/// Closes `S` on `device_id` as the process exits, waiting up to `timeout` for its runner: the
/// work queued ahead of the close runs, later calls are refused, and the service is leaked
/// rather than dropped.
fn close_at_exit<S: DeviceService>(
    device_id: DeviceId,
    timeout: Duration,
) -> Result<(), ServiceCloseError> {
    close_service_of::<S>(device_id, Release::Leak, timeout)
}

fn close_service_of<S: DeviceService>(
    device_id: DeviceId,
    release: Release,
    timeout: Duration,
) -> Result<(), ServiceCloseError> {
    let runner_id = RunnerId {
        device: device_id,
        stage: S::stage(),
    };
    close_service(runner_id, TypeId::of::<S>(), release, timeout)
}

/// Drops `S` on `device_id` and forgets it, so the next handle starts it anew, waiting up to
/// `timeout` for its runner to reach the release.
fn release_service_of<S: DeviceService>(
    device_id: DeviceId,
    timeout: Duration,
) -> Result<(), ServiceCloseError> {
    let runner_id = RunnerId {
        device: device_id,
        stage: S::stage(),
    };
    let type_id = TypeId::of::<S>();
    // Forgotten first, so the next handle starts the service rather than reaching this one.
    let cached = CHANNELS
        .lock()
        .as_mut()
        .and_then(|registry| registry.channels.remove(&(runner_id, type_id)));
    drop(cached);
    close_service(runner_id, type_id, Release::Reset, timeout)
}

/// Closes the service `type_id` on `runner_id` as `release` says, though clients of it remain,
/// waiting up to `timeout` for the runner to reach the close.
///
/// The close is one more task on the runner, so everything queued ahead of it runs first, and
/// unless the service is reset, every call queued after it is answered [`CallError::closed`]:
/// no caller is left waiting. The runner keeps serving its other services, which may belong to
/// another runtime on a colliding [`DeviceId`]. A runner never started, or already gone, has
/// nothing to close.
fn close_service(
    runner_id: RunnerId,
    type_id: TypeId,
    release: Release,
    timeout: Duration,
) -> Result<(), ServiceCloseError> {
    let client = match RUNNERS
        .lock()
        .as_ref()
        .and_then(|runners| runners.get(&runner_id))
    {
        Some(runner) => runner.client.clone(),
        None => return Ok(()),
    };
    if is_device_runner_thread(&runner_id) {
        return remove_service(type_id, release);
    }

    let (sender, recv) = oneshot::channel();
    let close = move || {
        let _ = sender.send(remove_service(type_id, release));
    };
    if client.enqueue(close).is_err() {
        return Ok(());
    }
    client.flush();
    match recv.recv_timeout(timeout) {
        Ok(closed) => closed,
        Err(oneshot::RecvTimeoutError::Disconnected) => Ok(()),
        Err(oneshot::RecvTimeoutError::Timeout) => Err(ServiceCloseError::new(std::format!(
            "device runner {runner_id:?} did not reach the close within {timeout:?}"
        ))),
    }
}

/// Takes the service `type_id` out of this runner thread and releases it as `release` says.
fn remove_service(type_id: TypeId, release: Release) -> Result<(), ServiceCloseError> {
    let open = STATES.with(|states| match states.try_borrow_mut() {
        Ok(mut map) => Ok(release.take_from(&mut map, type_id)),
        Err(_) => Err(ServiceCloseError::new(
            "a service cannot be closed from inside a call on its own runner".into(),
        )),
    })?;
    // Released once the map is: dropping a service may call another one on this thread.
    match release {
        Release::Drop | Release::Reset => drop(open),
        Release::Leak => core::mem::forget(open),
    }
    Ok(())
}

/// Waits for `thread` to exit, giving up after [`SHUTDOWN_JOIN_TIMEOUT`].
///
/// `JoinHandle::join` has no timed variant, hence the poll on `is_finished`.
fn join_runner(runner_id: RunnerId, thread: std::thread::JoinHandle<()>) {
    let start = std::time::Instant::now();
    let mut yields: u32 = 0;

    while !thread.is_finished() {
        if start.elapsed() >= SHUTDOWN_JOIN_TIMEOUT {
            log::warn!(
                "Device runner {runner_id:?} did not stop within {SHUTDOWN_JOIN_TIMEOUT:?}, \
                 leaking the thread. Something still holds a client for it: a task parked in \
                 another device's unflushed queue, or two runners shutting each other down."
            );
            return;
        }

        if yields < SHUTDOWN_JOIN_YIELD_BUDGET {
            std::thread::yield_now();
            yields += 1;
        } else {
            std::thread::sleep(SHUTDOWN_JOIN_POLL);
        }
    }

    if thread.join().is_err() {
        log::warn!("Device runner {runner_id:?} panicked during shutdown");
    }
}

/// Blocks while any runner of `device_id` is still being wound down, by this call or a
/// concurrent one. Bounded by the same timeout as the join it is waiting on, doubled so a
/// timing-out joiner gets to clear its own mark first.
fn wait_for_device_shutdown(device_id: DeviceId) {
    let start = std::time::Instant::now();

    loop {
        let pending = CHANNELS.lock().as_ref().is_some_and(|registry| {
            registry
                .shutting_down
                .iter()
                .any(|runner_id| runner_id.device == device_id)
        });

        if !pending {
            return;
        }

        if start.elapsed() >= SHUTDOWN_JOIN_TIMEOUT * 2 {
            log::warn!(
                "A concurrent shutdown of {device_id:?} is still in flight after \
                 {SHUTDOWN_JOIN_TIMEOUT:?}, returning anyway."
            );
            return;
        }

        std::thread::sleep(SHUTDOWN_JOIN_POLL);
    }
}

impl Clone for ChannelDeviceHandle {
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
        }
    }
}

mod task {
    use super::*;
    use core::sync::atomic::{AtomicPtr, Ordering};
    use std::{
        mem::{align_of, size_of},
        panic::{AssertUnwindSafe, catch_unwind},
    };

    /// The maximum size of a closure that can be stored without heap allocation.
    pub const GLOBAL_TASK_MAX_SIZE: usize = 4096;

    /// The maximum size of a closure that can be stored using inlined memory.
    const INLINE_TASK_MAX_SIZE: usize = 48;

    /// One arena slot. `#[repr(C, align(64))]` makes every slot 64-byte
    /// aligned on its own, so the slot alignment does not depend on the layout of any
    /// enclosing type. `GLOBAL_TASK_MAX_SIZE` is a multiple of 64, so there is no
    /// per-slot padding.
    #[repr(C, align(64))]
    pub struct ArenaSlot {
        pub data: [u8; GLOBAL_TASK_MAX_SIZE],
    }

    #[repr(C, align(64))]
    /// A task is how we represent closures in memory without extra allocations.
    ///
    /// It fits in 64 bytes, ensuring multiple threads can initialize tasks at the same time
    /// without causing false sharing.
    pub struct Task {
        // 48 bytes; 64-aligned because it is the first field of a 64-aligned struct.
        data: [u8; INLINE_TASK_MAX_SIZE],
        // 8 bytes (usize/u64 ptr)
        data_large_ptr: AtomicPtr<u8>,
        // 8 bytes (usize/u64 ptr)
        fn_ptr: fn(&mut Task),
    }

    const _: () = {
        // ArenaSlot is 4096 bytes and 64-aligned on its own.
        assert!(core::mem::size_of::<ArenaSlot>() == GLOBAL_TASK_MAX_SIZE);
        // `Task::data` lives at offset 0 of a 64-aligned 64-byte struct, which is
        // what lets the router assume the inline slot has `SLOT_ALIGN`-byte alignment.
        assert!(core::mem::size_of::<Task>() == 64);
        assert!(core::mem::align_of::<Task>() == core::mem::align_of::<ArenaSlot>());
        assert!(core::mem::offset_of!(Task, data) == 0);
    };

    /// Holds the panic of a task nobody waits on for the next call that waits on this runner
    /// ([`answer_with_unanswered_panic`](super::answer_with_unanswered_panic)), logged as it
    /// happens. Where one is already held, this one is logged and dropped: the first is the
    /// cause the caller needs.
    ///
    /// A dropped payload is dropped under `catch_unwind` too: a payload whose `Drop` panics would
    /// otherwise unwind out of the runner thread and end it, leaving every task queued behind
    /// it, and every caller waiting on one, waiting forever. A payload that panics again as it
    /// drops is leaked rather than dropped a second time. A held payload drops on the caller's
    /// thread, as any panic a call answers with does.
    fn hold_panic(payload: Box<dyn core::any::Any + Send>) {
        let error = CallError::from_panic(payload);
        log::warn!(
            "a task nobody waits on panicked; the next call that waits answers with it: {error:?}"
        );
        let Some(error) = UNANSWERED_PANIC.with_borrow_mut(|held| match held {
            None => {
                *held = Some(error);
                None
            }
            Some(_) => Some(error),
        }) else {
            return;
        };
        if let Err(again) = catch_unwind(AssertUnwindSafe(move || drop(error))) {
            log::warn!("dropping the payload of a task's panic panicked too; leaking it");
            core::mem::forget(again);
        }
    }

    impl Task {
        pub fn new(large_data_ptr: *mut u8) -> Self {
            Self {
                data: [0u8; INLINE_TASK_MAX_SIZE],
                data_large_ptr: AtomicPtr::new(large_data_ptr),
                fn_ptr: |_| {},
            }
        }

        /// Store `func` in the inline slot, the arena slot, or on the heap depending on
        /// its size and alignment. Both checks are required: writing into a slot whose
        /// alignment is smaller than `align_of::<F>()` would produce a misaligned
        /// `ptr::write` (UB). The boxed fallback uses `Box::new`, whose allocation
        /// satisfies any alignment.
        pub fn init<F: FnOnce() + Send + 'static>(&mut self, func: F) {
            let fits_inline = size_of::<F>() <= INLINE_TASK_MAX_SIZE
                && align_of::<F>() <= align_of::<ArenaSlot>();
            let fits_arena = size_of::<F>() <= GLOBAL_TASK_MAX_SIZE
                && align_of::<F>() <= align_of::<ArenaSlot>();

            if fits_inline {
                // SAFETY: size + align checked above, read back exactly once by fn_ptr.
                unsafe { std::ptr::write(self.data.as_mut_ptr() as *mut F, func) };
                self.fn_ptr = |task| {
                    // SAFETY: Paired with the ptr::write to data above.
                    let f = unsafe { std::ptr::read(task.data.as_mut_ptr() as *mut F) };
                    if let Err(payload) = catch_unwind(AssertUnwindSafe(f)) {
                        hold_panic(payload);
                    }
                };
            } else if fits_arena {
                // SAFETY: size + align checked above, read back exactly once by fn_ptr.
                unsafe {
                    std::ptr::write(self.data_large_ptr.load(Ordering::Relaxed) as *mut F, func)
                };
                self.fn_ptr = |task| {
                    // SAFETY: Paired with the ptr::write to data_large_ptr above.
                    let f = unsafe {
                        std::ptr::read(task.data_large_ptr.load(Ordering::Relaxed) as *mut F)
                    };
                    if let Err(payload) = catch_unwind(AssertUnwindSafe(f)) {
                        hold_panic(payload);
                    }
                };
            } else {
                // Size or alignment exceeds both slots. Heap-allocate to get a
                // properly-aligned, pointer-sized handle, then recurse as an inline
                // task (the Box is a pointer so it trivially fits inline).
                let boxed: Box<dyn FnOnce() + Send> = Box::new(func);
                self.init(boxed);
            }
        }

        /// Runs the task.
        ///
        /// A panic in the task never unwinds out of this call: the runner thread outlives
        /// every task it runs, so nothing queued behind a panic is left unanswered.
        ///
        /// The task must be initialized and run only once per initialization.
        /// Tasks must run, otherwise we will create memory leaks since we don't
        /// drop tasks that aren't executed.
        pub fn run(&mut self) {
            (self.fn_ptr)(self)
        }
    }
}

/// A normal channel implementation, use for debugging.
#[allow(dead_code)]
mod normal_channel {
    use super::RunnerId;
    use crate::device::handle::CallError;
    use alloc::boxed::Box;
    use std::sync::mpsc::SyncSender;

    /// Buffer size for the command channel.
    pub const CHANNEL_MAX_TASK: usize = 32;

    /// The client-side handle used to enqueue tasks.
    pub struct DeviceClient {
        state: SyncSender<Box<dyn FnOnce() + Send + 'static>>,
        runner_id: RunnerId,
    }

    impl Clone for DeviceClient {
        fn clone(&self) -> Self {
            Self {
                state: self.state.clone(),
                runner_id: self.runner_id,
            }
        }
    }

    impl DeviceClient {
        /// Gets the device id associated to the channel.
        pub fn runner_id(&self) -> &RunnerId {
            &self.runner_id
        }
        /// Creates a new channel and spawns a server thread to process it.
        pub fn new<I: FnOnce() + Send + 'static>(
            runner_id: RunnerId,
            init: I,
        ) -> (Self, std::thread::JoinHandle<()>) {
            let (sender, recv) = std::sync::mpsc::sync_channel::<Box<dyn FnOnce() + Send + 'static>>(
                CHANNEL_MAX_TASK,
            );

            let thread = std::thread::spawn(move || {
                init();
                // `Err` means every sender is gone and the queue is drained:
                // no task can ever arrive again.
                while let Ok(item) = recv.recv() {
                    item()
                }
            });

            (
                Self {
                    state: sender,
                    runner_id,
                },
                thread,
            )
        }

        /// Nothing to do: the server stops once every client is dropped and
        /// the queue is drained.
        pub fn request_shutdown(&self) {}

        /// Atomically reserves a slot in the buffer and writes the task.
        pub fn enqueue<F: FnOnce() + Send + 'static>(&self, func: F) -> Result<(), CallError> {
            self.state
                .send(Box::new(func))
                .map_err(|_| CallError::disconnected())
        }

        /// Forces a flush by filling the remaining buffer with no-op tasks.
        pub fn flush(&self) {
            // Nothing to do.
        }
    }
}

/// We implement a custom channel with automatic batching, no locking and
/// no allocation (most of the time, see [`task`] for more details.
mod custom_channel {
    use crate::device::handle::{
        CallError,
        channel::{
            RunnerId,
            task::{ArenaSlot, GLOBAL_TASK_MAX_SIZE, Task},
        },
        placement::{self, ServerPlacement},
    };
    use core::{
        hint::spin_loop,
        sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering},
        time::Duration,
    };
    use std::{
        sync::{Arc, OnceLock},
        thread::Thread,
        vec::Vec,
    };

    /// Maximum number of [`Task`] that can be queued.
    pub const CHANNEL_MAX_TASK: usize = 32;

    /// Number of `spin_loop` iterations before the server starts yielding.
    /// Gives a hot window to absorb back-to-back submits without any syscall.
    const SPIN_BUDGET_SERVER: u32 = 8192;
    /// Number of `thread::yield_now` calls after the spin budget is exhausted,
    /// before the server parks.
    const YIELD_BUDGET_SERVER: u32 = 64;
    /// Longest a parked server waits before it looks at its state again. A
    /// client that fills a buffer wakes it at once, so this bounds only how
    /// late it notices a shutdown, never how late it runs work.
    const PARK_STEP_SERVER: Duration = Duration::from_micros(150);

    /// Number of `spin_loop` iterations on a producer before parking when the
    /// queue is full. Kept short (~2-3 µs) so an immediate buffer swap resolves
    /// without a syscall, while longer server work (such as kernel compilation)
    /// parks waiting producers instead of starving the server thread (#2066, #1910).
    const SPIN_BUDGET_CLIENT: u32 = 256;
    /// Maximum park step for a waiting producer; `Server::fetch` unparks waiting
    /// producers as soon as it swaps in a fresh buffer.
    const PARK_STEP_CLIENT: Duration = Duration::from_millis(1);

    /// The client-side handle used to enqueue tasks.
    pub struct DeviceClient {
        state: Arc<State>,
    }

    impl Clone for DeviceClient {
        fn clone(&self) -> Self {
            Self {
                state: self.state.clone(),
            }
        }
    }

    impl DeviceClient {
        /// Gets the runner id associated to the channel.
        pub fn runner_id(&self) -> &RunnerId {
            &self.state.runner_id
        }
        /// Creates a new channel and spawns a server thread to process it.
        pub fn new<I: FnOnce() + Send + 'static>(
            runner_id: RunnerId,
            init: I,
        ) -> (Self, std::thread::JoinHandle<()>) {
            let mut server = Server::new(runner_id);
            let state = server.state.clone();

            let thread = std::thread::Builder::new()
                .name(std::format!(
                    "DS{}-{}-{}",
                    match runner_id.stage {
                        crate::device::DeviceServiceStage::Upstream => "U",
                        crate::device::DeviceServiceStage::Downstream => "D",
                    },
                    runner_id.device.type_id,
                    runner_id.device.index_id
                ))
                .spawn(move || {
                    init();
                    server.start();
                    super::teardown_runner_thread_locals();
                })
                .unwrap();

            (Self { state }, thread)
        }

        /// Signals the server to run any remaining tasks and stop once every
        /// client is dropped. Queued tasks may themselves hold clients, so the
        /// server keeps draining until the last one is gone.
        pub fn request_shutdown(&self) {
            self.state.shutdown.store(true, Ordering::Release);
        }

        /// Atomically reserves a slot in the buffer and writes the task.
        pub fn enqueue<F: FnOnce() + Send + 'static>(&self, func: F) -> Result<(), CallError> {
            let mut idle_count: u32 = 0;
            loop {
                // Claim a slot only when one looks free. While the queue is full, waiting
                // clients then only read the index, so its cache line stays shared until the
                // server resets it, instead of every client writing it on every iteration and
                // pulling the line, which `enqueued_count` and `queue_ptr` share, away from the
                // server and from each other.
                if (self.state.available_index.load(Ordering::Relaxed) as usize) < CHANNEL_MAX_TASK
                {
                    let index = self.state.available_index.fetch_add(1, Ordering::Acquire) as usize;
                    if index < CHANNEL_MAX_TASK {
                        self.state.init_task_at(index, func);
                        self.state.enqueued(1);
                        return Ok(());
                    }
                }

                // The queue is full; spin briefly for an imminent buffer swap, then park until
                // `Server::fetch` swaps buffers and unparks waiting producers.
                if idle_count < SPIN_BUDGET_CLIENT {
                    spin_loop();
                    idle_count += 1;
                } else {
                    self.state.park_client();
                }
            }
        }

        /// Forces a flush by filling the remaining buffer with no-op tasks.
        pub fn flush(&self) {
            self.state.pad_with_noops();
        }
    }

    struct State {
        /// Pointer to the current active queue buffer.
        ///
        /// Written by the server thread (Release) after swapping buffers,
        /// read by client threads (Acquire) before writing tasks.
        queue_ptr: AtomicPtr<Task>,
        /// Next available index for writing.
        available_index: AtomicU32,
        /// Number of tasks successfully written and ready for processing.
        enqueued_count: AtomicU32,
        /// Set by [`DeviceClient::request_shutdown`]; the server winds down
        /// once it is set and every client is dropped.
        shutdown: AtomicBool,
        /// The server's thread, which a client unparks when it fills a buffer.
        server: OnceLock<Thread>,
        /// Whether the server is parked, or about to be ([`Server::park`]).
        parked: AtomicBool,
        /// Fast-path flag indicating one or more producers are parked waiting for a buffer swap.
        has_waiting_clients: AtomicBool,
        /// Producers parked on a full buffer, woken by [`Server::fetch`] after resetting
        /// `available_index`.
        client_waiters: crate::sync::Mutex<Vec<Thread>>,
        /// The CPU the client that last filled a buffer ran on, which the server follows to its
        /// last-level cache ([`ServerPlacement`]).
        issuer_cpu: AtomicU32,
        /// The runner id (for debugging purposes).
        runner_id: RunnerId,
    }

    impl State {
        /// Fills the rest of the current queue with no-op tasks so a partially
        /// filled buffer reaches [`CHANNEL_MAX_TASK`] and the server swaps it in.
        ///
        /// Both sides of the protocol go through here, [`DeviceClient::flush`] and
        /// [`Server::try_shutdown`], so the two copies cannot drift apart.
        ///
        /// `inline` keeps the client side, which is on the submit path, exactly as it was
        /// when the body was spelled out in [`DeviceClient::flush`].
        #[inline]
        fn pad_with_noops(&self) {
            let index_start =
                self.available_index
                    .fetch_add(CHANNEL_MAX_TASK as u32, Ordering::Acquire) as usize;

            // The queue is already flushed.
            if index_start >= CHANNEL_MAX_TASK {
                return;
            }

            // We clamp the number of no-op to the required amount.
            //
            // # Notes
            //
            // index_end != index_start + CHANNEL_MAX_TASK;
            let index_end = CHANNEL_MAX_TASK;

            for index in index_start..index_end {
                self.init_task_at(index, || ());
            }

            let actual_added = index_end - index_start;
            self.enqueued(actual_added as u32);
        }

        /// Counts `tasks` more written tasks, and wakes a parked server when
        /// they fill the buffer: the one moment it has work to run.
        fn enqueued(&self, tasks: u32) {
            let count = self.enqueued_count.fetch_add(tasks, Ordering::SeqCst) + tasks;
            if count as usize >= CHANNEL_MAX_TASK {
                self.issuer_cpu
                    .store(placement::current_cpu(), Ordering::Relaxed);
            }
            if count as usize >= CHANNEL_MAX_TASK
                && self.parked.load(Ordering::SeqCst)
                && let Some(server) = self.server.get()
            {
                server.unpark();
            }
        }

        /// Initializes the task at `index` in the current queue with `func`.
        /// Exclusive access per slot is guaranteed by `available_index.fetch_add`.
        fn init_task_at<F: FnOnce() + Send + 'static>(&self, index: usize, func: F) {
            assert!(index < CHANNEL_MAX_TASK, "task index {index} out of bounds");
            // SAFETY: queue_ptr points to a valid buffer of CHANNEL_MAX_TASK tasks,
            // bounds checked above, and the &mut doesn't escape.
            unsafe { &mut *self.queue_ptr.load(Ordering::Acquire).add(index) }.init(func);
        }

        /// Parks a producer blocked on a full buffer until [`Server::fetch`] swaps in an empty
        /// buffer (or [`PARK_STEP_CLIENT`] elapses).
        ///
        /// `has_waiting_clients` is raised under `client_waiters` before re-reading
        /// `available_index` with `SeqCst`, pairing with `Server::fetch` storing
        /// `available_index = 0` (`SeqCst`) before reading `has_waiting_clients` (`SeqCst`).
        fn park_client(&self) {
            {
                let mut waiters = self.client_waiters.lock();
                self.has_waiting_clients.store(true, Ordering::SeqCst);
                if (self.available_index.load(Ordering::SeqCst) as usize) < CHANNEL_MAX_TASK {
                    if waiters.is_empty() {
                        self.has_waiting_clients.store(false, Ordering::SeqCst);
                    }
                    return;
                }
                let current = std::thread::current();
                if !waiters.iter().any(|thread| thread.id() == current.id()) {
                    waiters.push(current);
                }
            }
            std::thread::park_timeout(PARK_STEP_CLIENT);
        }

        /// Drains and unparks every producer waiting for a fresh client buffer.
        fn wake_waiting_clients(&self) {
            let waiters = {
                let mut guard = self.client_waiters.lock();
                self.has_waiting_clients.store(false, Ordering::SeqCst);
                core::mem::take(&mut *guard)
            };
            for thread in waiters {
                thread.unpark();
            }
        }
    }

    /// Owns a task buffer and its associated large-closure arena.
    struct TaskBuffer {
        tasks: Vec<Task>,
        _arena: Vec<ArenaSlot>,
    }

    impl TaskBuffer {
        fn new() -> Self {
            let mut arena: Vec<ArenaSlot> =
                Vec::from_iter((0..CHANNEL_MAX_TASK).map(|_| ArenaSlot {
                    data: [0u8; GLOBAL_TASK_MAX_SIZE],
                }));

            let arena_ptr = arena.as_mut_ptr() as *mut u8;
            let tasks = Vec::from_iter((0..CHANNEL_MAX_TASK).map(|index| {
                // SAFETY: Each task owns a non-overlapping `ArenaSlot` region.
                Task::new(unsafe { arena_ptr.add(index * GLOBAL_TASK_MAX_SIZE) })
            }));
            Self {
                tasks,
                _arena: arena,
            }
        }
    }

    /// The server-side runner that processes tasks.
    struct Server {
        state: Arc<State>,
        /// Index into `buffers`: which buffer clients are currently writing to.
        client_buf: usize,
        buffers: [TaskBuffer; 2],
        ready_to_execute: bool,
        /// The last-level cache this thread is kept under, following the client's.
        placement: ServerPlacement,
    }

    impl Server {
        fn new(runner_id: RunnerId) -> Self {
            let mut buffers = [TaskBuffer::new(), TaskBuffer::new()];

            let state = Arc::new(State {
                queue_ptr: AtomicPtr::new(buffers[0].tasks.as_mut_ptr()),
                available_index: AtomicU32::new(0),
                enqueued_count: AtomicU32::new(0),
                shutdown: AtomicBool::new(false),
                server: OnceLock::new(),
                parked: AtomicBool::new(false),
                has_waiting_clients: AtomicBool::new(false),
                client_waiters: crate::sync::Mutex::new(Vec::new()),
                issuer_cpu: AtomicU32::new(placement::UNKNOWN_CPU),
                runner_id,
            });

            Self {
                state,
                client_buf: 0,
                buffers,
                ready_to_execute: false,
                placement: ServerPlacement::default(),
            }
        }

        /// Main execution loop for the device thread.
        fn start(&mut self) {
            // Before the first park, which only this thread can end early.
            let _ = self.state.server.set(std::thread::current());
            let mut idle_count: u32 = 0;
            loop {
                if self.ready_to_execute {
                    self.execute_tasks();
                    idle_count = 0;
                }

                let queue_size = self.state.enqueued_count.load(Ordering::Acquire) as usize;

                if queue_size >= CHANNEL_MAX_TASK {
                    self.fetch();
                    idle_count = 0;
                    continue;
                }

                if idle_count < SPIN_BUDGET_SERVER {
                    spin_loop();
                } else {
                    // Past the hot window, so this costs nothing on the fast
                    // path. A strong count of one means this server owns the
                    // only reference to the state: every client is gone and no
                    // new task can arrive.
                    if (self.state.shutdown.load(Ordering::Acquire)
                        || Arc::strong_count(&self.state) == 1)
                        && self.try_shutdown()
                    {
                        return;
                    }
                    if idle_count < SPIN_BUDGET_SERVER + YIELD_BUDGET_SERVER {
                        std::thread::yield_now();
                    } else {
                        self.park();
                    }
                }
                idle_count = idle_count.saturating_add(1);
            }
        }

        /// Parks the server thread until a client fills a buffer, or for
        /// [`PARK_STEP_SERVER`] at most.
        ///
        /// A sleep of fixed length here put the server to sleep through a burst
        /// of work: a host that submits a few kernels, waits on them, then submits
        /// again finds the server asleep each time, and each buffer it fills waits
        /// out the rest of the sleep. Parked, the server runs it as soon as the
        /// client that filled it says so ([`State::enqueued`]).
        ///
        /// # Notes
        ///
        /// The flag is raised before the queue is read, and the client reads the
        /// flag after it counts its task, both sequentially consistent: either
        /// the server sees the full queue and does not park, or the client sees
        /// the flag and unparks it. An unpark that lands before the park is kept
        /// by the thread and ends the park at once.
        fn park(&self) {
            self.state.parked.store(true, Ordering::SeqCst);
            if (self.state.enqueued_count.load(Ordering::SeqCst) as usize) < CHANNEL_MAX_TASK {
                std::thread::park_timeout(PARK_STEP_SERVER);
            }
            self.state.parked.store(false, Ordering::SeqCst);
        }

        /// Winds the server down once no more work can arrive.
        ///
        /// Returns `true` when this server holds the last reference to its state
        /// and the queue is empty, meaning the thread can stop. Otherwise pads the
        /// buffer with no-ops exactly like a client flush so the main loop executes
        /// what is queued, and returns `false`. Queued tasks may hold client clones,
        /// which is why draining must happen before the strong count can reach one.
        ///
        /// # Notes
        ///
        /// The strong count is read *before* `enqueued_count`, and that order is
        /// load-bearing. Once the count is one there is no producer left and none can
        /// appear, which is what makes the queue read that follows authoritative.
        /// Reading the queue first would let the last client enqueue a task and drop
        /// its handle in between the two loads: the server would see a stale empty
        /// queue next to a fresh count of one and exit with a written-but-never-run
        /// task, leaking it and everything it captured (see [`Task::run`]).
        fn try_shutdown(&mut self) -> bool {
            let is_last_ref = Arc::strong_count(&self.state) == 1;

            if is_last_ref {
                // `Arc::strong_count` is a relaxed load. This fence pairs with the
                // release on the last client's `Arc` drop, so every task those
                // clients wrote is visible to the `enqueued_count` load below.
                core::sync::atomic::fence(Ordering::Acquire);
            }

            if self.state.enqueued_count.load(Ordering::Acquire) > 0 {
                self.state.pad_with_noops();
                return false;
            }

            is_last_ref
        }

        fn execute_tasks(&mut self) {
            let server_buf = 1 - self.client_buf;
            for task in &mut self.buffers[server_buf].tasks {
                task.run();
            }
            self.ready_to_execute = false;
        }

        /// Swaps the client and server buffers, allowing the client to start
        /// filling the next buffer while the server processes the current one.
        fn fetch(&mut self) {
            self.placement
                .follow(self.state.issuer_cpu.load(Ordering::Relaxed));
            self.client_buf = 1 - self.client_buf;

            self.state.queue_ptr.store(
                self.buffers[self.client_buf].tasks.as_mut_ptr(),
                Ordering::Release,
            );

            self.ready_to_execute = true;

            // Reset indices for the new client buffer
            self.state.enqueued_count.store(0, Ordering::SeqCst);

            // This is what is used for the spin loop on the client size.
            //
            // It is very important to be the last thing to reset.
            self.state.available_index.store(0, Ordering::SeqCst);

            if self.state.has_waiting_clients.load(Ordering::SeqCst) {
                self.state.wake_waiting_clients();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::device::handle::DeviceFixture;
    use crate::device::handle::{CallResultExt, DeviceHandle};
    // Only the `cfg(not(miri))` flushing test uses this.
    #[cfg(not(miri))]
    use crate::device::handle::channel::custom_channel::CHANNEL_MAX_TASK;

    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    // A mock service to track state changes and initialization
    struct MockService {
        counter: usize,
        id: DeviceId,
    }

    impl DeviceService for MockService {
        fn init(id: DeviceId) -> Self {
            Self { counter: 0, id }
        }

        fn utilities(&self) -> ServerUtilitiesHandle {
            Arc::new(())
        }
    }

    /// Set once a [`DownstreamProbe`] drops. Only one test starts that service.
    static DOWNSTREAM_PROBE_DROPPED: AtomicBool = AtomicBool::new(false);

    /// A downstream service that records its drop.
    struct DownstreamProbe;

    impl DeviceService for DownstreamProbe {
        fn init(_id: DeviceId) -> Self {
            Self
        }

        fn utilities(&self) -> ServerUtilitiesHandle {
            Arc::new(())
        }
    }

    impl Drop for DownstreamProbe {
        fn drop(&mut self) {
            DOWNSTREAM_PROBE_DROPPED.store(true, Ordering::SeqCst);
        }
    }

    /// An upstream service holding a client of the downstream service on its device.
    struct UpstreamService {
        downstream: Option<DeviceHandle<DownstreamProbe, ChannelDeviceHandle>>,
    }

    impl DeviceService for UpstreamService {
        fn init(_id: DeviceId) -> Self {
            Self { downstream: None }
        }

        fn utilities(&self) -> ServerUtilitiesHandle {
            Arc::new(())
        }

        fn stage() -> DeviceServiceStage {
            DeviceServiceStage::Upstream
        }
    }

    /// A [`MockService`] handle on a device of its own, whose runner is shut down when
    /// the returned value drops.
    fn mock_fixture() -> DeviceFixture<DeviceHandle<MockService, ChannelDeviceHandle>> {
        DeviceFixture::new(
            DeviceHandle::<MockService, ChannelDeviceHandle>::new,
            shutdown_device,
        )
    }

    #[test]
    fn test_basic_execution_and_state_persistence() {
        let handle = mock_fixture();

        // Task 1: Increment the counter
        let res = handle
            .submit_blocking(|state| {
                state.counter += 1;
                state.counter
            })
            .unwrap();

        // Task 2: Increment again to ensure it's the same state instance
        let res2 = handle
            .submit_blocking(|state| {
                state.counter += 1;
                state.counter
            })
            .unwrap();

        assert_eq!(res, 1);
        assert_eq!(res2, 2);
    }

    #[test]
    fn test_scoped_tasks_and_lifetimes() {
        let handle = mock_fixture();

        let local_val = 42; // This lives on the test stack

        // Test exclusive_scoped
        let result = handle.exclusive(|| local_val + 8).unwrap();

        assert_eq!(result, 50);

        // Test submit_blocking_scoped
        let result_mut = handle
            .submit_blocking(|state| {
                state.counter = local_val;
                state.counter
            })
            .unwrap();

        assert_eq!(result_mut, 42);
    }

    #[test]
    #[cfg(not(miri))]
    fn test_buffer_flushing_at_limit() {
        let handle = mock_fixture();
        let completed_count = Arc::new(AtomicUsize::new(0));

        // We fill exactly CHANNEL_MAX_TASK
        // The last task should trigger a buffer swap/fetch.
        for _ in 0..CHANNEL_MAX_TASK {
            let counter = Arc::clone(&completed_count);
            handle.submit(move |_| {
                counter.fetch_add(1, Ordering::SeqCst);
            });
        }

        // Wait for tasks to complete. Miri is very slow with this test, so sleeping fails here.
        let _ = handle.submit_blocking(|_| {});

        assert_eq!(completed_count.load(Ordering::SeqCst), 32);
    }

    #[test]
    fn test_manual_flush_for_partial_buffer() {
        let handle = mock_fixture();
        let (tx, rx) = oneshot::channel();

        // Send only 1 task (buffer is not full)
        handle.submit(move |_| {
            tx.send(true).unwrap();
        });

        // This would hang forever if flush() didn't fill the buffer with no-ops
        handle.handle.handle.state.client.flush();

        let received = rx
            .recv_timeout(Duration::from_secs(1))
            .expect("Task was not flushed and processed in time");
        assert!(received);
    }

    /// A task the last client enqueued without flushing still runs before the runner
    /// exits. Nothing but the shutdown drain can execute it: the buffer is partial, so
    /// the main loop never swaps it in on its own.
    #[test]
    fn test_shutdown_drains_a_task_the_last_client_left_queued() {
        let ran = Arc::new(AtomicUsize::new(0));

        {
            let handle = mock_fixture();
            let counter = Arc::clone(&ran);
            handle.submit(move |_state| {
                counter.fetch_add(1, Ordering::SeqCst);
            });
            // The handle drops first, then the fixture's guard shuts the runner down.
        }

        assert_eq!(
            ran.load(Ordering::SeqCst),
            1,
            "the queued task must run before the runner thread exits"
        );
    }

    /// A handle created for a device that was shut down gets a fresh runner with fresh
    /// state, rather than hanging on the old one or reviving it.
    #[test]
    fn test_handle_created_after_shutdown_gets_a_fresh_runner() {
        let device_id = {
            let handle = mock_fixture();
            handle.submit_blocking(|state| state.counter += 1).unwrap();
            handle.device_id()
        };

        let handle = DeviceHandle::<MockService, ChannelDeviceHandle>::new(device_id);
        let counter = handle.submit_blocking(|state| state.counter).unwrap();
        assert_eq!(counter, 0, "the new runner must start from a fresh service");

        drop(handle);
        shutdown_device(device_id);
    }

    #[test]
    fn test_shutdown_drops_a_downstream_service_an_upstream_one_holds() {
        let device_id = crate::device::handle::next_test_device_id();
        DeviceHandle::<UpstreamService, ChannelDeviceHandle>::new(device_id)
            .submit_blocking(move |state| {
                let downstream = DeviceHandle::new(device_id);
                downstream
                    .submit_blocking(|_| {})
                    .expect("the downstream service should start");
                state.downstream = Some(downstream);
            })
            .expect("the upstream service should run the task");

        shutdown_device(device_id);

        assert!(DOWNSTREAM_PROBE_DROPPED.load(Ordering::SeqCst));
    }

    #[test]
    fn test_closure_captures_are_dropped_after_execution() {
        let handle = mock_fixture();

        // This atomic counter will track how many times our "Spy" is dropped.
        let drop_count = Arc::new(AtomicUsize::new(0));

        struct DropSpy(Arc<AtomicUsize>);
        impl Drop for DropSpy {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let spy = DropSpy(Arc::clone(&drop_count));

        // We capture `spy` in the closure.
        // 1. It is moved into the Task buffer (or a Box if too large).
        // 2. The runner thread's shim uses ptr::read to move it into a local variable.
        // 3. The closure finishes, the local variable goes out of scope, and drop() is called.
        handle
            .submit_blocking(move |_state| {
                // Accessing spy here to ensure it's captured.
                let _ = &spy;
            })
            .expect("Task execution failed");

        // At this point, the blocking call has returned.
        // Because the shim moved the closure and let it go out of scope,
        // the drop count should be exactly 1.
        assert_eq!(
            drop_count.load(Ordering::SeqCst),
            1,
            "Capture was not dropped after execution"
        );
    }

    #[test]
    fn test_large_closure_uses_arena() {
        // Closure captures > 48 bytes (InlineSlot), forcing the arena path.
        let handle = mock_fixture();

        let big_data = [42u8; 128]; // 128 bytes > 48 byte inline limit
        let result = handle
            .submit_blocking(move |_state| {
                // Use big_data to prevent it from being optimized away.
                big_data[0] + big_data[127]
            })
            .unwrap();

        assert_eq!(result, 84);
    }

    #[test]
    fn test_extra_large_closure_uses_box() {
        // Closure captures > 4096 bytes (GLOBAL_TASK_MAX_SIZE), forcing the Box fallback.
        let handle = mock_fixture();

        let huge_data = [7u8; 8192]; // 8KB > 4096 byte arena limit
        let result = handle
            .submit_blocking(move |_state| huge_data[0] + huge_data[8191])
            .unwrap();

        assert_eq!(result, 14);
    }

    #[test]
    fn test_large_closure_drop_is_called() {
        // Verify that Drop runs correctly for closures stored in the arena.
        let handle = mock_fixture();
        let drop_count = Arc::new(AtomicUsize::new(0));

        struct DropSpy {
            counter: Arc<AtomicUsize>,
            _padding: [u8; 128], // Force arena path (> 48 bytes)
        }
        impl Drop for DropSpy {
            fn drop(&mut self) {
                self.counter.fetch_add(1, Ordering::SeqCst);
            }
        }

        let spy = DropSpy {
            counter: Arc::clone(&drop_count),
            _padding: [0; 128],
        };

        handle
            .submit_blocking(move |_state| {
                let _ = &spy;
            })
            .unwrap();

        assert_eq!(drop_count.load(Ordering::SeqCst), 1);
    }

    /// Concurrent callers racing on the same `(DeviceId, TypeId)` must share a single
    /// `S::init` invocation.
    #[test]
    fn test_init_runs_exactly_once_under_contention() {
        use alloc::vec::Vec;
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;
        use std::thread;

        static INIT_CALLS: AtomicUsize = AtomicUsize::new(0);

        struct CountingService;
        impl DeviceService for CountingService {
            fn init(_: DeviceId) -> Self {
                INIT_CALLS.fetch_add(1, Ordering::SeqCst);
                CountingService
            }
            fn utilities(&self) -> ServerUtilitiesHandle {
                Arc::new(())
            }
        }

        INIT_CALLS.store(0, Ordering::SeqCst);

        const THREADS: usize = 4;
        // The fixture's own handle is one of the racing callers, so it is created after
        // `INIT_CALLS` is reset and counts towards the single expected init.
        let fixture = DeviceFixture::new(
            DeviceHandle::<CountingService, ChannelDeviceHandle>::new,
            shutdown_device,
        );
        let device_id = fixture.device_id();

        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::new();
        for _ in 0..THREADS {
            let b = barrier.clone();
            handles.push(thread::spawn(move || {
                b.wait();
                DeviceHandle::<CountingService, ChannelDeviceHandle>::new(device_id)
            }));
        }
        for h in handles {
            let _ = h.join().unwrap();
        }

        assert_eq!(
            INIT_CALLS.load(Ordering::SeqCst),
            1,
            "CountingService::init must run exactly once across {THREADS} racing callers"
        );
    }

    /// If the task panics, `submit_blocking` must return `Err`, drop the
    /// task's captures exactly once, and leave the channel usable.
    #[test]
    fn test_submit_blocking_panic_drops_and_returns_err() {
        let handle = mock_fixture();
        let drop_count = Arc::new(AtomicUsize::new(0));

        struct DropSpy(Arc<AtomicUsize>);
        impl Drop for DropSpy {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let spy = DropSpy(Arc::clone(&drop_count));
        let result = handle.submit_blocking(move |_state| {
            let _ = &spy;
            panic!("boom");
        });

        let err = result.expect_err("panicking task must return Err");
        assert_eq!(
            err.message(),
            Some("boom"),
            "the panic message must be preserved in the CallError"
        );
        assert_eq!(
            drop_count.load(Ordering::SeqCst),
            1,
            "captures must be dropped exactly once on panic"
        );

        // Channel survives: next task still runs.
        let ok = handle.submit_blocking(|state| state.counter).unwrap();
        assert_eq!(ok, 0);
    }

    #[test]
    fn test_spawn_returns_before_the_task_finishes() {
        let handle = mock_fixture();
        let (release, released) = oneshot::channel::<()>();

        let pending =
            handle.spawn(move |_state| released.recv_timeout(Duration::from_secs(5)).is_ok());
        release.send(()).unwrap();

        assert!(pending.join().unwrap(), "the task was never released");
    }

    #[test]
    fn test_spawn_panic_returns_err() {
        let handle = mock_fixture();

        let err = handle
            .spawn(|_state| -> usize { panic!("boom") })
            .join()
            .expect_err("panicking task must return Err");

        assert_eq!(err.message(), Some("boom"));
        let ok = handle.submit_blocking(|state| state.counter).unwrap();
        assert_eq!(ok, 0);
    }

    /// Same guarantees for `exclusive`.
    #[test]
    fn test_exclusive_panic_drops_and_returns_err() {
        let handle = mock_fixture();
        let drop_count = Arc::new(AtomicUsize::new(0));

        struct DropSpy(Arc<AtomicUsize>);
        impl Drop for DropSpy {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let spy = DropSpy(Arc::clone(&drop_count));
        let result: Result<(), _> = handle.exclusive(move || {
            let _ = &spy;
            panic!("boom");
        });

        let err = result.expect_err("panicking task must return Err");
        assert_eq!(
            err.message(),
            Some("boom"),
            "the panic message must be preserved in the CallError"
        );
        assert_eq!(drop_count.load(Ordering::SeqCst), 1);
        let ok = handle.exclusive(|| 7).unwrap();
        assert_eq!(ok, 7);
    }

    /// A.1 — Submit a panic payload as task, capture the payload and return to caller.
    #[test]
    fn test_submit_blocking_preserves_formatted_string_payload() {
        let handle = mock_fixture();

        let result = handle.submit_blocking(|_state| {
            panic!("value {}", 99);
        });

        let err = result.expect_err("panicking task must return Err");
        assert_eq!(err.message(), Some("value 99"));
    }

    /// A.2 — Submit a custom panic payload, capture the payload and return to caller.
    #[test]
    fn test_submit_blocking_preserves_non_string_payload() {
        let handle = mock_fixture();

        #[derive(Debug, PartialEq)]
        struct Boom {
            code: u32,
            what: &'static str,
        }

        let result = handle.submit_blocking(|_state| {
            std::panic::panic_any(Boom {
                code: 7,
                what: "kaboom",
            });
        });

        let err = result.expect_err("panicking task must return Err");
        assert_eq!(err.message(), None, "a non-string payload has no message");
        let payload = err.into_panic().expect("the payload must be preserved");
        let boom = *payload
            .downcast::<Boom>()
            .expect("payload must downcast to the original type");
        assert_eq!(
            boom,
            Boom {
                code: 7,
                what: "kaboom",
            }
        );
    }

    #[test]
    fn test_submit_blocking_preserves_scalar_payload() {
        let handle = mock_fixture();

        let result = handle.submit_blocking(|_state| {
            std::panic::panic_any(42i32);
        });

        let err = result.expect_err("panicking task must return Err");
        assert_eq!(err.message(), None);
        let payload = err.into_panic().expect("the payload must be preserved");
        assert_eq!(
            *payload.downcast::<i32>().expect("payload must be an i32"),
            42
        );
    }

    /// B.1 — A real index-out-of-bounds panic (the symptom from the issue) keeps its
    /// message instead of being erased into a generic error.
    #[test]
    fn test_submit_blocking_preserves_index_out_of_bounds_message() {
        let handle = mock_fixture();

        let result = handle.submit_blocking(|_state| {
            let data = [10u8, 20u8];
            // `black_box` hides the index so the access happens at runtime rather than
            // tripping the const-eval `unconditional_panic` lint.
            let idx = core::hint::black_box(5usize);
            let _ = data[idx];
        });

        let err = result.expect_err("panicking task must return Err");
        let message = err
            .message()
            .expect("an index panic carries a string message");
        assert!(
            message.contains("index out of bounds"),
            "unexpected message: {message}"
        );
    }

    /// B.2 — A real `unwrap()` panic keeps its message (the autotune symptom).
    #[test]
    fn test_submit_blocking_preserves_unwrap_message() {
        let handle = mock_fixture();

        let result = handle.submit_blocking(|_state| {
            let value: Result<(), &str> = Err("nope");
            #[allow(clippy::unnecessary_literal_unwrap)]
            value.unwrap();
        });

        let err = result.expect_err("panicking task must return Err");
        let message = err
            .message()
            .expect("an unwrap panic carries a string message");
        assert!(message.contains("unwrap"), "unexpected message: {message}");
    }

    /// C.1 — The captured payload can re-raise the original panic via `resume_unwind`,
    /// proving it is the genuine payload and not a lossy copy.
    #[test]
    fn test_into_panic_can_be_resumed() {
        let handle = mock_fixture();

        let result = handle.submit_blocking(|_state| {
            panic!("re-raise me");
        });

        let err = result.expect_err("panicking task must return Err");
        assert_eq!(err.message(), Some("re-raise me"));

        let payload = err.into_panic().expect("the payload must be preserved");
        // Re-raise on this thread and catch it again: the round-tripped payload must
        // still hold the original message.
        let recaught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            std::panic::resume_unwind(payload);
        }));
        let payload = recaught.expect_err("resume_unwind must re-panic");
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("re-raise me"),
            "the re-raised panic must carry the original message"
        );
    }

    /// E.1 — `exclusive` preserves a non-string payload just like `submit_blocking`.
    #[test]
    fn test_exclusive_preserves_non_string_payload() {
        let handle = mock_fixture();

        #[derive(Debug, PartialEq)]
        struct Boom {
            code: u32,
            what: &'static str,
        }

        let result: Result<(), _> = handle.exclusive(|| {
            std::panic::panic_any(Boom {
                code: 9,
                what: "exclusive",
            });
        });

        let err = result.expect_err("panicking task must return Err");
        assert_eq!(err.message(), None);
        let payload = err.into_panic().expect("the payload must be preserved");
        let boom = *payload
            .downcast::<Boom>()
            .expect("payload must downcast to the original type");
        assert_eq!(
            boom,
            Boom {
                code: 9,
                what: "exclusive",
            }
        );
    }

    /// E.3 — The runner thread survives repeated panics, each call surfaces its own
    /// payload, and a later normal task still succeeds.
    #[test]
    fn test_channel_survives_repeated_panics_each_preserved() {
        let handle = mock_fixture();

        let first = handle.submit_blocking(|_state| panic!("first"));
        assert_eq!(
            first.expect_err("first panic must return Err").message(),
            Some("first")
        );

        let second = handle.submit_blocking(|_state| panic!("second"));
        assert_eq!(
            second.expect_err("second panic must return Err").message(),
            Some("second")
        );

        // The runner thread is still alive: a normal task runs and returns Ok.
        let counter = handle.submit_blocking(|state| state.counter).unwrap();
        assert_eq!(counter, 0);
    }

    /// 2-E1 — `unwrap_or_resume` re-raises a runner-thread panic as the *original*
    /// panic on the caller (faithful message), and the runner thread survives.
    #[test]
    fn test_unwrap_or_resume_reraises_submit_blocking_panic() {
        let handle = mock_fixture();

        let reraised = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            handle
                .submit_blocking(|_state| {
                    panic!("device boom");
                })
                .unwrap_or_resume()
        }));

        let payload = reraised.expect_err("the original panic must be re-raised at the caller");
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("device boom"),
            "the re-raised panic must carry the original message"
        );

        // The runner thread survived the captured-and-re-raised panic.
        let counter = handle.submit_blocking(|state| state.counter).unwrap();
        assert_eq!(counter, 0);
    }

    /// 2-E2 — `unwrap_or_resume` re-raises a non-string payload from `exclusive`
    /// end to end, preserving the exact payload object.
    #[test]
    fn test_unwrap_or_resume_reraises_exclusive_non_string_payload() {
        let handle = mock_fixture();

        #[derive(Debug, PartialEq)]
        struct Boom {
            code: u32,
            what: &'static str,
        }

        let reraised = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            handle
                .exclusive(|| {
                    std::panic::panic_any(Boom {
                        code: 9,
                        what: "exclusive",
                    });
                })
                .unwrap_or_resume()
        }));

        let payload = reraised.expect_err("the original panic must be re-raised at the caller");
        let boom = *payload
            .downcast::<Boom>()
            .expect("the re-raised payload must be the original object");
        assert_eq!(
            boom,
            Boom {
                code: 9,
                what: "exclusive",
            }
        );
    }

    /// A closure that spills to the arena (size > 48) and carries the maximum arena
    /// alignment (64) must be stored and executed soundly.
    #[test]
    fn test_task_init_arena_aligned_closure() {
        use super::task::{ArenaSlot, GLOBAL_TASK_MAX_SIZE, Task};

        #[repr(align(64))]
        #[derive(Clone, Copy)]
        struct A64 {
            data: [u8; 128],
        }

        // Mirror `TaskBuffer::new`: a 64-aligned 4KB region per slot.
        let mut arena = alloc::boxed::Box::new(ArenaSlot {
            data: [0u8; GLOBAL_TASK_MAX_SIZE],
        });
        let arena_ptr = arena.data.as_mut_ptr();
        let mut task = Task::new(arena_ptr);

        let data = A64 { data: [0xCD; 128] };
        task.init(move || {
            let d = core::hint::black_box(data);
            let _: usize = d.data.iter().map(|&b| b as usize).sum();
        });
        task.run();
    }

    /// A closure whose alignment exceeds the arena slot alignment must take the
    /// boxed fallback.
    #[test]
    fn test_task_init_extremely_over_aligned_closure_uses_box() {
        use super::task::{ArenaSlot, GLOBAL_TASK_MAX_SIZE, Task};

        #[repr(align(256))]
        #[derive(Clone, Copy)]
        struct A256 {
            data: [u8; 256],
        }

        let mut arena = alloc::boxed::Box::new(ArenaSlot {
            data: [0u8; GLOBAL_TASK_MAX_SIZE],
        });
        let arena_ptr = arena.data.as_mut_ptr();
        let mut task = Task::new(arena_ptr);

        let data = A256 { data: [0xAA; 256] };
        task.init(move || {
            let d = core::hint::black_box(data);
            let _: usize = d.data.iter().map(|&b| b as usize).sum();
        });
        task.run();
    }

    /// A service whose drop is observable, for the close tests: each test spells its own type
    /// so the statics are its own.
    macro_rules! observed_service {
        ($name:ident, $dropped:ident) => {
            static $dropped: AtomicBool = AtomicBool::new(false);

            struct $name;

            impl Drop for $name {
                fn drop(&mut self) {
                    $dropped.store(true, Ordering::SeqCst);
                }
            }

            impl DeviceService for $name {
                fn init(_id: DeviceId) -> Self {
                    Self
                }

                fn utilities(&self) -> ServerUtilitiesHandle {
                    Arc::new(())
                }
            }
        };
    }

    /// The exit contract: a close takes the service down though a handle to it remains, and
    /// the handle's later calls are answered as closed instead of reaching it or waiting.
    #[test]
    fn test_close_drops_the_service_and_answers_every_later_call() {
        observed_service!(Closing, DROPPED);
        let handle = DeviceFixture::new(
            DeviceHandle::<Closing, ChannelDeviceHandle>::new,
            shutdown_device,
        );
        handle.submit_blocking(|_| ()).unwrap();

        DeviceHandle::<Closing, ChannelDeviceHandle>::close(handle.device_id()).unwrap();

        assert!(
            DROPPED.load(Ordering::SeqCst),
            "dropped before close returns"
        );
        let refused = handle.submit_blocking(|_| ()).unwrap_err();
        assert!(refused.is_closed(), "{refused:?}");
        handle.submit(|_| unreachable!("a closed service runs nothing"));
        let refused = handle.submit_blocking(|_| ()).unwrap_err();
        assert!(refused.is_closed(), "{refused:?}");
    }

    /// Work queued ahead of a close still runs: the close is one more task on the runner, so
    /// what a thread sent before it is not lost.
    #[test]
    fn test_work_queued_ahead_of_a_close_runs() {
        static RAN: AtomicBool = AtomicBool::new(false);
        let handle = mock_fixture();
        handle.submit(|_| RAN.store(true, Ordering::SeqCst));

        DeviceHandle::<MockService, ChannelDeviceHandle>::close(handle.device_id()).unwrap();

        assert!(RAN.load(Ordering::SeqCst));
    }

    /// Runtimes number their devices alike, so one runner serves several runtimes' services:
    /// closing one runtime's service at exit must leave the others serving.
    #[test]
    fn test_closing_one_service_leaves_the_runner_serving_the_others() {
        observed_service!(Closing, DROPPED);
        let handle = mock_fixture();
        let closing = DeviceHandle::<Closing, ChannelDeviceHandle>::new(handle.device_id());
        closing.submit_blocking(|_| ()).unwrap();

        DeviceHandle::<Closing, ChannelDeviceHandle>::close(handle.device_id()).unwrap();

        assert!(DROPPED.load(Ordering::SeqCst));
        let counted = handle.submit_blocking(|state| {
            state.counter += 1;
            state.counter
        });
        assert_eq!(counted.unwrap(), 1);
    }

    /// A closed service is never started again: its `init` would reach the runtime being torn
    /// down.
    #[test]
    fn test_a_closed_service_is_not_started_again() {
        static STARTED: AtomicBool = AtomicBool::new(false);

        struct Never;

        impl DeviceService for Never {
            fn init(_id: DeviceId) -> Self {
                STARTED.store(true, Ordering::SeqCst);
                Self
            }

            fn utilities(&self) -> ServerUtilitiesHandle {
                Arc::new(())
            }
        }

        let handle = mock_fixture();
        DeviceHandle::<Never, ChannelDeviceHandle>::close(handle.device_id()).unwrap();

        assert!(ChannelDeviceState::init::<Never>(handle.device_id(), None).is_err());
        assert!(!STARTED.load(Ordering::SeqCst));
    }

    /// A close from inside a call to the service it closes is refused rather than taking the
    /// service out from under that call.
    #[test]
    fn test_a_close_inside_the_services_own_call_is_refused() {
        let handle = mock_fixture();
        let device_id = handle.device_id();

        let closed = handle
            .submit_blocking(move |_| {
                DeviceHandle::<MockService, ChannelDeviceHandle>::close(device_id)
            })
            .unwrap();

        assert!(closed.is_err());
        assert!(handle.submit_blocking(|_| ()).is_ok());
    }

    /// A release drops the service on its runner before it returns.
    #[test]
    fn test_release_drops_the_service() {
        observed_service!(Released, DROPPED);
        let handle = mock_fixture();
        let device_id = handle.device_id();
        DeviceHandle::<Released, ChannelDeviceHandle>::new(device_id)
            .submit_blocking(|_| ())
            .unwrap();

        DeviceHandle::<Released, ChannelDeviceHandle>::release(device_id).unwrap();

        assert!(DROPPED.load(Ordering::SeqCst));
    }

    /// Unlike a closed service, a released one is started anew by the next handle to it.
    #[test]
    fn test_a_released_service_starts_again() {
        static STARTS: AtomicUsize = AtomicUsize::new(0);

        struct Restarted;

        impl DeviceService for Restarted {
            fn init(_id: DeviceId) -> Self {
                STARTS.fetch_add(1, Ordering::SeqCst);
                Self
            }

            fn utilities(&self) -> ServerUtilitiesHandle {
                Arc::new(())
            }
        }

        let handle = mock_fixture();
        let device_id = handle.device_id();
        DeviceHandle::<Restarted, ChannelDeviceHandle>::new(device_id)
            .submit_blocking(|_| ())
            .unwrap();
        DeviceHandle::<Restarted, ChannelDeviceHandle>::release(device_id).unwrap();

        let restarted = DeviceHandle::<Restarted, ChannelDeviceHandle>::new(device_id);

        assert!(restarted.submit_blocking(|_| ()).is_ok());
        assert_eq!(STARTS.load(Ordering::SeqCst), 2);
    }

    /// Runtimes number their devices alike, so one runner serves several runtimes' services:
    /// releasing one leaves the others serving, with their state.
    #[test]
    fn test_releasing_one_service_leaves_the_runner_serving_the_others() {
        observed_service!(Released, DROPPED);
        let handle = mock_fixture();
        handle.submit_blocking(|state| state.counter += 1).unwrap();
        DeviceHandle::<Released, ChannelDeviceHandle>::new(handle.device_id())
            .submit_blocking(|_| ())
            .unwrap();

        DeviceHandle::<Released, ChannelDeviceHandle>::release(handle.device_id()).unwrap();

        let counted = handle.submit_blocking(|state| {
            state.counter += 1;
            state.counter
        });
        assert_eq!(counted.unwrap(), 2);
    }

    /// A panic payload whose `Drop` panics with another such payload, `depth` deep.
    struct PanicsAsItDrops(u32);

    impl Drop for PanicsAsItDrops {
        fn drop(&mut self) {
            if self.0 > 0 {
                std::panic::panic_any(PanicsAsItDrops(self.0 - 1));
            }
        }
    }

    /// Submits a task nobody waits on that panics with `payload`, then makes two calls queued
    /// behind it, each bounded so a runner that died fails the test instead of hanging it. A
    /// held payload is leaked here: these payloads panic as they drop.
    fn calls_after_a_panic_of(
        payload: fn() -> PanicsAsItDrops,
    ) -> [Result<usize, std::string::String>; 2] {
        let handle = mock_fixture();
        handle.submit(move |_| std::panic::panic_any(payload()));
        let call = || {
            let caller = (*handle).clone();
            let (answered, answer) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let answer = caller.submit_blocking(|state| state.counter + 1);
                let _ = answered.send(answer.map_err(|error| {
                    let panicked = error.message().is_none() && !error.is_closed();
                    core::mem::forget(error);
                    std::format!("panicked: {panicked}")
                }));
            });
            match answer.recv_timeout(Duration::from_secs(30)) {
                Ok(result) => result,
                Err(_) => Err("the call queued behind the panic was never answered".into()),
            }
        };
        [call(), call()]
    }

    /// The runner outlives a task whose panic payload panics as it drops: the call queued
    /// behind that task answers with the panic, and the call after it is served.
    #[test]
    fn test_a_payload_that_panics_as_it_drops_leaves_the_runner_serving() {
        assert_eq!(
            calls_after_a_panic_of(|| PanicsAsItDrops(1)),
            [Err("panicked: true".into()), Ok(1)]
        );
    }

    /// A payload that panics again as its own panic's payload drops still answers the next call,
    /// and the runner serves the call after it.
    #[test]
    fn test_a_payload_that_keeps_panicking_as_it_drops_leaves_the_runner_serving() {
        assert_eq!(
            calls_after_a_panic_of(|| PanicsAsItDrops(3)),
            [Err("panicked: true".into()), Ok(1)]
        );
    }

    /// A task nobody waits on that panics, as a kernel that panics while it expands, answers the
    /// next call that waits on its device with its own panic, which re-raises at the caller: a
    /// sync or a read after it never reports success. Only the first is held, and the call after
    /// is served as usual.
    #[test]
    fn test_an_unwaited_panic_answers_the_next_waiting_call() {
        let handle = mock_fixture();
        handle.submit(|_| panic!("expansion failed"));
        handle.submit(|_| panic!("a later failure"));

        let answered = handle.submit_blocking(|state| state.counter + 1);
        let error = answered.expect_err("the call after an unwaited panic must not succeed");
        assert_eq!(error.message(), Some("expansion failed"));

        let reraised = std::panic::catch_unwind(AssertUnwindSafe(|| {
            handle.submit_blocking(|_| ()).unwrap_or_resume();
        }));
        assert!(reraised.is_ok(), "only the first unwaited panic is held");

        handle.submit(|_| panic!("expansion failed again"));
        let reraised = std::panic::catch_unwind(AssertUnwindSafe(|| {
            handle.submit_blocking(|_| ()).unwrap_or_resume();
        }))
        .expect_err("unwrap_or_resume re-raises the held panic at the caller");
        assert_eq!(
            reraised.downcast_ref::<&str>(),
            Some(&"expansion failed again")
        );

        assert_eq!(
            handle.submit_blocking(|state| state.counter + 1).ok(),
            Some(1)
        );
    }

    /// A spawned call answers with an unwaited panic queued before it, as a blocking one does.
    #[test]
    fn test_an_unwaited_panic_answers_a_spawned_call() {
        let handle = mock_fixture();
        handle.submit(|_| panic!("expansion failed"));
        let error = handle
            .spawn(|state| state.counter + 1)
            .join()
            .expect_err("the spawned call after an unwaited panic must not succeed");
        assert_eq!(error.message(), Some("expansion failed"));
    }

    /// Many clients submitting at once, most of them waiting on a full queue: every task
    /// still gets a slot of its own and runs exactly once.
    #[test]
    #[cfg(not(miri))]
    fn test_contended_submits_each_run_once() {
        const THREADS: usize = 8;
        const TASKS: usize = 1000;

        let handle = mock_fixture();
        let runs = Arc::new(
            (0..THREADS * TASKS)
                .map(|_| AtomicUsize::new(0))
                .collect::<Vec<_>>(),
        );

        std::thread::scope(|s| {
            for thread in 0..THREADS {
                let handle = &handle;
                let runs = &runs;
                s.spawn(move || {
                    for task in 0..TASKS {
                        let runs = Arc::clone(runs);
                        handle.submit(move |_| {
                            runs[thread * TASKS + task].fetch_add(1, Ordering::SeqCst);
                        });
                    }
                });
            }
        });
        let _ = handle.submit_blocking(|_| {});

        for (index, count) in runs.iter().enumerate() {
            assert_eq!(count.load(Ordering::SeqCst), 1, "task {index}");
        }
    }

    #[test]
    fn test_start_failure_non_string_panic_uses_fallback_message() {
        let error = StartFailure::Panicked(CallError::from_panic(Box::new(42u32)))
            .into_creation_error::<MockService>();
        let debug = std::format!("{error:?}");
        assert!(
            debug.contains("a payload that is not a string"),
            "unexpected creation error: {debug}"
        );
    }

    #[test]
    fn test_insert_utilities_panic_returns_error_and_leaves_other_services_serving() {
        struct PanickingUtilitiesService;

        impl DeviceService for PanickingUtilitiesService {
            fn init(_device_id: DeviceId) -> Self {
                Self
            }

            fn utilities(&self) -> ServerUtilitiesHandle {
                panic!("utilities failed");
            }
        }

        let handle = mock_fixture();
        let error = DeviceHandle::<PanickingUtilitiesService, ChannelDeviceHandle>::insert(
            handle.device_id(),
            PanickingUtilitiesService,
        )
        .err()
        .expect("inserting a service whose utilities panics should fail");

        let debug = std::format!("{error:?}");
        assert!(
            debug.contains("utilities failed"),
            "unexpected creation error: {debug}"
        );
        assert_eq!(handle.submit_blocking(|state| state.counter).unwrap(), 0);
    }

    #[test]
    fn test_start_panic_payload_drops_after_channels_lock_is_released() {
        struct ReenteringDropPayload(DeviceId);

        impl Drop for ReenteringDropPayload {
            fn drop(&mut self) {
                let _ = DeviceHandle::<MockService, ChannelDeviceHandle>::new(self.0);
            }
        }

        struct ReenteringStartPanicService;

        impl DeviceService for ReenteringStartPanicService {
            fn init(device_id: DeviceId) -> Self {
                std::panic::panic_any(ReenteringDropPayload(device_id));
            }

            fn utilities(&self) -> ServerUtilitiesHandle {
                Arc::new(())
            }
        }

        let handle = mock_fixture();
        let device_id = handle.device_id();
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = ChannelDeviceState::init::<ReenteringStartPanicService>(device_id, None);
            let _ = done.send(result.err().map(|error| std::format!("{error:?}")));
        });

        let debug = finished
            .recv_timeout(Duration::from_secs(5))
            .expect("dropping a start panic payload should not deadlock on CHANNELS")
            .expect("starting a panicking service should return an error");
        assert!(
            debug.contains("a payload that is not a string"),
            "unexpected creation error: {debug}"
        );
        assert_eq!(handle.submit_blocking(|state| state.counter).unwrap(), 0);
    }

    /// Regression test for #1981: a service whose `Drop` accesses a thread-local initialized
    /// *after* `STATES` on the runner thread must not panic with `AccessError` when the runner
    /// winds down.
    #[test]
    fn test_runner_shutdown_drops_services_while_later_thread_locals_are_alive() {
        std::thread_local! {
            static LATE_TLS: RefCell<usize> = const { RefCell::new(0) };
        }

        static DROP_OBSERVED_TLS: AtomicUsize = AtomicUsize::new(0);

        struct LateTlsService;

        impl DeviceService for LateTlsService {
            fn init(_id: DeviceId) -> Self {
                Self
            }

            fn utilities(&self) -> ServerUtilitiesHandle {
                Arc::new(())
            }
        }

        impl Drop for LateTlsService {
            fn drop(&mut self) {
                let observed = LATE_TLS
                    .try_with(|cell| *cell.borrow())
                    .expect("LATE_TLS must still be alive when DeviceService drops");
                DROP_OBSERVED_TLS.store(observed, Ordering::SeqCst);
            }
        }

        {
            let handle = DeviceFixture::new(
                DeviceHandle::<LateTlsService, ChannelDeviceHandle>::new,
                shutdown_device,
            );
            // Touch `LATE_TLS` inside a task so its first initialization on the runner thread
            // happens strictly after `STATES`.
            handle
                .submit_blocking(|_| {
                    LATE_TLS.with(|cell| *cell.borrow_mut() = 77);
                })
                .unwrap();
        }

        assert_eq!(DROP_OBSERVED_TLS.load(Ordering::SeqCst), 77);
    }

    /// Regression test for #2066 and #1910: when many producer threads contend on a full queue
    /// while the server thread executes slow work (such as kernel compilation), producers park
    /// rather than burning CPU across all cores.
    #[test]
    #[cfg(all(not(miri), target_os = "linux"))]
    fn test_contended_producers_park_when_server_is_busy() {
        use std::sync::atomic::AtomicU64;

        const THREADS: usize = 24;
        const TASKS_PER_THREAD: usize = 64;

        fn thread_cpu_time() -> Duration {
            let mut ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: `CLOCK_THREAD_CPUTIME_ID` writes the calling thread's CPU time into `ts`.
            let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
            assert_eq!(rc, 0);
            Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
        }

        let handle = mock_fixture();
        // Warm the runner thread before timing.
        handle.submit_blocking(|_| ()).unwrap();

        let executed = Arc::new(AtomicUsize::new(0));
        let producer_cpu_ns = AtomicU64::new(0);

        std::thread::scope(|s| {
            for _ in 0..THREADS {
                let handle = &handle;
                let executed = &executed;
                let producer_cpu_ns = &producer_cpu_ns;
                s.spawn(move || {
                    let start_cpu = thread_cpu_time();
                    for _ in 0..TASKS_PER_THREAD {
                        let executed = Arc::clone(executed);
                        handle.submit(move |_| {
                            let n = executed.fetch_add(1, Ordering::Relaxed) + 1;
                            // Simulate a 2 ms compilation stall once per 32-task batch.
                            if n.is_multiple_of(CHANNEL_MAX_TASK) {
                                std::thread::sleep(Duration::from_millis(2));
                            }
                        });
                    }
                    let used = thread_cpu_time().saturating_sub(start_cpu);
                    producer_cpu_ns.fetch_add(used.as_nanos() as u64, Ordering::Relaxed);
                });
            }
        });
        handle.submit_blocking(|_| ()).unwrap();

        let cpu_used = Duration::from_nanos(producer_cpu_ns.load(Ordering::Relaxed));
        assert_eq!(executed.load(Ordering::SeqCst), THREADS * TASKS_PER_THREAD);
        // 48 batches * 2 ms = ~96 ms of server work across 24 waiting producers (~2.3 thread-seconds
        // of waiting). Unparked spinning burned >1.5 s of producer CPU time; parked producers use
        // only a few milliseconds across all 24 threads combined.
        assert!(
            cpu_used < Duration::from_millis(150),
            "contended producers burned too much CPU while waiting on full queue: {cpu_used:?}"
        );
    }
}
