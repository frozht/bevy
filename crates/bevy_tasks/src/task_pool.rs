use alloc::{boxed::Box, format, string::String, vec::Vec};
use core::{
    future::{poll_fn, Future},
    marker::PhantomData,
    mem::{self, DropGuard},
    panic::AssertUnwindSafe,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    task::Poll,
};
use std::{
    thread::{self, JoinHandle},
    thread_local,
};

use crate::executor::FallibleTask;
use atomic_waker::AtomicWaker;
use bevy_platform::sync::{Arc, Mutex};
use concurrent_queue::ConcurrentQueue;
use futures_lite::FutureExt;

use crate::{
    block_on,
    thread_executor::{ThreadExecutor, ThreadExecutorTicker},
    Task,
};

/// Used to create a [`TaskPool`]
#[derive(Default)]
#[must_use]
pub struct TaskPoolBuilder {
    /// If set, we'll set up the thread pool to use at most `num_threads` threads.
    /// Otherwise use the logical core count of the system
    num_threads: Option<usize>,
    /// If set, we'll use the given stack size rather than the system default
    stack_size: Option<usize>,
    /// Allows customizing the name of the threads - helpful for debugging. If set, threads will
    /// be named `<thread_name> (<thread_index>)`, i.e. `"MyThreadPool (2)"`.
    thread_name: Option<String>,

    on_thread_spawn: Option<Arc<dyn Fn() + Send + Sync + 'static>>,
    on_thread_destroy: Option<Arc<dyn Fn() + Send + Sync + 'static>>,
}

impl TaskPoolBuilder {
    /// Creates a new [`TaskPoolBuilder`] instance
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the number of threads created for the pool. If unset, we default to the number
    /// of logical cores of the system
    pub fn num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = Some(num_threads);
        self
    }

    /// Override the stack size of the threads created for the pool
    pub fn stack_size(mut self, stack_size: usize) -> Self {
        self.stack_size = Some(stack_size);
        self
    }

    /// Override the name of the threads created for the pool. If set, threads will
    /// be named `<thread_name> (<thread_index>)`, i.e. `MyThreadPool (2)`
    pub fn thread_name(mut self, thread_name: String) -> Self {
        self.thread_name = Some(thread_name);
        self
    }

    /// Sets a callback that is invoked once for every created thread as it starts.
    ///
    /// This is called on the thread itself and has access to all thread-local storage.
    /// This will block running async tasks on the thread until the callback completes.
    pub fn on_thread_spawn(mut self, f: impl Fn() + Send + Sync + 'static) -> Self {
        let arc = Arc::new(f);

        #[cfg(not(target_has_atomic = "ptr"))]
        #[expect(
            unsafe_code,
            reason = "unsized coercion is an unstable feature for non-std types"
        )]
        // SAFETY:
        // - Coercion from `impl Fn` to `dyn Fn` is valid
        // - `Arc::from_raw` receives a valid pointer from a previous call to `Arc::into_raw`
        let arc = unsafe {
            Arc::from_raw(Arc::into_raw(arc) as *const (dyn Fn() + Send + Sync + 'static))
        };

        self.on_thread_spawn = Some(arc);
        self
    }

    /// Sets a callback that is invoked once for every created thread as it terminates.
    ///
    /// This is called on the thread itself and has access to all thread-local storage.
    /// This will block thread termination until the callback completes.
    pub fn on_thread_destroy(mut self, f: impl Fn() + Send + Sync + 'static) -> Self {
        let arc = Arc::new(f);

        #[cfg(not(target_has_atomic = "ptr"))]
        #[expect(
            unsafe_code,
            reason = "unsized coercion is an unstable feature for non-std types"
        )]
        // SAFETY:
        // - Coercion from `impl Fn` to `dyn Fn` is valid
        // - `Arc::from_raw` receives a valid pointer from a previous call to `Arc::into_raw`
        let arc = unsafe {
            Arc::from_raw(Arc::into_raw(arc) as *const (dyn Fn() + Send + Sync + 'static))
        };

        self.on_thread_destroy = Some(arc);
        self
    }

    /// Creates a new [`TaskPool`] based on the current options.
    pub fn build(self) -> TaskPool {
        TaskPool::new_internal(self)
    }
}

/// A thread pool for executing tasks.
///
/// While futures usually need to be polled to be executed, Bevy tasks are being
/// automatically driven by the pool on threads owned by the pool. The [`Task`]
/// future only needs to be polled in order to receive the result. (For that
/// purpose, it is often stored in a component or resource, see the
/// [`async_compute` example](https://github.com/bevyengine/bevy/blob/latest/examples/async_tasks/async_compute.rs).)
///
/// If the result is not required, one may also use [`Task::detach`] and the pool
/// will still execute a task, even if it is dropped.
#[derive(Debug)]
pub struct TaskPool {
    /// The executor for the pool.
    executor: Arc<crate::executor::Executor<'static>>,

    // The inner state of the pool.
    threads: Vec<JoinHandle<()>>,
    shutdown_tx: async_channel::Sender<()>,
}

impl TaskPool {
    thread_local! {
        static LOCAL_EXECUTOR: crate::executor::LocalExecutor<'static> = const { crate::executor::LocalExecutor::new() };
        static THREAD_EXECUTOR: Arc<ThreadExecutor<'static>> = Arc::new(ThreadExecutor::new());
    }

    /// Each thread should only create one `ThreadExecutor`, otherwise, there are good chances they will deadlock
    pub fn get_thread_executor() -> Arc<ThreadExecutor<'static>> {
        Self::THREAD_EXECUTOR.with(Clone::clone)
    }

    /// Create a `TaskPool` with the default configuration.
    pub fn new() -> Self {
        TaskPoolBuilder::new().build()
    }

    fn new_internal(builder: TaskPoolBuilder) -> Self {
        let (shutdown_tx, shutdown_rx) = async_channel::unbounded::<()>();

        let executor = Arc::new(crate::executor::Executor::new());

        let num_requested_threads = builder
            .num_threads
            .unwrap_or_else(crate::available_parallelism);

        // In tests, we want there to be at least two threads so that we're
        // actually testing multithreaded behavior.
        #[cfg(all(test, feature = "multi_threaded"))]
        let num_threads = num_requested_threads.max(2);
        #[cfg(not(all(test, feature = "multi_threaded")))]
        let num_threads = num_requested_threads;

        let threads = (0..num_threads)
            .map(|i| {
                let ex = Arc::clone(&executor);
                let shutdown_rx = shutdown_rx.clone();

                let thread_name = if let Some(thread_name) = builder.thread_name.as_deref() {
                    format!("{thread_name} ({i})")
                } else {
                    format!("TaskPool ({i})")
                };
                let mut thread_builder = thread::Builder::new().name(thread_name);

                if let Some(stack_size) = builder.stack_size {
                    thread_builder = thread_builder.stack_size(stack_size);
                }

                let on_thread_spawn = builder.on_thread_spawn.clone();
                let on_thread_destroy = builder.on_thread_destroy.clone();

                thread_builder
                    .spawn(move || {
                        TaskPool::LOCAL_EXECUTOR.with(|local_executor| {
                            if let Some(on_thread_spawn) = on_thread_spawn {
                                on_thread_spawn();
                                drop(on_thread_spawn);
                            }
                            let _destructor =
                                on_thread_destroy.map(|f| DropGuard::new((), move |()| f()));
                            loop {
                                let res = std::panic::catch_unwind(|| {
                                    let tick_forever = async move {
                                        loop {
                                            local_executor.tick().await;
                                        }
                                    };
                                    block_on(ex.run(tick_forever.or(shutdown_rx.recv())))
                                });
                                if let Ok(value) = res {
                                    // Use unwrap_err because we expect a Closed error
                                    value.unwrap_err();
                                    break;
                                }
                            }
                        });
                    })
                    .expect("Failed to spawn thread.")
            })
            .collect();

        Self {
            executor,
            threads,
            shutdown_tx,
        }
    }

    /// Return the number of threads owned by the task pool
    pub fn thread_num(&self) -> usize {
        self.threads.len()
    }

    /// Allows spawning non-`'static` futures on the thread pool. The function takes a callback,
    /// passing a scope object into it. The scope object provided to the callback can be used
    /// to spawn tasks. This function will await the completion of all tasks before returning.
    ///
    /// This is similar to [`thread::scope`] and `rayon::scope`.
    ///
    /// While waiting, this may also run unrelated tasks of the pool on the calling thread. Use
    /// [`TaskPool::batch_scope`] for synchronous work that shouldn't be delayed by those.
    ///
    /// # Example
    ///
    /// ```
    /// use bevy_tasks::TaskPool;
    ///
    /// let pool = TaskPool::new();
    /// let mut x = 0;
    /// let results = pool.scope(|s| {
    ///     s.spawn(async {
    ///         // you can borrow the spawner inside a task and spawn tasks from within the task
    ///         s.spawn(async {
    ///             // borrow x and mutate it.
    ///             x = 2;
    ///             // return a value from the task
    ///             1
    ///         });
    ///         // return some other value from the first task
    ///         0
    ///     });
    /// });
    ///
    /// // The ordering of results is non-deterministic if you spawn from within tasks as above.
    /// // If you're doing this, you'll have to write your code to not depend on the ordering.
    /// assert!(results.contains(&0));
    /// assert!(results.contains(&1));
    ///
    /// // The ordering is deterministic if you only spawn directly from the closure function.
    /// let results = pool.scope(|s| {
    ///     s.spawn(async { 0 });
    ///     s.spawn(async { 1 });
    /// });
    /// assert_eq!(&results[..], &[0, 1]);
    ///
    /// // You can access x after scope runs, since it was only temporarily borrowed in the scope.
    /// assert_eq!(x, 2);
    /// ```
    ///
    /// # Lifetimes
    ///
    /// The [`Scope`] object takes two lifetimes: `'scope` and `'env`.
    ///
    /// The `'scope` lifetime represents the lifetime of the scope. That is the time during
    /// which the provided closure and tasks that are spawned into the scope are run.
    ///
    /// The `'env` lifetime represents the lifetime of whatever is borrowed by the scope.
    /// Thus this lifetime must outlive `'scope`.
    ///
    /// ```compile_fail
    /// use bevy_tasks::TaskPool;
    /// fn scope_escapes_closure() {
    ///     let pool = TaskPool::new();
    ///     let foo = Box::new(42);
    ///     pool.scope(|scope| {
    ///         std::thread::spawn(move || {
    ///             // UB. This could spawn on the scope after `.scope` returns and the internal Scope is dropped.
    ///             scope.spawn(async move {
    ///                 assert_eq!(*foo, 42);
    ///             });
    ///         });
    ///     });
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// use bevy_tasks::TaskPool;
    /// fn cannot_borrow_from_closure() {
    ///     let pool = TaskPool::new();
    ///     pool.scope(|scope| {
    ///         let x = 1;
    ///         let y = &x;
    ///         scope.spawn(async move {
    ///             assert_eq!(*y, 1);
    ///         });
    ///     });
    /// }
    pub fn scope<'env, F, T>(&self, f: F) -> Vec<T>
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env, T>),
        T: Send + 'static,
    {
        Self::THREAD_EXECUTOR.with(|scope_executor| {
            self.scope_with_executor_inner(true, false, scope_executor, scope_executor, f)
        })
    }

    /// This allows passing an external executor to spawn tasks on. When you pass an external executor
    /// [`Scope::spawn_on_scope`] spawns is then run on the thread that [`ThreadExecutor`] is being ticked on.
    /// If [`None`] is passed the scope will use a [`ThreadExecutor`] that is ticked on the current thread.
    ///
    /// When `tick_task_pool_executor` is set to `true`, the multithreaded task stealing executor is ticked on the scope
    /// thread. Disabling this can be useful when finishing the scope is latency sensitive. Pulling tasks from
    /// global executor can run tasks unrelated to the scope and delay when the scope returns.
    ///
    /// See [`Self::scope`] for more details in general about how scopes work.
    pub fn scope_with_executor<'env, F, T>(
        &self,
        tick_task_pool_executor: bool,
        external_executor: Option<&ThreadExecutor>,
        f: F,
    ) -> Vec<T>
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env, T>),
        T: Send + 'static,
    {
        self.scope_with_executor_or_current(tick_task_pool_executor, false, external_executor, f)
    }

    /// Like [`TaskPool::scope_with_executor`], but tasks that finish on other threads don't wake
    /// this one until all of them are finished (or one panicked).
    ///
    /// Otherwise the scope waits for one task after the other, and each can wake this thread only
    /// for it to find out that the next one is still running. This is better for scopes with many
    /// small tasks.
    pub fn scope_with_executor_single_wake<'env, F, T>(
        &self,
        tick_task_pool_executor: bool,
        external_executor: Option<&ThreadExecutor>,
        f: F,
    ) -> Vec<T>
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env, T>),
        T: Send + 'static,
    {
        self.scope_with_executor_or_current(tick_task_pool_executor, true, external_executor, f)
    }

    fn scope_with_executor_or_current<'env, F, T>(
        &self,
        tick_task_pool_executor: bool,
        single_wake: bool,
        external_executor: Option<&ThreadExecutor>,
        f: F,
    ) -> Vec<T>
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env, T>),
        T: Send + 'static,
    {
        Self::THREAD_EXECUTOR.with(|scope_executor| {
            // If an `external_executor` is passed, use that. Otherwise, get the executor stored
            // in the `THREAD_EXECUTOR` thread local.
            if let Some(external_executor) = external_executor {
                self.scope_with_executor_inner(
                    tick_task_pool_executor,
                    single_wake,
                    external_executor,
                    scope_executor,
                    f,
                )
            } else {
                self.scope_with_executor_inner(
                    tick_task_pool_executor,
                    single_wake,
                    scope_executor,
                    scope_executor,
                    f,
                )
            }
        })
    }

    #[expect(unsafe_code, reason = "Required to transmute lifetimes.")]
    fn scope_with_executor_inner<'env, F, T>(
        &self,
        tick_task_pool_executor: bool,
        single_wake: bool,
        external_executor: &ThreadExecutor,
        scope_executor: &ThreadExecutor,
        f: F,
    ) -> Vec<T>
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env, T>),
        T: Send + 'static,
    {
        // SAFETY: This safety comment applies to all references transmuted to 'env.
        // Any futures spawned with these references need to return before this function completes.
        // This is guaranteed because we drive all the futures spawned onto the Scope
        // to completion in this function. However, rust has no way of knowing this so we
        // transmute the lifetimes to 'env here to appease the compiler as it is unable to validate safety.
        // Any usages of the references passed into `Scope` must be accessed through
        // the transmuted reference for the rest of this function.
        let executor: &crate::executor::Executor = &self.executor;
        // SAFETY: As above, all futures must complete in this function so we can change the lifetime
        let executor: &'env crate::executor::Executor = unsafe { mem::transmute(executor) };
        // SAFETY: As above, all futures must complete in this function so we can change the lifetime
        let external_executor: &'env ThreadExecutor<'env> =
            unsafe { mem::transmute(external_executor) };
        // SAFETY: As above, all futures must complete in this function so we can change the lifetime
        let scope_executor: &'env ThreadExecutor<'env> = unsafe { mem::transmute(scope_executor) };
        let spawned: ConcurrentQueue<FallibleTask<Result<T, Box<dyn core::any::Any + Send>>>> =
            ConcurrentQueue::unbounded();
        // shadow the variable so that the owned value cannot be used for the rest of the function
        // SAFETY: As above, all futures must complete in this function so we can change the lifetime
        let spawned: &'env ConcurrentQueue<
            FallibleTask<Result<T, Box<dyn core::any::Any + Send>>>,
        > = unsafe { mem::transmute(&spawned) };
        let unfinished = single_wake.then(UnfinishedTasks::default);
        // SAFETY: As above, all futures must complete in this function so we can change the lifetime
        let unfinished: Option<&'env UnfinishedTasks> =
            unsafe { mem::transmute(unfinished.as_ref()) };

        let scope = Scope {
            executor,
            external_executor,
            scope_executor,
            spawned,
            unfinished,
            scope: PhantomData,
            env: PhantomData,
        };

        // shadow the variable so that the owned value cannot be used for the rest of the function
        // SAFETY: As above, all futures must complete in this function so we can change the lifetime
        let scope: &'env Scope<'_, 'env, T> = unsafe { mem::transmute(&scope) };

        f(scope);

        if spawned.is_empty() {
            Vec::new()
        } else {
            block_on(async move {
                let get_results = async {
                    if let Some(unfinished) = unfinished {
                        unfinished.wait().await;
                    }
                    let mut results = Vec::with_capacity(spawned.len());
                    while let Ok(task) = spawned.pop() {
                        if let Some(res) = task.await {
                            match res {
                                Ok(res) => results.push(res),
                                Err(payload) => std::panic::resume_unwind(payload),
                            }
                        } else {
                            panic!("Failed to catch panic!");
                        }
                    }
                    results
                };

                let tick_task_pool_executor = tick_task_pool_executor || self.threads.is_empty();

                // we get this from a thread local so we should always be on the scope executors thread.
                // note: it is possible `scope_executor` and `external_executor` is the same executor,
                // in that case, we should only tick one of them, otherwise, it may cause deadlock.
                let scope_ticker = scope_executor.ticker().unwrap();
                let external_ticker = if !external_executor.is_same(scope_executor) {
                    external_executor.ticker()
                } else {
                    None
                };

                match (external_ticker, tick_task_pool_executor) {
                    (Some(external_ticker), true) => {
                        Self::execute_global_external_scope(
                            executor,
                            external_ticker,
                            scope_ticker,
                            get_results,
                        )
                        .await
                    }
                    (Some(external_ticker), false) => {
                        Self::execute_external_scope(external_ticker, scope_ticker, get_results)
                            .await
                    }
                    // either external_executor is none or it is same as scope_executor
                    (None, true) => {
                        Self::execute_global_scope(executor, scope_ticker, get_results).await
                    }
                    (None, false) => Self::execute_scope(scope_ticker, get_results).await,
                }
            })
        }
    }

    #[inline]
    async fn execute_global_external_scope<'scope, 'ticker, T>(
        executor: &'scope crate::executor::Executor<'scope>,
        external_ticker: ThreadExecutorTicker<'scope, 'ticker>,
        scope_ticker: ThreadExecutorTicker<'scope, 'ticker>,
        get_results: impl Future<Output = Vec<T>>,
    ) -> Vec<T> {
        // we restart the executors if a task errors. if a scoped
        // task errors it will panic the scope on the call to get_results
        let execute_forever = async move {
            loop {
                let tick_forever = async {
                    loop {
                        external_ticker.tick().or(scope_ticker.tick()).await;
                    }
                };
                // we don't care if it errors. If a scoped task errors it will propagate
                // to get_results
                let _result = AssertUnwindSafe(executor.run(tick_forever))
                    .catch_unwind()
                    .await
                    .is_ok();
            }
        };
        get_results.or(execute_forever).await
    }

    #[inline]
    async fn execute_external_scope<'scope, 'ticker, T>(
        external_ticker: ThreadExecutorTicker<'scope, 'ticker>,
        scope_ticker: ThreadExecutorTicker<'scope, 'ticker>,
        get_results: impl Future<Output = Vec<T>>,
    ) -> Vec<T> {
        let execute_forever = async {
            loop {
                let tick_forever = async {
                    loop {
                        external_ticker.tick().or(scope_ticker.tick()).await;
                    }
                };
                let _result = AssertUnwindSafe(tick_forever).catch_unwind().await.is_ok();
            }
        };
        get_results.or(execute_forever).await
    }

    #[inline]
    async fn execute_global_scope<'scope, 'ticker, T>(
        executor: &'scope crate::executor::Executor<'scope>,
        scope_ticker: ThreadExecutorTicker<'scope, 'ticker>,
        get_results: impl Future<Output = Vec<T>>,
    ) -> Vec<T> {
        let execute_forever = async {
            loop {
                let tick_forever = async {
                    loop {
                        scope_ticker.tick().await;
                    }
                };
                let _result = AssertUnwindSafe(executor.run(tick_forever))
                    .catch_unwind()
                    .await
                    .is_ok();
            }
        };
        get_results.or(execute_forever).await
    }

    #[inline]
    async fn execute_scope<'scope, 'ticker, T>(
        scope_ticker: ThreadExecutorTicker<'scope, 'ticker>,
        get_results: impl Future<Output = T>,
    ) -> T {
        let execute_forever = async {
            loop {
                let tick_forever = async {
                    loop {
                        scope_ticker.tick().await;
                    }
                };
                let _result = AssertUnwindSafe(tick_forever).catch_unwind().await.is_ok();
            }
        };
        get_results.or(execute_forever).await
    }

    /// Runs `work` on this thread, while up to `max_helpers` workers of the pool each run `helper`.
    ///
    /// Returns once `work` and every `helper` that a worker has started are finished. A `helper`
    /// that no worker has started by the time `work` is finished will not run, so `work` must be
    /// able to do everything on its own.
    #[expect(unsafe_code, reason = "Required to transmute lifetimes.")]
    pub(crate) fn run_with_helpers(
        &self,
        max_helpers: usize,
        helper: &(dyn Fn() + Sync),
        work: impl FnOnce(),
    ) {
        let max_helpers = max_helpers.min(self.threads.len());
        if max_helpers == 0 {
            return work();
        }

        // SAFETY: This only changes the lifetime of the trait object behind a raw pointer.
        // `Helpers::run` upholds that lifetime when it dereferences the pointer.
        let helper = unsafe {
            mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(
                helper,
            )
        };
        let helpers = Arc::new(Helpers {
            helper,
            running: AtomicUsize::new(0),
            waiter: AtomicWaker::new(),
            panic_payload: Mutex::new(None),
        });

        {
            // This also has to happen if `work` panics, as `helper` may borrow from our caller.
            let _finish = DropGuard::new(&*helpers, Helpers::finish);
            for _ in 0..max_helpers {
                let helpers = helpers.clone();
                self.spawn(async move { helpers.run() }).detach();
            }
            work();
        }

        let panic_payload = helpers.panic_payload.lock().unwrap().take();
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
    }

    /// Spawns a static future onto the thread pool. The returned [`Task`] is a
    /// future that can be polled for the result. It can also be canceled and
    /// "detached", allowing the task to continue running even if dropped. In
    /// any case, the pool will execute the task even without polling by the
    /// end-user.
    ///
    /// If the provided future is non-`Send`, [`TaskPool::spawn_local`] should
    /// be used instead.
    pub fn spawn<T>(&self, future: impl Future<Output = T> + Send + 'static) -> Task<T>
    where
        T: Send + 'static,
    {
        self.executor.spawn(future)
    }

    /// Spawns a static future on the thread-local async executor for the
    /// current thread. The task will run entirely on the thread the task was
    /// spawned on.
    ///
    /// The returned [`Task`] is a future that can be polled for the
    /// result. It can also be canceled and "detached", allowing the task to
    /// continue running even if dropped. In any case, the pool will execute the
    /// task even without polling by the end-user.
    ///
    /// Users should generally prefer to use [`TaskPool::spawn`] instead,
    /// unless the provided future is not `Send`.
    pub fn spawn_local<T>(&self, future: impl Future<Output = T> + 'static) -> Task<T>
    where
        T: 'static,
    {
        TaskPool::LOCAL_EXECUTOR.with(|executor| executor.spawn(future))
    }

    /// Runs a function with the local executor. Typically used to tick
    /// the local executor on the main thread as it needs to share time with
    /// other things.
    ///
    /// ```
    /// use bevy_tasks::TaskPool;
    ///
    /// TaskPool::new().with_local_executor(|local_executor| {
    ///     local_executor.try_tick();
    /// });
    /// ```
    pub fn with_local_executor<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&crate::executor::LocalExecutor) -> R,
    {
        Self::LOCAL_EXECUTOR.with(f)
    }
}

impl Default for TaskPool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TaskPool {
    fn drop(&mut self) {
        self.shutdown_tx.close();

        let panicking = thread::panicking();
        for join_handle in self.threads.drain(..) {
            let res = join_handle.join();
            if !panicking {
                res.expect("Task thread panicked while executing.");
            }
        }
    }
}

/// The state that [`TaskPool::run_with_helpers`] shares with the tasks it spawns.
///
/// These tasks can outlive the call, because the caller doesn't wait for those that have not
/// started. They keep this alive, but may only use `helper` as long as the caller is waiting.
struct Helpers {
    /// Valid until [`Helpers::finish`] returns.
    helper: *const (dyn Fn() + Sync),
    /// The number of tasks that are running `helper`, plus [`Helpers::CLOSED`] once no more may
    /// start.
    running: AtomicUsize,
    /// Woken when the last running task finishes after [`Helpers::CLOSED`] is set.
    waiter: AtomicWaker,
    panic_payload: Mutex<Option<Box<dyn core::any::Any + Send>>>,
}

// SAFETY: `helper` points to a `Sync` closure, which is only ever used by shared reference. All
// other fields are `Send`.
#[expect(unsafe_code, reason = "Required to share a raw pointer.")]
unsafe impl Send for Helpers {}

// SAFETY: `helper` points to a `Sync` closure, which is only ever used by shared reference. All
// other fields are `Sync`.
#[expect(unsafe_code, reason = "Required to share a raw pointer.")]
unsafe impl Sync for Helpers {}

impl Helpers {
    const CLOSED: usize = 1 << (usize::BITS - 1);

    /// Runs `helper`, unless [`Helpers::finish`] was called before.
    #[expect(unsafe_code, reason = "Required to dereference a raw pointer.")]
    fn run(&self) {
        let started = self
            .running
            .try_update(Ordering::Acquire, Ordering::Relaxed, |running| {
                (running & Self::CLOSED == 0).then_some(running + 1)
            });
        if started.is_err() {
            return;
        }
        let _stop = DropGuard::new((), |()| {
            if self.running.fetch_sub(1, Ordering::Release) == Self::CLOSED + 1 {
                self.waiter.wake();
            }
        });

        // SAFETY: `running` was incremented before `CLOSED` was set, and `_stop` only decrements it
        // after the last use of this reference. `finish` doesn't return before that, and the
        // closure is valid until `finish` returns.
        let helper = unsafe { &*self.helper };
        if let Err(payload) = std::panic::catch_unwind(AssertUnwindSafe(helper)) {
            *self.panic_payload.lock().unwrap() = Some(payload);
        }
    }

    /// Prevents more tasks from running `helper`, and waits for those that are.
    fn finish(&self) {
        // `Acquire` pairs with the `Release` in `run`, to see everything that `helper` has written.
        if self.running.fetch_or(Self::CLOSED, Ordering::Acquire) == 0 {
            return;
        }
        let finished = poll_fn(|cx| {
            self.waiter.register(cx.waker());
            if self.running.load(Ordering::Acquire) == Self::CLOSED {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        });
        // `helper` could depend on tasks that only this thread can run, so keep running those. Don't
        // run tasks that any thread can run, as they could take much longer than `helper`.
        TaskPool::THREAD_EXECUTOR.with(|scope_executor| {
            let scope_ticker = scope_executor.ticker().unwrap();
            block_on(TaskPool::execute_scope(scope_ticker, finished));
        });
    }
}

/// Counts the tasks of a scope that aren't finished, to wake the scope's thread only once.
///
/// This lives as long as the scope, which doesn't end before every task is completed or dropped.
#[derive(Debug, Default)]
struct UnfinishedTasks {
    count: AtomicUsize,
    /// Set if any task panicked. The scope then handles that without waiting for the others.
    panicked: AtomicBool,
    waiter: AtomicWaker,
}

impl UnfinishedTasks {
    /// Waits until there are no unfinished tasks, or one panicked.
    ///
    /// Only tasks of the scope can spawn more of them at this point, so the count stays at zero.
    async fn wait(&self) {
        let is_done = || {
            self.count.load(Ordering::Acquire) == 0 || self.panicked.load(Ordering::Acquire)
        };
        poll_fn(|cx| {
            if is_done() {
                return Poll::Ready(());
            }
            self.waiter.register(cx.waker());
            if is_done() {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
    }
}

/// Counts as one of the [`UnfinishedTasks`] until it is dropped.
struct UnfinishedTask<'a>(&'a UnfinishedTasks);

impl<'a> UnfinishedTask<'a> {
    fn new(tasks: &'a UnfinishedTasks) -> Self {
        tasks.count.fetch_add(1, Ordering::Relaxed);
        Self(tasks)
    }
}

impl Drop for UnfinishedTask<'_> {
    fn drop(&mut self) {
        let was_last = self.0.count.fetch_sub(1, Ordering::AcqRel) == 1;
        if was_last || self.0.panicked.load(Ordering::Acquire) {
            self.0.waiter.wake();
        }
    }
}

/// A [`TaskPool`] scope for running one or more non-`'static` futures.
///
/// For more information, see [`TaskPool::scope`].
#[derive(Debug)]
pub struct Scope<'scope, 'env: 'scope, T> {
    executor: &'scope crate::executor::Executor<'scope>,
    external_executor: &'scope ThreadExecutor<'scope>,
    scope_executor: &'scope ThreadExecutor<'scope>,
    spawned: &'scope ConcurrentQueue<FallibleTask<Result<T, Box<dyn core::any::Any + Send>>>>,
    /// Set if finished tasks should only wake the scope's thread when it has nothing to wait for.
    unfinished: Option<&'scope UnfinishedTasks>,
    // make `Scope` invariant over 'scope and 'env
    scope: PhantomData<&'scope mut &'scope ()>,
    env: PhantomData<&'env mut &'env ()>,
}

impl<'scope, 'env, T: Send + 'scope> Scope<'scope, 'env, T> {
    /// Catches panics of `f`, and counts it as unfinished until it is done or dropped.
    fn track<Fut: Future<Output = T> + 'scope + Send>(
        &self,
        f: Fut,
    ) -> impl Future<Output = Result<T, Box<dyn core::any::Any + Send>>> + 'scope + Send {
        let unfinished = self.unfinished.map(UnfinishedTask::new);
        async move {
            let result = AssertUnwindSafe(f).catch_unwind().await;
            if let (Some(unfinished), Err(_)) = (&unfinished, &result) {
                unfinished.0.panicked.store(true, Ordering::Release);
            }
            drop(unfinished);
            result
        }
    }

    /// Spawns a scoped future onto the thread pool. The scope *must* outlive
    /// the provided future. The results of the future will be returned as a part of
    /// [`TaskPool::scope`]'s return value.
    ///
    /// For futures that should run on the thread `scope` is called on [`Scope::spawn_on_scope`] should be used
    /// instead.
    ///
    /// For more information, see [`TaskPool::scope`].
    pub fn spawn<Fut: Future<Output = T> + 'scope + Send>(&self, f: Fut) {
        let task = self
            .executor
            .spawn(self.track(f))
            .fallible();
        // ConcurrentQueue only errors when closed or full, but we never
        // close and use an unbounded queue, so it is safe to unwrap
        self.spawned.push(task).unwrap();
    }

    /// Spawns a scoped future onto the thread the scope is run on. The scope *must* outlive
    /// the provided future. The results of the future will be returned as a part of
    /// [`TaskPool::scope`]'s return value.  Users should generally prefer to use
    /// [`Scope::spawn`] instead, unless the provided future needs to run on the scope's thread.
    ///
    /// For more information, see [`TaskPool::scope`].
    pub fn spawn_on_scope<Fut: Future<Output = T> + 'scope + Send>(&self, f: Fut) {
        let task = self
            .scope_executor
            .spawn(self.track(f))
            .fallible();
        // ConcurrentQueue only errors when closed or full, but we never
        // close and use an unbounded queue, so it is safe to unwrap
        self.spawned.push(task).unwrap();
    }

    /// Spawns a scoped future onto the thread of the external thread executor.
    /// This is typically the main thread. The scope *must* outlive
    /// the provided future. The results of the future will be returned as a part of
    /// [`TaskPool::scope`]'s return value.  Users should generally prefer to use
    /// [`Scope::spawn`] instead, unless the provided future needs to run on the external thread.
    ///
    /// For more information, see [`TaskPool::scope`].
    pub fn spawn_on_external<Fut: Future<Output = T> + 'scope + Send>(&self, f: Fut) {
        let task = self
            .external_executor
            .spawn(self.track(f))
            .fallible();
        // ConcurrentQueue only errors when closed or full, but we never
        // close and use an unbounded queue, so it is safe to unwrap
        self.spawned.push(task).unwrap();
    }
}

impl<'scope, 'env, T> Drop for Scope<'scope, 'env, T>
where
    T: 'scope,
{
    fn drop(&mut self) {
        block_on(async {
            while let Ok(task) = self.spawned.pop() {
                task.cancel().await;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::{
        sync::atomic::{AtomicBool, AtomicI32},
        time::Duration,
    };
    use std::sync::{mpsc::channel, Barrier, OnceLock};

    #[test]
    fn test_spawn() {
        let pool = TaskPool::new();

        let foo = Box::new(42);
        let foo = &*foo;

        let count = Arc::new(AtomicI32::new(0));

        let outputs = pool.scope(|scope| {
            for _ in 0..100 {
                let count_clone = count.clone();
                scope.spawn(async move {
                    assert_eq!(*foo, 42, "not 42!?!?");
                    count_clone.fetch_add(1, Ordering::Relaxed);
                    *foo
                });
            }
        });

        for output in &outputs {
            assert_eq!(*output, 42);
        }

        assert_eq!(outputs.len(), 100);
        assert_eq!(count.load(Ordering::Relaxed), 100);
    }

    #[test]
    fn unfinished_tasks_wake_once() {
        struct CountWakes(AtomicUsize);
        impl alloc::task::Wake for CountWakes {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let wakes = Arc::new(CountWakes(AtomicUsize::new(0)));
        let waker = wakes.clone().into();
        let mut cx = core::task::Context::from_waker(&waker);

        let unfinished = UnfinishedTasks::default();
        let mut tasks: Vec<_> = (0..10).map(|_| UnfinishedTask::new(&unfinished)).collect();
        let mut wait = core::pin::pin!(unfinished.wait());
        assert!(wait.as_mut().poll(&mut cx).is_pending());

        let last = tasks.pop();
        drop(tasks);
        assert_eq!(wakes.0.load(Ordering::Relaxed), 0);
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        drop(last);
        assert_eq!(wakes.0.load(Ordering::Relaxed), 1);
        assert!(wait.as_mut().poll(&mut cx).is_ready());
    }

    #[test]
    fn single_wake_scope_returns_all_results() {
        let pool = TaskPoolBuilder::new().num_threads(2).build();
        for _ in 0..200 {
            let results = pool.scope_with_executor_single_wake(false, None, |scope| {
                for i in 0..20 {
                    if i % 5 == 0 {
                        scope.spawn_on_scope(async move { i });
                    } else {
                        scope.spawn(async move { i });
                    }
                }
            });
            assert_eq!(results, (0..20).collect::<Vec<_>>());
        }
        let nested = pool.scope_with_executor_single_wake(false, None, |scope| {
            scope.spawn(async move {
                scope.spawn(async { 2 });
                1
            });
        });
        assert_eq!(nested, [1, 2]);
    }

    #[test]
    fn single_wake_scope_does_not_wait_for_others_after_a_panic() {
        let pool = TaskPoolBuilder::new().num_threads(2).build();
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pool.scope_with_executor_single_wake(false, None, |scope| {
                scope.spawn(async { panic!("expected") });
                scope.spawn(core::future::pending::<()>());
            });
        }));
        assert_eq!(result.unwrap_err().downcast_ref(), Some(&"expected"));
    }

    /// Tasks can borrow from the caller of a scope, and count themselves in its [`UnfinishedTasks`].
    /// So a panic must not leave the scope before the futures of all tasks are dropped, even of
    /// those that no thread has started.
    #[test]
    fn panicking_scope_waits_until_queued_tasks_are_dropped() {
        struct CountDrop<'a>(&'a AtomicUsize);
        impl Drop for CountDrop<'_> {
            fn drop(&mut self) {
                // A scope that doesn't wait would return in the meantime.
                thread::sleep(Duration::from_millis(5));
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        for (single_wake, panic_in_task) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let pool = TaskPoolBuilder::new().num_threads(1).build();
            let (started, is_started) = channel();
            let (panicking, is_panicking) = channel();
            // Keeps the only worker busy until the scope had the time to cancel its tasks.
            pool.spawn(async move {
                started.send(()).unwrap();
                is_panicking.recv().unwrap();
                thread::sleep(Duration::from_millis(50));
            })
            .detach();
            is_started.recv().unwrap();

            let dropped = AtomicUsize::new(0);
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                pool.scope_with_executor_or_current(false, single_wake, None, |scope| {
                    for _ in 0..5 {
                        let count_drop = CountDrop(&dropped);
                        scope.spawn(async move { drop(count_drop) });
                    }
                    let panic = move || {
                        panicking.send(()).unwrap();
                        panic!("expected");
                    };
                    if panic_in_task {
                        scope.spawn_on_scope(async move { panic() });
                    } else {
                        panic();
                    }
                });
            }));
            assert_eq!(dropped.load(Ordering::Relaxed), 5);
            assert_eq!(result.unwrap_err().downcast_ref(), Some(&"expected"));
        }
    }

    #[test]
    fn test_thread_callbacks() {
        let counter = Arc::new(AtomicI32::new(0));
        let start_counter = counter.clone();
        {
            let barrier = Arc::new(Barrier::new(11));
            let last_barrier = barrier.clone();
            // Build and immediately drop to terminate
            let _pool = TaskPoolBuilder::new()
                .num_threads(10)
                .on_thread_spawn(move || {
                    start_counter.fetch_add(1, Ordering::Relaxed);
                    barrier.clone().wait();
                })
                .build();
            last_barrier.wait();
            assert_eq!(10, counter.load(Ordering::Relaxed));
        }
        assert_eq!(10, counter.load(Ordering::Relaxed));
        let end_counter = counter.clone();
        {
            let _pool = TaskPoolBuilder::new()
                .num_threads(20)
                .on_thread_destroy(move || {
                    end_counter.fetch_sub(1, Ordering::Relaxed);
                })
                .build();
            assert_eq!(10, counter.load(Ordering::Relaxed));
        }
        assert_eq!(-10, counter.load(Ordering::Relaxed));
        let start_counter = counter.clone();
        let end_counter = counter.clone();
        {
            let barrier = Arc::new(Barrier::new(6));
            let last_barrier = barrier.clone();
            let _pool = TaskPoolBuilder::new()
                .num_threads(5)
                .on_thread_spawn(move || {
                    start_counter.fetch_add(1, Ordering::Relaxed);
                    barrier.wait();
                })
                .on_thread_destroy(move || {
                    end_counter.fetch_sub(1, Ordering::Relaxed);
                })
                .build();
            last_barrier.wait();
            assert_eq!(-5, counter.load(Ordering::Relaxed));
        }
        assert_eq!(-10, counter.load(Ordering::Relaxed));
    }

    #[test]
    fn test_mixed_spawn_on_scope_and_spawn() {
        let pool = TaskPool::new();

        let foo = Box::new(42);
        let foo = &*foo;

        let local_count = Arc::new(AtomicI32::new(0));
        let non_local_count = Arc::new(AtomicI32::new(0));

        let outputs = pool.scope(|scope| {
            for i in 0..100 {
                if i % 2 == 0 {
                    let count_clone = non_local_count.clone();
                    scope.spawn(async move {
                        assert_eq!(*foo, 42, "not 42!?!?");
                        count_clone.fetch_add(1, Ordering::Relaxed);
                        *foo
                    });
                } else {
                    let count_clone = local_count.clone();
                    scope.spawn_on_scope(async move {
                        assert_eq!(*foo, 42, "not 42!?!?");
                        count_clone.fetch_add(1, Ordering::Relaxed);
                        *foo
                    });
                }
            }
        });

        for output in &outputs {
            assert_eq!(*output, 42);
        }

        assert_eq!(outputs.len(), 100);
        assert_eq!(local_count.load(Ordering::Relaxed), 50);
        assert_eq!(non_local_count.load(Ordering::Relaxed), 50);
    }

    #[test]
    fn test_thread_locality() {
        let pool = Arc::new(TaskPool::new());
        let count = Arc::new(AtomicI32::new(0));
        let barrier = Arc::new(Barrier::new(101));
        let thread_check_failed = Arc::new(AtomicBool::new(false));

        for _ in 0..100 {
            let inner_barrier = barrier.clone();
            let count_clone = count.clone();
            let inner_pool = pool.clone();
            let inner_thread_check_failed = thread_check_failed.clone();
            thread::spawn(move || {
                inner_pool.scope(|scope| {
                    let inner_count_clone = count_clone.clone();
                    scope.spawn(async move {
                        inner_count_clone.fetch_add(1, Ordering::Release);
                    });
                    let spawner = thread::current().id();
                    let inner_count_clone = count_clone.clone();
                    scope.spawn_on_scope(async move {
                        inner_count_clone.fetch_add(1, Ordering::Release);
                        if thread::current().id() != spawner {
                            // NOTE: This check is using an atomic rather than simply panicking the
                            // thread to avoid deadlocking the barrier on failure
                            inner_thread_check_failed.store(true, Ordering::Release);
                        }
                    });
                });
                inner_barrier.wait();
            });
        }
        barrier.wait();
        assert!(!thread_check_failed.load(Ordering::Acquire));
        assert_eq!(count.load(Ordering::Acquire), 200);
    }

    #[test]
    fn test_nested_spawn() {
        let pool = TaskPool::new();

        let foo = Box::new(42);
        let foo = &*foo;

        let count = Arc::new(AtomicI32::new(0));

        let outputs: Vec<i32> = pool.scope(|scope| {
            for _ in 0..10 {
                let count_clone = count.clone();
                scope.spawn(async move {
                    for _ in 0..10 {
                        let count_clone_clone = count_clone.clone();
                        scope.spawn(async move {
                            assert_eq!(*foo, 42, "not 42!?!?");
                            count_clone_clone.fetch_add(1, Ordering::Relaxed);
                            *foo
                        });
                    }
                    *foo
                });
            }
        });

        for output in &outputs {
            assert_eq!(*output, 42);
        }

        // the inner loop runs 100 times and the outer one runs 10. 100 + 10
        assert_eq!(outputs.len(), 110);
        assert_eq!(count.load(Ordering::Relaxed), 100);
    }

    #[test]
    fn test_nested_locality() {
        let pool = Arc::new(TaskPool::new());
        let count = Arc::new(AtomicI32::new(0));
        let barrier = Arc::new(Barrier::new(101));
        let thread_check_failed = Arc::new(AtomicBool::new(false));

        for _ in 0..100 {
            let inner_barrier = barrier.clone();
            let count_clone = count.clone();
            let inner_pool = pool.clone();
            let inner_thread_check_failed = thread_check_failed.clone();
            thread::spawn(move || {
                inner_pool.scope(|scope| {
                    let spawner = thread::current().id();
                    let inner_count_clone = count_clone.clone();
                    scope.spawn(async move {
                        inner_count_clone.fetch_add(1, Ordering::Release);

                        // spawning on the scope from another thread runs the futures on the scope's thread
                        scope.spawn_on_scope(async move {
                            inner_count_clone.fetch_add(1, Ordering::Release);
                            if thread::current().id() != spawner {
                                // NOTE: This check is using an atomic rather than simply panicking the
                                // thread to avoid deadlocking the barrier on failure
                                inner_thread_check_failed.store(true, Ordering::Release);
                            }
                        });
                    });
                });
                inner_barrier.wait();
            });
        }
        barrier.wait();
        assert!(!thread_check_failed.load(Ordering::Acquire));
        assert_eq!(count.load(Ordering::Acquire), 200);
    }

    // This test will often freeze on other executors.
    #[test]
    fn test_nested_scopes() {
        let pool = TaskPool::new();
        let count = Arc::new(AtomicI32::new(0));

        pool.scope(|scope| {
            scope.spawn(async {
                pool.scope(|scope| {
                    scope.spawn(async {
                        count.fetch_add(1, Ordering::Relaxed);
                    });
                });
            });
        });

        assert_eq!(count.load(Ordering::Acquire), 1);
    }

    #[test]
    fn batch_scope_ignores_queued_and_running_tasks() {
        let pool = TaskPoolBuilder::new().num_threads(2).build();
        let started = Arc::new(Barrier::new(3));
        let release = Arc::new(Barrier::new(3));

        // Occupy all workers, then queue another task ahead of the batches.
        for _ in 0..2 {
            let (started, release) = (started.clone(), release.clone());
            pool.spawn(async move {
                started.wait();
                release.wait();
            })
            .detach();
        }
        started.wait();
        let queued_ran_on = Arc::new(OnceLock::new());
        let ran_on = queued_ran_on.clone();
        let queued = pool.spawn(async move { ran_on.set(thread::current().id()).unwrap() });

        // This returns although the workers are still blocked.
        let results = pool.batch_scope(|scope| (0..100).for_each(|i| scope.spawn(move || i)));
        let queued_ran_early = queued_ran_on.get().is_some();

        // Don't panic before the workers are released, or dropping the pool would block forever.
        release.wait();
        assert!(!queued_ran_early);
        assert!(results.into_iter().eq(0..100));
        block_on(queued);
        assert_ne!(queued_ran_on.get(), Some(&thread::current().id()));
    }

    #[test]
    fn batch_scope_waits_for_workers() {
        let pool = TaskPool::new();
        let caller = thread::current().id();

        // Both batches wait for each other, so one of them has to run on a worker.
        let run = |panic_on_worker: bool| {
            let both_started = &Barrier::new(2);
            std::panic::catch_unwind(AssertUnwindSafe(|| {
                pool.batch_scope(|scope| {
                    for _ in 0..2 {
                        scope.spawn(move || {
                            both_started.wait();
                            let on_worker = thread::current().id() != caller;
                            assert!(!(on_worker && panic_on_worker), "worker panicked");
                            on_worker
                        });
                    }
                })
            }))
        };

        let mut on_worker = run(false).unwrap();
        on_worker.sort_unstable();
        assert_eq!(on_worker, [false, true]);

        let payload = run(true).unwrap_err();
        assert_eq!(payload.downcast_ref(), Some(&"worker panicked"));
        assert_eq!(run(false).unwrap().len(), 2);
    }

    #[test]
    fn batch_scope_runs_tasks_of_the_calling_thread() {
        let pool = &TaskPool::new();
        let caller = thread::current().id();
        let main_thread_executor = TaskPool::get_thread_executor();
        let main_thread_executor = &*main_thread_executor;
        let both_started = &Barrier::new(2);

        // The batch on the worker needs the calling thread to run a task, which is what a schedule
        // with systems that are not `Send` does.
        let ran_on = pool.batch_scope(|scope| {
            for _ in 0..2 {
                scope.spawn(move || {
                    both_started.wait();
                    if thread::current().id() == caller {
                        return caller;
                    }
                    pool.scope_with_executor(false, Some(main_thread_executor), |scope| {
                        scope.spawn_on_external(async { thread::current().id() });
                    })[0]
                });
            }
        });
        assert_eq!(ran_on, [caller; 2]);
    }

    #[test]
    fn batch_scope_without_workers() {
        // `TaskPoolBuilder` always adds workers in tests.
        let pool = TaskPool {
            executor: Arc::new(crate::executor::Executor::new()),
            threads: Vec::new(),
            shutdown_tx: async_channel::unbounded().0,
        };
        let results = pool.batch_scope(|scope| (0..10).for_each(|i| scope.spawn(move || i)));
        assert!(results.into_iter().eq(0..10));
    }
}
