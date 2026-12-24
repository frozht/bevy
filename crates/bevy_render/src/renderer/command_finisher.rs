//! Finishes command encoders on other threads while later passes are still being recorded.

pub use implementation::CommandFinisher;
pub(super) use implementation::{FinishTime, FinishingCommandBuffer};

#[cfg(all(not(target_family = "wasm"), feature = "multi_threaded"))]
mod implementation {
    use alloc::{
        collections::VecDeque,
        sync::{Arc, Weak},
    };
    use bevy_ecs::resource::Resource;
    use bevy_platform::{
        sync::atomic::{AtomicU32, Ordering},
        time::Instant,
    };
    use bevy_tasks::{futures_lite::future::yield_now, ComputeTaskPool, TaskPool, ThreadExecutor};
    use core::{any::Any, mem, panic::AssertUnwindSafe};
    use std::{
        panic::catch_unwind,
        sync::{Condvar, Mutex},
    };
    use wgpu::{CommandBuffer, CommandEncoder};

    /// Finishes the command encoders of a [`RenderContext`] as soon as its system is done, instead
    /// of when [`PendingCommandBuffers::finish`] is called. The order of submission is the same.
    ///
    /// Two kinds of threads help. The first is the render thread, which has nothing to do while a
    /// schedule runs its systems on the [`ComputeTaskPool`]. The others are the workers of that
    /// pool, except for one, which is left to run the systems. Encoders that nobody has started by
    /// the time their command buffers are needed are finished then, as they would be without this.
    ///
    /// This resource only exists if the `multi_threaded` feature is enabled, and not on wasm. All
    /// encoders are finished at the end if it is removed from the render world, or if the
    /// environment variable `BEVY_FINISH_COMMANDS_EARLY` is set to `0`.
    ///
    /// [`RenderContext`]: super::super::RenderContext
    /// [`PendingCommandBuffers::finish`]: super::super::PendingCommandBuffers::finish
    #[derive(Resource)]
    pub struct CommandFinisher {
        queue: Arc<JobQueue<CommandBuffer>>,
        /// No thread is woken for encoders that are expected to finish in fewer nanoseconds.
        min_finish_nanos: u32,
    }

    impl Default for CommandFinisher {
        fn default() -> Self {
            Self {
                queue: Default::default(),
                // Waking a thread takes several microseconds, which delays the next system.
                min_finish_nanos: 30_000,
            }
        }
    }

    impl CommandFinisher {
        /// Makes the current thread the one that helps first. This should be the thread that runs
        /// the render schedules, and that calls [`PendingCommandBuffers::finish`] after them.
        ///
        /// [`PendingCommandBuffers::finish`]: super::super::PendingCommandBuffers::finish
        pub(in super::super) fn set_render_thread(&self) {
            self.queue.set_owner_thread(TaskPool::get_thread_executor());
        }

        /// Starts to finish an encoder of a system.
        ///
        /// `finish_time` is how long it took for the previous encoders of that system.
        pub(in super::super) fn finish(
            &self,
            encoder: CommandEncoder,
            system_name: &str,
            finish_time: &FinishTime,
        ) -> FinishingCommandBuffer {
            #[cfg(feature = "trace")]
            let system_name = system_name.to_owned();
            #[cfg(not(feature = "trace"))]
            let _ = system_name;

            let wake_helper = finish_time.0.load(Ordering::Relaxed) >= self.min_finish_nanos;
            let finish_time = finish_time.clone();
            let work = move || {
                #[cfg(feature = "trace")]
                let _span =
                    bevy_log::info_span!("finish_command_buffer", system = system_name).entered();
                let start = Instant::now();
                let command_buffer = encoder.finish();
                finish_time.record(start.elapsed().as_nanos());
                command_buffer
            };
            let pool = ComputeTaskPool::get();
            FinishingCommandBuffer(self.queue.push(pool, wake_helper, work))
        }

        /// Wakes helpers for all encoders, as those of tests finish at once.
        #[cfg(test)]
        pub(in super::super) fn always_wake() -> Self {
            Self {
                min_finish_nanos: 0,
                ..Default::default()
            }
        }
    }

    /// An estimate of how many nanoseconds it takes to finish the command encoders of a system.
    #[derive(Clone, Default)]
    pub(in super::super) struct FinishTime(Arc<AtomicU32>);

    impl FinishTime {
        fn record(&self, nanos: u128) {
            // A system can have several encoders, for example one per view. Forget the slow ones
            // slowly, because it is worth waking a thread for those.
            let previous = self.0.load(Ordering::Relaxed);
            let nanos = u32::try_from(nanos).unwrap_or(u32::MAX);
            self.0
                .store(nanos.max(previous - previous / 8), Ordering::Relaxed);
        }
    }

    /// A command buffer whose encoder is, or will be, finished by the first thread to get to it.
    #[derive(Clone)]
    pub(in super::super) struct FinishingCommandBuffer(Arc<Job<CommandBuffer>>);

    impl FinishingCommandBuffer {
        /// Whether a thread has started, or is done, finishing the encoder.
        pub fn is_started(&self) -> bool {
            self.0.is_started()
        }

        /// Finishes the encoder on this thread, unless a thread has started to do so.
        pub fn run(&self) {
            self.0.run();
        }

        /// Waits for the thread that has started to finish the encoder.
        ///
        /// Returns the payload of the panic if that has panicked. This must only be called once,
        /// and only after [`FinishingCommandBuffer::is_started`].
        pub fn wait(&self) -> Result<CommandBuffer, Box<dyn Any + Send>> {
            self.0.wait()
        }

        #[cfg(test)]
        pub fn from_work(work: impl FnOnce() -> CommandBuffer + Send + 'static) -> Self {
            Self(Arc::new(Job::new(work)))
        }
    }

    enum JobState<T> {
        Queued(Box<dyn FnOnce() -> T + Send>),
        Started,
        Done(Result<T, Box<dyn Any + Send>>),
    }

    struct Job<T> {
        state: Mutex<JobState<T>>,
        done: Condvar,
    }

    impl<T> Job<T> {
        fn new(work: impl FnOnce() -> T + Send + 'static) -> Self {
            Self {
                state: Mutex::new(JobState::Queued(Box::new(work))),
                done: Condvar::new(),
            }
        }

        fn is_started(&self) -> bool {
            !matches!(*self.state.lock().unwrap(), JobState::Queued(_))
        }

        fn run(&self) {
            let work = {
                let mut state = self.state.lock().unwrap();
                match mem::replace(&mut *state, JobState::Started) {
                    JobState::Queued(work) => work,
                    started => {
                        *state = started;
                        return;
                    }
                }
            };
            // The panic is propagated by the thread that needs the result.
            let result = catch_unwind(AssertUnwindSafe(work));
            *self.state.lock().unwrap() = JobState::Done(result);
            self.done.notify_all();
        }

        /// This blocks the thread, without running any tasks. That can't deadlock, because the job
        /// is already running on another thread, and finishing an encoder doesn't depend on tasks.
        fn wait(&self) -> Result<T, Box<dyn Any + Send>> {
            let state = self.state.lock().unwrap();
            let mut state = self
                .done
                .wait_while(state, |state| !matches!(state, JobState::Done(_)))
                .unwrap();
            let JobState::Done(result) = mem::replace(&mut *state, JobState::Started) else {
                unreachable!("waited until the job is done");
            };
            result
        }
    }

    /// Jobs that helpers can start before their results are needed.
    struct JobQueue<T>(Mutex<JobQueueState<T>>);

    struct JobQueueState<T> {
        /// The jobs in the order they were added. Some may have been started, or even dropped, by
        /// the thread that needs their results.
        jobs: VecDeque<Weak<Job<T>>>,
        /// Runs tasks on the thread that needs the results, whenever that waits for a scope.
        owner_thread: Option<Arc<ThreadExecutor<'static>>>,
        /// Whether a [`JobQueue::help`] task is queued or running on `owner_thread`.
        owner_helps: bool,
        /// The number of [`JobQueue::help`] tasks that are queued or running on the task pool.
        workers: usize,
    }

    impl<T> Default for JobQueue<T> {
        fn default() -> Self {
            Self(Mutex::new(JobQueueState {
                jobs: VecDeque::new(),
                owner_thread: None,
                owner_helps: false,
                workers: 0,
            }))
        }
    }

    #[derive(Clone, Copy)]
    enum Helper {
        Owner,
        Worker,
    }

    impl<T: Send + 'static> JobQueue<T> {
        fn set_owner_thread(&self, executor: Arc<ThreadExecutor<'static>>) {
            let mut state = self.0.lock().unwrap();
            if !state
                .owner_thread
                .as_ref()
                .is_some_and(|owner| owner.is_same(&executor))
            {
                state.owner_thread = Some(executor);
                state.owner_helps = false;
            }
        }

        /// Adds a job for the helpers. If `wake_helper` is false, then only helpers that are
        /// already awake may start it.
        fn push(
            self: &Arc<Self>,
            pool: &TaskPool,
            wake_helper: bool,
            work: impl FnOnce() -> T + Send + 'static,
        ) -> Arc<Job<T>> {
            let job = Arc::new(Job::new(work));

            let mut state = self.0.lock().unwrap();
            while state.jobs.front().is_some_and(|job| job.strong_count() == 0) {
                state.jobs.pop_front();
            }
            state.jobs.push_back(Arc::downgrade(&job));
            if !wake_helper {
                return job;
            }

            // The owner is only idle if this is called from another thread.
            let idle_owner = state
                .owner_thread
                .as_ref()
                .filter(|owner| !state.owner_helps && owner.ticker().is_none())
                .cloned();
            if let Some(owner) = idle_owner {
                state.owner_helps = true;
                drop(state);
                owner.spawn(self.clone().help(Helper::Owner)).detach();
            } else if state.workers + 1 < pool.thread_num() {
                state.workers += 1;
                drop(state);
                pool.spawn(self.clone().help(Helper::Worker)).detach();
            }
            job
        }

        /// Runs jobs until there are none left.
        async fn help(self: Arc<Self>, helper: Helper) {
            while let Some(job) = self.next_job(helper) {
                job.run();
                drop(job);
                // Let the thread run the next system first if it is already waiting.
                yield_now().await;
            }
        }

        /// Returns a job, or removes the helper if there are none.
        fn next_job(&self, helper: Helper) -> Option<Arc<Job<T>>> {
            let mut state = self.0.lock().unwrap();
            while let Some(job) = state.jobs.pop_front() {
                if let Some(job) = job.upgrade() {
                    return Some(job);
                }
            }
            match helper {
                Helper::Owner => state.owner_helps = false,
                Helper::Worker => state.workers -= 1,
            }
            None
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use bevy_tasks::{block_on, TaskPoolBuilder};
        use core::time::Duration;
        use std::{
            sync::{mpsc, Barrier},
            thread::{self, ThreadId},
        };

        fn pool(threads: usize) -> TaskPool {
            TaskPoolBuilder::new().num_threads(threads).build()
        }

        #[test]
        fn workers_run_jobs_before_they_are_needed() {
            let (queue, pool) = (Arc::new(JobQueue::default()), pool(2));
            let (sender, receiver) = mpsc::channel();
            let job = queue.push(&pool, true, move || {
                sender.send(()).unwrap();
                thread::current().id()
            });

            // Nothing but a helper can run it, as this thread has not asked for the result.
            receiver.recv_timeout(Duration::from_secs(10)).unwrap();
            assert!(job.is_started());
            assert_ne!(job.wait().unwrap(), thread::current().id());
        }

        #[test]
        fn one_worker_is_left_for_systems() {
            let (queue, pool) = (Arc::new(JobQueue::default()), pool(3));
            let blocked = Arc::new(Barrier::new(3));
            let release = Arc::new(Barrier::new(3));
            let jobs: Vec<_> = (0..10)
                .map(|index| {
                    let (blocked, release) = (blocked.clone(), release.clone());
                    queue.push(&pool, true, move || {
                        if index < 2 {
                            blocked.wait();
                            release.wait();
                        }
                    })
                })
                .collect();
            blocked.wait();

            // Two workers are blocked, so this would not return if the last one was as well.
            block_on(pool.spawn(async {}));
            let workers = queue.0.lock().unwrap().workers;
            let started = jobs.iter().filter(|job| job.is_started()).count();

            // Don't panic before the workers are released, or dropping the pool would block forever.
            release.wait();
            assert_eq!((workers, started), (2, 2));
            jobs.iter().for_each(|job| {
                job.run();
                job.wait().unwrap();
            });
        }

        #[test]
        fn a_single_worker_is_never_used() {
            let (queue, pool) = (Arc::new(JobQueue::default()), pool(1));
            let job = queue.push(&pool, true, || thread::current().id());
            block_on(pool.spawn(async {}));
            assert!(!job.is_started());
            job.run();
            assert_eq!(job.wait().unwrap(), thread::current().id());
        }

        #[test]
        fn owner_thread_helps_while_it_waits_for_systems() {
            let (queue, pool) = (Arc::new(JobQueue::<ThreadId>::default()), pool(1));
            queue.set_owner_thread(TaskPool::get_thread_executor());

            // There are no workers that may help, and the system doesn't return before the job is
            // done, so only this thread can run it.
            let ran_on = pool.scope_with_executor(false, None, |scope| {
                scope.spawn(async {
                    let job = queue.push(&pool, true, || thread::current().id());
                    (thread::current().id(), job.wait().unwrap())
                });
            });
            let (system, job) = ran_on[0];
            assert_ne!(system, thread::current().id());
            assert_eq!(job, thread::current().id());
        }

        #[test]
        fn owner_thread_does_not_wake_itself() {
            let (queue, pool) = (Arc::new(JobQueue::default()), pool(1));
            queue.set_owner_thread(TaskPool::get_thread_executor());
            let job = queue.push(&pool, true, || ());
            assert!(!queue.0.lock().unwrap().owner_helps);
            assert!(!job.is_started());
        }

        #[test]
        fn small_jobs_wake_nobody_and_are_forgotten() {
            let (queue, pool) = (Arc::new(JobQueue::default()), pool(4));
            for index in 0..100 {
                let job = queue.push(&pool, false, move || index);
                assert!(!job.is_started());
                job.run();
                assert_eq!(job.wait().unwrap(), index);
            }
            let state = queue.0.lock().unwrap();
            assert_eq!(state.workers, 0);
            assert_eq!(state.jobs.len(), 1);
        }

        #[test]
        fn jobs_run_once_and_keep_their_results() {
            let (queue, pool) = (Arc::new(JobQueue::default()), pool(4));
            queue.set_owner_thread(TaskPool::get_thread_executor());
            for _ in 0..200 {
                // The helpers and this thread contend for the jobs. A job that runs twice would
                // panic, as its work is gone.
                let jobs = pool.scope_with_executor(false, None, |scope| {
                    for index in 0..32 {
                        let (queue, pool) = (&queue, &pool);
                        scope.spawn(async move {
                            queue.push(pool, index % 3 != 0, move || index)
                        });
                    }
                });
                jobs.iter().for_each(|job| job.run());
                let results = jobs.iter().map(|job| job.wait().unwrap());
                assert!(results.eq(0..32));
            }
        }

        #[test]
        fn panics_reach_the_thread_that_waits() {
            let (queue, pool) = (Arc::new(JobQueue::<()>::default()), pool(2));
            let job = queue.push(&pool, true, || panic!("job panicked"));
            job.run();
            let payload = job.wait().unwrap_err();
            assert_eq!(payload.downcast_ref(), Some(&"job panicked"));

            // The helpers still work.
            let (sender, receiver) = mpsc::channel();
            let _job = queue.push(&pool, true, move || sender.send(()).unwrap());
            receiver.recv_timeout(Duration::from_secs(10)).unwrap();
        }

        #[test]
        fn slow_encoders_are_remembered_for_a_while() {
            let time = FinishTime::default();
            time.record(80_000);
            time.record(1_000);
            assert_eq!(time.0.load(Ordering::Relaxed), 70_000);
            for _ in 0..100 {
                time.record(1_000);
            }
            assert!(time.0.load(Ordering::Relaxed) < 2_000);
            time.record(u128::MAX);
            assert_eq!(time.0.load(Ordering::Relaxed), u32::MAX);
        }
    }
}

/// Without other threads, encoders are only finished once their command buffers are needed. These
/// types can't be constructed.
#[cfg(any(target_family = "wasm", not(feature = "multi_threaded")))]
mod implementation {
    use bevy_ecs::resource::Resource;
    use core::{any::Any, convert::Infallible};
    use wgpu::{CommandBuffer, CommandEncoder};

    /// Finishes command encoders as soon as they are recorded. This requires the `multi_threaded`
    /// feature, and isn't supported on wasm.
    #[derive(Resource)]
    pub struct CommandFinisher(Infallible);

    impl CommandFinisher {
        pub(in super::super) fn set_render_thread(&self) {
            match self.0 {}
        }

        pub(in super::super) fn finish(
            &self,
            _encoder: CommandEncoder,
            _system_name: &str,
            _finish_time: &FinishTime,
        ) -> FinishingCommandBuffer {
            match self.0 {}
        }
    }

    #[derive(Default)]
    pub(in super::super) struct FinishTime;

    #[derive(Clone)]
    pub(in super::super) struct FinishingCommandBuffer(Infallible);

    impl FinishingCommandBuffer {
        pub fn is_started(&self) -> bool {
            match self.0 {}
        }

        #[cfg(not(target_family = "wasm"))]
        pub fn run(&self) {
            match self.0 {}
        }

        pub fn wait(&self) -> Result<CommandBuffer, Box<dyn Any + Send>> {
            match self.0 {}
        }
    }
}
