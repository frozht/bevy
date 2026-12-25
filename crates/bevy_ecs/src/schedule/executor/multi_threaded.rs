use alloc::{boxed::Box, vec::Vec};
use bevy_platform::cell::SyncUnsafeCell;
use bevy_platform::{sync::Arc, time::Instant};
use bevy_tasks::{ComputeTaskPool, Scope, TaskPool, ThreadExecutor};
use concurrent_queue::ConcurrentQueue;
use core::{any::Any, panic::AssertUnwindSafe};
use fixedbitset::FixedBitSet;
use std::{
    sync::{Mutex, MutexGuard, PoisonError},
    thread::{self, ThreadId},
};

#[cfg(feature = "trace")]
use tracing::{info_span, Span};

use crate::{
    error::{BevyError, ErrorContext, ErrorHandler, Result},
    prelude::Resource,
    schedule::{
        is_apply_deferred, ApplyDeferred, ConditionWithAccess, SystemExecutor, SystemSchedule,
        SystemWithAccess,
    },
    system::{BoxedSystem, RunSystemError, ScheduleSystem, System},
    world::{unsafe_world_cell::UnsafeWorldCell, World},
};
#[cfg(feature = "hotpatching")]
use crate::{prelude::DetectChanges, HotPatchChanges};

use super::{
    __rust_begin_short_backtrace,
    inline_systems::{
        inline_systems_enabled, InSystem, InlineRun, InlineSettings, Placement, RunTimes,
        ThreadRole,
    },
    slow_systems::SlowSystemLog,
};

/// Borrowed data used by the [`MultiThreadedExecutor`].
struct Environment<'env, 'sys> {
    executor: &'env MultiThreadedExecutor,
    systems: &'sys [SyncUnsafeCell<SystemWithAccess>],
    conditions: SyncUnsafeCell<Conditions<'sys>>,
    world_cell: UnsafeWorldCell<'env>,
    /// Set if threads may run systems that they find ready by themselves.
    inline_settings: Option<InlineSettings>,
    /// The thread that runs the schedule.
    scope_thread: ThreadId,
    /// The executor for systems with non-`Send` access, if it isn't the one of the scope's thread.
    other_local_executor: Option<&'env ThreadExecutor<'static>>,
    slow_system_log: Option<SlowSystemLog>,
}

struct Conditions<'a> {
    system_conditions: &'a mut [Vec<ConditionWithAccess>],
    set_conditions: &'a mut [Vec<ConditionWithAccess>],
    sets_with_conditions_of_systems: &'a [FixedBitSet],
    systems_in_sets_with_conditions: &'a [FixedBitSet],
}

impl<'env, 'sys> Environment<'env, 'sys> {
    fn new(
        executor: &'env MultiThreadedExecutor,
        schedule: &'sys mut SystemSchedule,
        world: &'env mut World,
        local_executor: Option<&'env ThreadExecutor<'static>>,
    ) -> Self {
        let inline_settings = inline_systems_enabled().then(InlineSettings::load);
        #[cfg(test)]
        let inline_settings = executor.inline_settings.unwrap_or(inline_settings);

        Environment {
            slow_system_log: SlowSystemLog::new(schedule),
            executor,
            systems: SyncUnsafeCell::from_mut(schedule.systems.as_mut_slice()).as_slice_of_cells(),
            conditions: SyncUnsafeCell::new(Conditions {
                system_conditions: &mut schedule.system_conditions,
                set_conditions: &mut schedule.set_conditions,
                sets_with_conditions_of_systems: &schedule.sets_with_conditions_of_systems,
                systems_in_sets_with_conditions: &schedule.systems_in_sets_with_conditions,
            }),
            world_cell: world.as_unsafe_world_cell(),
            inline_settings,
            scope_thread: thread::current().id(),
            other_local_executor: local_executor.filter(|executor| !executor.is_current_thread()),
        }
    }

    /// What the current thread may do for this schedule.
    fn thread_role(&self) -> ThreadRole {
        if InSystem::get() {
            ThreadRole::Busy
        } else if thread::current().id() == self.scope_thread {
            ThreadRole::Scope
        } else if self
            .other_local_executor
            .is_some_and(ThreadExecutor::is_current_thread)
        {
            ThreadRole::Busy
        } else {
            ThreadRole::Worker
        }
    }
}

/// Per-system data used by the [`MultiThreadedExecutor`].
// Copied here because it can't be read from the system when it's running.
struct SystemTaskMetadata {
    /// The set of systems whose `component_access_set()` conflicts with this one.
    conflicting_systems: FixedBitSet,
    /// The set of systems whose `component_access_set()` conflicts with this system's conditions.
    /// Note that this is separate from `conflicting_systems` to handle the case where
    /// a system is skipped by an earlier system set condition or system stepping,
    /// and needs access to run its conditions but not for itself.
    condition_conflicting_systems: FixedBitSet,
    /// Indices of the systems that directly depend on the system.
    dependents: Vec<usize>,
    /// Is `true` if the system does not access `!Send` data.
    is_send: bool,
    /// Is `true` if the system is exclusive.
    is_exclusive: bool,
}

/// The result of running a system that is sent across a channel.
struct SystemResult {
    system_index: usize,
}

/// Runs the schedule using a thread pool. Non-conflicting systems can run in parallel.
pub struct MultiThreadedExecutor {
    /// The running state, protected by a mutex so that a reference to the executor can be shared across tasks.
    state: Mutex<ExecutorState>,
    /// Queue of system completion events.
    system_completion: ConcurrentQueue<SystemResult>,
    /// Setting when true applies deferred system buffers after all systems have run
    apply_final_deferred: bool,
    /// When set, tells the executor that a thread has panicked.
    panic_payload: Mutex<Option<Box<dyn Any + Send>>>,
    starting_systems: FixedBitSet,
    /// How long the systems take, to decide where to run them.
    run_times: RunTimes,
    /// Overrides the settings that are shared by all tests.
    #[cfg(test)]
    inline_settings: Option<Option<InlineSettings>>,
    /// The number of tasks that were spawned for systems.
    #[cfg(test)]
    spawned_tasks: Arc<core::sync::atomic::AtomicUsize>,
    /// Cached tracing span
    #[cfg(feature = "trace")]
    executor_span: Span,
}

/// The state of the executor while running.
pub struct ExecutorState {
    /// Metadata for scheduling and running system tasks.
    system_task_metadata: Vec<SystemTaskMetadata>,
    /// The set of systems whose `component_access_set()` conflicts with this system set's conditions.
    set_condition_conflicting_systems: Vec<FixedBitSet>,
    /// Returns `true` if a system with non-`Send` access is running.
    local_thread_running: bool,
    /// Returns `true` if an exclusive system is running.
    exclusive_running: bool,
    /// The number of systems that are running.
    num_running_systems: usize,
    /// The number of dependencies each system has that have not been satisfied. A dependency
    /// is satisfied when the predecessor completes.
    num_dependencies_remaining: Vec<usize>,
    /// System sets whose conditions have been evaluated.
    evaluated_sets: FixedBitSet,
    /// Systems that have no remaining dependencies and are waiting to run.
    ready_systems: FixedBitSet,
    /// copy of `ready_systems`
    ready_systems_copy: FixedBitSet,
    /// Systems that are running.
    running_systems: FixedBitSet,
    /// Systems that got skipped.
    skipped_systems: FixedBitSet,
    /// Systems whose conditions have been evaluated and were run or skipped.
    completed_systems: FixedBitSet,
    /// Systems that have run but have not had their buffers applied.
    unapplied_systems: FixedBitSet,
}

/// References to data required by the executor.
/// This is copied to each system task so that can invoke the executor when they complete.
// These all need to outlive 'scope in order to be sent to new tasks,
// and keeping them all in a struct means we can use lifetime elision.
#[derive(Copy, Clone)]
struct Context<'scope, 'env, 'sys> {
    environment: &'env Environment<'env, 'sys>,
    scope: &'scope Scope<'scope, 'env, ()>,
    error_handler: ErrorHandler,
}

impl Default for MultiThreadedExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemExecutor for MultiThreadedExecutor {
    fn init(&mut self, schedule: &SystemSchedule) {
        // If a tick panicked, the next run resets the rest of the state.
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        // pre-allocate space
        let sys_count = schedule.system_ids.len();
        let set_count = schedule.set_ids.len();

        self.system_completion = ConcurrentQueue::bounded(sys_count.max(1));
        self.starting_systems = FixedBitSet::with_capacity(sys_count);
        self.run_times = RunTimes::new(sys_count);
        state.evaluated_sets = FixedBitSet::with_capacity(set_count);
        state.ready_systems = FixedBitSet::with_capacity(sys_count);
        state.ready_systems_copy = FixedBitSet::with_capacity(sys_count);
        state.running_systems = FixedBitSet::with_capacity(sys_count);
        state.completed_systems = FixedBitSet::with_capacity(sys_count);
        state.skipped_systems = FixedBitSet::with_capacity(sys_count);
        state.unapplied_systems = FixedBitSet::with_capacity(sys_count);

        state.system_task_metadata = Vec::with_capacity(sys_count);
        for index in 0..sys_count {
            state.system_task_metadata.push(SystemTaskMetadata {
                conflicting_systems: FixedBitSet::with_capacity(sys_count),
                condition_conflicting_systems: FixedBitSet::with_capacity(sys_count),
                dependents: schedule.system_dependents[index].clone(),
                is_send: schedule.systems[index].system.is_send(),
                is_exclusive: schedule.systems[index].access.is_exclusive(),
            });
            // A system with no dependencies is a starting system.
            if schedule.system_dependencies[index] == 0 {
                self.starting_systems.insert(index);
            }
        }

        {
            #[cfg(feature = "trace")]
            let _span = info_span!("calculate conflicting systems").entered();
            for index1 in 0..sys_count {
                let system1 = &schedule.systems[index1];
                for index2 in 0..index1 {
                    let system2 = &schedule.systems[index2];
                    if !system2.access.is_compatible(&system1.access) {
                        state.system_task_metadata[index1]
                            .conflicting_systems
                            .insert(index2);
                        state.system_task_metadata[index2]
                            .conflicting_systems
                            .insert(index1);
                    }
                }

                for index2 in 0..sys_count {
                    let system2 = &schedule.systems[index2];
                    if schedule.system_conditions[index1]
                        .iter()
                        .any(|condition| !system2.access.is_compatible(&condition.access))
                    {
                        state.system_task_metadata[index1]
                            .condition_conflicting_systems
                            .insert(index2);
                    }
                }
            }

            state.set_condition_conflicting_systems.clear();
            state.set_condition_conflicting_systems.reserve(set_count);
            for set_idx in 0..set_count {
                let mut conflicting_systems = FixedBitSet::with_capacity(sys_count);
                for sys_index in 0..sys_count {
                    let system = &schedule.systems[sys_index];
                    if schedule.set_conditions[set_idx]
                        .iter()
                        .any(|condition| !system.access.is_compatible(&condition.access))
                    {
                        conflicting_systems.insert(sys_index);
                    }
                }
                state
                    .set_condition_conflicting_systems
                    .push(conflicting_systems);
            }
        }

        state.num_dependencies_remaining = Vec::with_capacity(sys_count);
    }

    fn run(
        &mut self,
        schedule: &mut SystemSchedule,
        world: &mut World,
        _skip_systems: Option<&FixedBitSet>,
        error_handler: ErrorHandler,
    ) {
        if self.state.is_poisoned() {
            self.reset_after_panic_in_tick();
        }
        let state = self.state.get_mut().unwrap();
        // reset counts
        if schedule.systems.is_empty() {
            return;
        }
        state.num_running_systems = 0;
        state
            .num_dependencies_remaining
            .clone_from(&schedule.system_dependencies);
        state.ready_systems.clone_from(&self.starting_systems);

        // If stepping is enabled, make sure we skip those systems that should
        // not be run.
        #[cfg(feature = "bevy_debug_stepping")]
        if let Some(skipped_systems) = _skip_systems {
            debug_assert_eq!(skipped_systems.len(), state.completed_systems.len());
            // mark skipped systems as completed
            state.completed_systems |= skipped_systems;

            // signal the dependencies for each of the skipped systems, as
            // though they had run
            for system_index in skipped_systems.ones() {
                state.signal_dependents(system_index);
                state.ready_systems.remove(system_index);
            }
        }

        let thread_executor = world
            .get_resource::<MainThreadExecutor>()
            .map(|e| e.0.clone());
        let thread_executor = thread_executor.as_deref();

        let environment = &Environment::new(self, schedule, world, thread_executor);

        let task_pool = ComputeTaskPool::get_or_init(TaskPool::default);
        // This schedule can run inside of a system of another one, but that is not relevant for it.
        let not_in_system = InSystem::set(false);
        if environment.inline_settings.is_some() {
            task_pool.scope_with_executor_single_wake(false, thread_executor, |scope| {
                let context = Context {
                    environment,
                    scope,
                    error_handler,
                };
                // SAFETY: No systems are passed.
                unsafe { context.run_inline(Vec::new()) };
            });
        } else {
            task_pool.scope_with_executor(false, thread_executor, |scope| {
                let context = Context {
                    environment,
                    scope,
                    error_handler,
                };

                // The first tick won't need to process finished systems, but we still need to run the loop in
                // tick_executor() in case a system completes while the first tick still holds the mutex.
                context.tick_executor(None);
            });
        }
        drop(not_in_system);

        // End the borrows of self and world in environment by copying out the reference to systems.
        let systems = environment.systems;
        let slow_system_log = environment.slow_system_log;

        let state = self.state.get_mut().unwrap();
        if self.apply_final_deferred {
            // Do one final apply buffers after all systems have completed
            // Commands should be applied while on the scope's thread, not the executor's thread
            let res = apply_deferred(
                &state.unapplied_systems,
                systems,
                world,
                error_handler,
                slow_system_log,
            );
            if let Err(payload) = res {
                let panic_payload = self.panic_payload.get_mut().unwrap();
                *panic_payload = Some(payload);
            }
            state.unapplied_systems.clear();
        }

        debug_assert!(state.ready_systems.is_clear());
        debug_assert!(state.running_systems.is_clear());
        state.evaluated_sets.clear();
        state.skipped_systems.clear();
        state.completed_systems.clear();

        // check to see if there was a panic, now that the state is ready for the next run
        let payload = self.panic_payload.get_mut().unwrap();
        if let Some(payload) = payload.take() {
            std::panic::resume_unwind(payload);
        }
    }

    fn set_apply_final_deferred(&mut self, value: bool) {
        self.apply_final_deferred = value;
    }
}

impl<'scope, 'env: 'scope, 'sys> Context<'scope, 'env, 'sys> {
    /// Reports a system as completed, and starts those that are ready now.
    fn system_completed(&self, system_index: usize, res: Result<(), Box<dyn Any + Send>>) {
        self.report_completion(system_index, res);
        if self.environment.inline_settings.is_some() {
            // SAFETY: No systems are passed.
            unsafe { self.run_inline(Vec::new()) };
        } else {
            self.tick_executor(None);
        }
    }

    /// Reports a system as completed. The current thread has to tick the executor after this.
    fn report_completion(&self, system_index: usize, res: Result<(), Box<dyn Any + Send>>) {
        // tell the executor that the system finished
        self.environment
            .executor
            .system_completion
            .push(SystemResult { system_index })
            .unwrap_or_else(|error| unreachable!("{}", error));
        if let Err(payload) = res {
            // set the payload to propagate the error
            let mut panic_payload = self.environment.executor.panic_payload.lock().unwrap();
            *panic_payload = Some(payload);
        }
    }

    /// Runs the systems in `claimed`, and then those that the current thread finds ready and that
    /// aren't worth waking another thread. Tasks are spawned for the others.
    ///
    /// The systems in `claimed` are those that the executor state lists as running, but which no
    /// thread has started. Without any, this starts by looking for ready systems.
    ///
    /// # Safety
    /// For every system in `claimed`, until this reports it as completed:
    /// - Nothing else runs or borrows the system, and it isn't in `claimed` twice.
    /// - The system must not be exclusive.
    /// - `world_cell` must have permission to access the world data used by the system.
    unsafe fn run_inline(&self, claimed: Vec<usize>) {
        let Some(settings) = self.environment.inline_settings else {
            unreachable!("systems only run inline if there are settings for it");
        };
        let mut run = InlineRun::new(settings, self.environment.thread_role(), claimed);
        if !run.has_next_system() {
            self.tick_executor(Some(&mut run));
        }
        while let Some(system_index) = run.next_system() {
            let start = Instant::now();
            // SAFETY: Either the caller passed the system and ensures this, or `tick_executor` added
            // it to `run`. Then it was claimed for this thread, so it isn't running, and no systems
            // with conflicting access are. Exclusive systems are never added.
            let res = unsafe { self.run_system(system_index) };
            let end = Instant::now();
            run.ran(start, end);
            self.environment
                .executor
                .run_times
                .record(system_index, end - start);
            self.report_completion(system_index, res);
            self.tick_executor(Some(&mut run));
        }
    }

    /// # Safety
    /// - The system must not be running or exclusive.
    /// - `world_cell` must have permission to access the world data used by the system.
    unsafe fn run_system(&self, system_index: usize) -> Result<(), Box<dyn Any + Send>> {
        let _in_system = InSystem::set(true);
        handle_errors(
            |system| {
                // SAFETY:
                // - The caller ensures that we have permission to
                // access the world data used by the system.
                // - `is_exclusive` returned false
                unsafe {
                    __rust_begin_short_backtrace::run_unsafe(system, self.environment.world_cell)
                }
            },
            // SAFETY: this system is not running, no other reference exists
            unsafe { &mut (*self.environment.systems[system_index].get()).system },
            self.error_handler,
            "System panicked",
            self.environment.slow_system_log,
            "system",
        )
    }

    #[expect(
        clippy::mut_from_ref,
        reason = "Field is only accessed here and is guarded by lock with a documented safety comment"
    )]
    fn try_lock<'a>(&'a self) -> Option<(&'a mut Conditions<'sys>, MutexGuard<'a, ExecutorState>)> {
        let guard = self.environment.executor.state.try_lock().ok()?;
        // SAFETY: This is an exclusive access as no other location fetches conditions mutably, and
        // is synchronized by the lock on the executor state.
        let conditions = unsafe { &mut *self.environment.conditions.get() };
        Some((conditions, guard))
    }

    /// Handles completed systems, and starts those that are ready.
    ///
    /// If `inline_run` is set, some of them are added to it. The caller then has to run these and
    /// tick the executor again after each, even if another thread holds the lock at the moment.
    fn tick_executor(&self, mut inline_run: Option<&mut InlineRun>) {
        // Ensure that the executor handles any events pushed to the system_completion queue by this thread.
        // If this thread acquires the lock, the executor runs after the push() and they are processed.
        // If this thread does not acquire the lock, then the is_empty() check on the other thread runs
        // after the lock is released, which is after try_lock() failed, which is after the push()
        // on this thread, so the is_empty() check will see the new events and loop.
        loop {
            let Some((conditions, mut guard)) = self.try_lock() else {
                return;
            };
            guard.tick(self, conditions, inline_run.as_deref_mut());
            // Make sure we drop the guard before checking system_completion.is_empty(), or we could lose events.
            drop(guard);
            if self.environment.executor.system_completion.is_empty() {
                return;
            }
        }
    }
}

impl MultiThreadedExecutor {
    /// Creates a new `multi_threaded` executor for use with a [`Schedule`].
    ///
    /// [`Schedule`]: crate::schedule::Schedule
    pub fn new() -> Self {
        Self {
            state: Mutex::new(ExecutorState::new()),
            system_completion: ConcurrentQueue::unbounded(),
            starting_systems: FixedBitSet::new(),
            run_times: RunTimes::default(),
            #[cfg(test)]
            inline_settings: None,
            #[cfg(test)]
            spawned_tasks: Arc::default(),
            apply_final_deferred: true,
            panic_payload: Mutex::new(None),
            #[cfg(feature = "trace")]
            executor_span: info_span!("multithreaded executor"),
        }
    }

    /// Forgets the last run, which ended in the middle of a tick. This happens if the error handler
    /// of a run condition panics.
    #[cold]
    fn reset_after_panic_in_tick(&mut self) {
        self.state.clear_poison();
        let state = self.state.get_mut().unwrap();
        state.local_thread_running = false;
        state.exclusive_running = false;
        state.running_systems.clear();
        state.evaluated_sets.clear();
        state.skipped_systems.clear();
        state.completed_systems.clear();
        // Systems could still complete after the panic.
        while self.system_completion.pop().is_ok() {}
        *self.panic_payload.get_mut().unwrap() = None;
    }

    #[cfg(test)]
    fn count_spawned_task(&self) {
        self.spawned_tasks
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }
}

impl ExecutorState {
    fn new() -> Self {
        Self {
            system_task_metadata: Vec::new(),
            set_condition_conflicting_systems: Vec::new(),
            num_running_systems: 0,
            num_dependencies_remaining: Vec::new(),
            local_thread_running: false,
            exclusive_running: false,
            evaluated_sets: FixedBitSet::new(),
            ready_systems: FixedBitSet::new(),
            ready_systems_copy: FixedBitSet::new(),
            running_systems: FixedBitSet::new(),
            skipped_systems: FixedBitSet::new(),
            completed_systems: FixedBitSet::new(),
            unapplied_systems: FixedBitSet::new(),
        }
    }

    fn tick(
        &mut self,
        context: &Context,
        conditions: &mut Conditions,
        inline_run: Option<&mut InlineRun>,
    ) {
        #[cfg(feature = "trace")]
        let _span = context.environment.executor.executor_span.enter();

        for result in context.environment.executor.system_completion.try_iter() {
            self.finish_system_and_handle_dependents(result);
        }

        // SAFETY:
        // - `finish_system_and_handle_dependents` has updated the currently running systems.
        // - `rebuild_active_access` locks access for all currently running systems.
        unsafe {
            self.spawn_system_tasks(context, conditions, inline_run);
        }
    }

    /// # Safety
    /// - Caller must ensure that `self.ready_systems` does not contain any systems that
    ///   have been mutably borrowed (such as the systems currently running).
    /// - `world_cell` must have permission to access all world data (not counting
    ///   any world data that is claimed by systems currently running on this executor).
    unsafe fn spawn_system_tasks(
        &mut self,
        context: &Context,
        conditions: &mut Conditions,
        mut inline_run: Option<&mut InlineRun>,
    ) {
        if self.exclusive_running {
            return;
        }

        let run_times = &context.environment.executor.run_times;
        if let Some(inline_run) = &mut inline_run {
            inline_run.update_room(run_times);
        }

        #[cfg(feature = "hotpatching")]
        #[expect(
            clippy::undocumented_unsafe_blocks,
            reason = "This actually could result in UB if a system tries to mutate
            `HotPatchChanges`. We allow this as the resource only exists with the `hotpatching` feature.
            and `hotpatching` should never be enabled in release."
        )]
        #[cfg(feature = "hotpatching")]
        let hotpatch_tick = unsafe {
            context
                .environment
                .world_cell
                .get_resource_ref::<HotPatchChanges>()
        }
        .map(|r| r.last_changed())
        .unwrap_or_default();

        // can't borrow since loop mutably borrows `self`
        let mut ready_systems = core::mem::take(&mut self.ready_systems_copy);

        // Skipping systems may cause their dependents to become ready immediately.
        // If that happens, we need to run again immediately or we may fail to spawn those dependents.
        let mut check_for_new_ready_systems = true;
        while check_for_new_ready_systems {
            check_for_new_ready_systems = false;

            ready_systems.clone_from(&self.ready_systems);

            for system_index in ready_systems.ones() {
                debug_assert!(!self.running_systems.contains(system_index));
                // SAFETY: Caller assured that these systems are not running.
                // Therefore, no other reference to this system exists and there is no aliasing.
                let system =
                    &mut unsafe { &mut *context.environment.systems[system_index].get() }.system;

                #[cfg(feature = "hotpatching")]
                if hotpatch_tick.is_newer_than(
                    system.get_last_run(),
                    context.environment.world_cell.change_tick(),
                ) {
                    system.refresh_hotpatch();
                }

                if !self.can_run(system_index, conditions) {
                    // NOTE: exclusive systems with ambiguities are susceptible to
                    // being significantly displaced here (compared to single-threaded order)
                    // if systems after them in topological order can run
                    // if that becomes an issue, `break;` if exclusive system
                    continue;
                }

                self.ready_systems.remove(system_index);

                // SAFETY: `can_run` returned true, which means that:
                // - There can be no systems running whose accesses would conflict with any conditions.
                if unsafe {
                    !self.should_run(
                        system_index,
                        system,
                        conditions,
                        context.environment.world_cell,
                        context.error_handler,
                    )
                } {
                    self.skip_system_and_signal_dependents(system_index);
                    // signal_dependents may have set more systems to ready.
                    check_for_new_ready_systems = true;
                    continue;
                }

                self.running_systems.insert(system_index);
                self.num_running_systems += 1;

                if self.system_task_metadata[system_index].is_exclusive {
                    // SAFETY: `can_run` returned true for this system,
                    // which means no systems are currently borrowed.
                    unsafe {
                        self.spawn_exclusive_system_task(context, system_index);
                    }
                    check_for_new_ready_systems = false;
                    break;
                }

                if let Some(inline_run) = &mut inline_run
                    && self.system_task_metadata[system_index].is_send
                    && inline_run.place(system_index, run_times) == Placement::Taken
                {
                    continue;
                }

                // SAFETY:
                // - Caller ensured no other reference to this system exists.
                // - `system_task_metadata[system_index].is_exclusive` is `false`,
                //   so `System::is_exclusive` returned `false` when we called it.
                // - `can_run` returned true, so no systems with conflicting world access are running.
                unsafe {
                    self.spawn_system_task(context, system_index);
                }
            }
        }

        // give back
        self.ready_systems_copy = ready_systems;

        if let Some(inline_run) = inline_run {
            // SAFETY: The systems that `inline_run` took are neither exclusive nor running, and
            // `can_run` returned true for them, so no systems with conflicting access are running.
            unsafe {
                self.spawn_remaining_tasks(context, inline_run);
            }
        }
    }

    /// Spawns tasks for the systems that `inline_run` took, but that its thread shouldn't run.
    ///
    /// # Safety
    /// - The systems must not be running or exclusive.
    /// - `world_cell` must have permission to access the world data used by them.
    unsafe fn spawn_remaining_tasks(&mut self, context: &Context, inline_run: &mut InlineRun) {
        if let Some(system_index) = inline_run.settle_expensive(self.num_running_systems == 1) {
            // SAFETY: Ensured by the caller.
            unsafe {
                self.spawn_system_task(context, system_index);
            }
        }

        // If the scope's thread takes no more systems, something else could be waiting for it. It
        // can continue after that, unless it has to run a system with non-`Send` access first,
        // which could take long.
        let mut continue_on_scope = inline_run.role() == ThreadRole::Scope
            && !inline_run.has_next_system()
            && !(self.local_thread_running
                && context.environment.other_local_executor.is_none());
        while let Some(batch) = inline_run.next_batch() {
            #[cfg(test)]
            context.environment.executor.count_spawned_task();
            let context = *context;
            // SAFETY: Ensured by the caller. `batch` was claimed in this tick and taken out of
            // `inline_run`, so only this task runs it, and conflicting systems wait until then.
            let task = async move { unsafe { context.run_inline(batch) } };
            if core::mem::take(&mut continue_on_scope) {
                context.scope.spawn_on_scope(task);
            } else {
                context.scope.spawn(task);
            }
        }
    }

    fn can_run(&mut self, system_index: usize, conditions: &mut Conditions) -> bool {
        let system_meta = &self.system_task_metadata[system_index];
        if system_meta.is_exclusive && self.num_running_systems > 0 {
            return false;
        }

        if !system_meta.is_send && self.local_thread_running {
            return false;
        }

        // TODO: an earlier out if world's archetypes did not change
        for set_idx in conditions.sets_with_conditions_of_systems[system_index]
            .difference(&self.evaluated_sets)
        {
            if !self.set_condition_conflicting_systems[set_idx].is_disjoint(&self.running_systems) {
                return false;
            }
        }

        if !system_meta
            .condition_conflicting_systems
            .is_disjoint(&self.running_systems)
        {
            return false;
        }

        if !self.skipped_systems.contains(system_index)
            && !system_meta
                .conflicting_systems
                .is_disjoint(&self.running_systems)
        {
            return false;
        }

        true
    }

    /// # Safety
    /// * `world` must have permission to read any world data required by
    ///   the system's conditions: this includes conditions for the system
    ///   itself, and conditions for any of the system's sets.
    unsafe fn should_run(
        &mut self,
        system_index: usize,
        system: &mut ScheduleSystem,
        conditions: &mut Conditions,
        world: UnsafeWorldCell,
        error_handler: ErrorHandler,
    ) -> bool {
        let mut should_run = !self.skipped_systems.contains(system_index);

        for set_idx in conditions.sets_with_conditions_of_systems[system_index].ones() {
            if self.evaluated_sets.contains(set_idx) {
                continue;
            }

            // Evaluate the system set's conditions.
            // SAFETY:
            // - The caller ensures that `world` has permission to read any data
            //   required by the conditions.
            let set_conditions_met = unsafe {
                evaluate_and_fold_conditions(
                    &mut conditions.set_conditions[set_idx],
                    world,
                    error_handler,
                    system,
                    true,
                )
            };

            if !set_conditions_met {
                self.skipped_systems
                    .union_with(&conditions.systems_in_sets_with_conditions[set_idx]);
            }

            should_run &= set_conditions_met;
            self.evaluated_sets.insert(set_idx);
        }

        // Evaluate the system's conditions.
        // SAFETY:
        // - The caller ensures that `world` has permission to read any data
        //   required by the conditions.
        let system_conditions_met = unsafe {
            evaluate_and_fold_conditions(
                &mut conditions.system_conditions[system_index],
                world,
                error_handler,
                system,
                false,
            )
        };

        if !system_conditions_met {
            self.skipped_systems.insert(system_index);
        }

        should_run &= system_conditions_met;

        should_run
    }

    /// # Safety
    /// - Caller must not alias systems that are running.
    /// - `is_exclusive` must have returned `false` for the specified system.
    /// - `world` must have permission to access the world data
    ///   used by the specified system.
    unsafe fn spawn_system_task(&mut self, context: &Context, system_index: usize) {
        #[cfg(test)]
        context.environment.executor.count_spawned_task();
        // Move the full context object into the new future.
        let context = *context;

        let system_meta = &self.system_task_metadata[system_index];

        if system_meta.is_send && context.environment.inline_settings.is_some() {
            let claimed = Vec::from([system_index]);
            // SAFETY: Ensured by the caller. The system stays claimed until this task has run it, so
            // no systems with conflicting access start before that.
            let task = async move { unsafe { context.run_inline(claimed) } };
            context.scope.spawn(task);
            return;
        }

        let task = async move {
            // SAFETY:
            // - The caller ensures that the system is not running, and that we have permission to
            //   access the world data used by the system.
            // - `is_exclusive` returned false
            let res = unsafe { context.run_system(system_index) };
            context.system_completed(system_index, res);
        };

        if system_meta.is_send {
            context.scope.spawn(task);
        } else {
            self.local_thread_running = true;
            context.scope.spawn_on_external(task);
        }
    }

    /// # Safety
    /// Caller must ensure no systems are currently borrowed.
    unsafe fn spawn_exclusive_system_task(&mut self, context: &Context, system_index: usize) {
        let system = &context.environment.systems[system_index];
        // Move the full context object into the new future.
        let context = *context;

        // SAFETY: this system is not running, no other reference exists
        if is_apply_deferred(unsafe { &*(*system.get()).system }) {
            // TODO: avoid allocation
            let unapplied_systems = self.unapplied_systems.clone();
            self.unapplied_systems.clear();
            let task = async move {
                // SAFETY: `can_run` returned true for this system, which means
                // that no other systems currently have access to the world.
                let world = unsafe { context.environment.world_cell.world_mut() };
                let in_system = InSystem::set(true);
                let res = apply_deferred(
                    &unapplied_systems,
                    context.environment.systems,
                    world,
                    context.error_handler,
                    context.environment.slow_system_log,
                );
                drop(in_system);
                context.system_completed(system_index, res);
            };

            context.scope.spawn_on_scope(task);
        } else {
            let task = async move {
                // SAFETY: `can_run` returned true for this system, which means
                // that no other systems currently have access to the world.
                let world = unsafe { context.environment.world_cell.world_mut() };
                let in_system = InSystem::set(true);
                let res = handle_errors(
                    |system| __rust_begin_short_backtrace::run(system, world),
                    // SAFETY: this system is not running, no other reference exists
                    unsafe { &mut (*system.get()).system },
                    context.error_handler,
                    "Exclusive system panicked",
                    context.environment.slow_system_log,
                    "system",
                );
                drop(in_system);
                context.system_completed(system_index, res);
            };

            context.scope.spawn_on_scope(task);
        }

        self.exclusive_running = true;
        self.local_thread_running = true;
    }

    fn finish_system_and_handle_dependents(&mut self, result: SystemResult) {
        let SystemResult { system_index, .. } = result;

        if self.system_task_metadata[system_index].is_exclusive {
            self.exclusive_running = false;
        }

        if self.system_task_metadata[system_index].is_exclusive
            || !self.system_task_metadata[system_index].is_send
        {
            self.local_thread_running = false;
        }

        debug_assert!(self.num_running_systems >= 1);
        self.num_running_systems -= 1;
        self.running_systems.remove(system_index);
        self.completed_systems.insert(system_index);
        self.unapplied_systems.insert(system_index);

        self.signal_dependents(system_index);
    }

    fn skip_system_and_signal_dependents(&mut self, system_index: usize) {
        self.completed_systems.insert(system_index);
        self.signal_dependents(system_index);
    }

    /// Called when `system_index` completes, satisfying one dependency for each of its
    /// dependents and marking any that become ready to run.
    fn signal_dependents(&mut self, system_index: usize) {
        for &dep_idx in &self.system_task_metadata[system_index].dependents {
            let remaining = &mut self.num_dependencies_remaining[dep_idx];
            debug_assert!(*remaining >= 1);
            *remaining -= 1;
            if *remaining == 0 && !self.completed_systems.contains(dep_idx) {
                self.ready_systems.insert(dep_idx);
            }
        }
    }
}

fn apply_deferred(
    unapplied_systems: &FixedBitSet,
    systems: &[SyncUnsafeCell<SystemWithAccess>],
    world: &mut World,
    error_handler: ErrorHandler,
    slow_system_log: Option<SlowSystemLog>,
) -> Result<(), Box<dyn Any + Send>> {
    #[cfg(feature = "trace")]
    let _span = info_span!("apply_deferred").entered();

    let apply = |world: &mut World| {
        for system_index in unapplied_systems.ones() {
            // SAFETY: none of these systems are running, no other references exist
            let system = &mut unsafe { &mut *systems[system_index].get() }.system;
            handle_errors(
                |system| {
                    system.apply_deferred(world);
                    Ok(())
                },
                system,
                error_handler,
                "Encountered a panic while applying system buffers",
                slow_system_log,
                "commands of a system",
            )?;
        }
        Ok(())
    };
    SlowSystemLog::time(
        slow_system_log,
        "sync point",
        world,
        |_| ApplyDeferred.name(),
        apply,
    )
}

/// # Safety
/// - `world` must have permission to read any world data
///   required by `conditions`.
unsafe fn evaluate_and_fold_conditions(
    conditions: &mut [ConditionWithAccess],
    world: UnsafeWorldCell,
    error_handler: ErrorHandler,
    for_system: &ScheduleSystem,
    on_set: bool,
) -> bool {
    #[expect(
        clippy::unnecessary_fold,
        reason = "Short-circuiting here would prevent conditions from mutating their own state as needed."
    )]
    conditions
        .iter_mut()
        .map(|ConditionWithAccess { condition, .. }| {
            let potential_unwind = std::panic::catch_unwind(AssertUnwindSafe(||
                // SAFETY:
                // - The caller ensures that `world` has permission to read any data
                //   required by the condition.
                unsafe {__rust_begin_short_backtrace::readonly_run_unsafe(&mut **condition, world)}
            ));
            match potential_unwind {
                // Let the error handler handle the panic
                Err(payload) => {
                    __rust_begin_short_backtrace::error_handler(
                        error_handler,
                        BevyError::panic(
                            "Encountered panic",
                            payload,
                        ),
                        ErrorContext::RunCondition {
                            name: condition.name(),
                            last_run: condition.get_last_run(),
                            system: for_system.name(),
                            on_set,
                        },
                    ); false},
                // Condition returned an error, let the error handler handle it
                Ok(Err(RunSystemError::Failed(err))) => {
                    __rust_begin_short_backtrace::error_handler(
                        error_handler,
                        err,
                        ErrorContext::RunCondition {
                            name: condition.name(),
                            last_run: condition.get_last_run(),
                            system: for_system.name(),
                            on_set,
                        },
                    ); false
                },
                Ok(Err(RunSystemError::Skipped(_))) => false,
                Ok(Ok(result)) => result,
            }
        })
        .fold(true, |acc, res| acc && res)
}

/// Handle a potential panic or failed system by invoking the error handler
/// and/or returning a panic payload with which to resume unwinding.
fn handle_errors(
    f: impl FnOnce(&mut BoxedSystem) -> Result<(), RunSystemError>,
    system: &mut BoxedSystem,
    error_handler: ErrorHandler,
    error_message: &str,
    slow_system_log: Option<SlowSystemLog>,
    what: &str,
) -> Result<(), Box<dyn Any + Send>> {
    let potential_unwind = std::panic::catch_unwind(AssertUnwindSafe(|| {
        SlowSystemLog::time(slow_system_log, what, system, |system| system.name(), f)
    }));
    match potential_unwind {
        // Let the error handler handle the panic, passing on any panic it throws
        Err(payload) => std::panic::catch_unwind(AssertUnwindSafe(|| {
            __rust_begin_short_backtrace::error_handler(
                error_handler,
                BevyError::panic(error_message, payload),
                ErrorContext::System {
                    name: system.name(),
                    last_run: system.get_last_run(),
                },
            );
        })),
        // System returned an error, let the error handler handle it, passing on any panic it throws
        Ok(Err(RunSystemError::Failed(err))) => std::panic::catch_unwind(AssertUnwindSafe(|| {
            __rust_begin_short_backtrace::error_handler(
                error_handler,
                err,
                ErrorContext::System {
                    name: system.name(),
                    last_run: system.get_last_run(),
                },
            );
        })),
        // Success (or skipped system)
        _ => Ok(()),
    }
}

/// New-typed [`ThreadExecutor`] [`Resource`] that is used to run systems on the main thread
#[derive(Resource, Clone)]
pub struct MainThreadExecutor(pub Arc<ThreadExecutor<'static>>);

impl Default for MainThreadExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl MainThreadExecutor {
    /// Creates a new executor that can be used to run systems on the main thread.
    pub fn new() -> Self {
        MainThreadExecutor(TaskPool::get_thread_executor())
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use core::{
        panic::AssertUnwindSafe,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    };
    use alloc::vec::Vec;
    use bevy_platform::{sync::Arc, time::Instant};
    use bevy_tasks::{ComputeTaskPool, TaskPool};
    use core::time::Duration;
    use std::{
        panic::catch_unwind,
        sync::Mutex,
        thread::{self, ThreadId},
    };

    use crate::{
        change_detection::Tick,
        error::{BevyError, ErrorContext, FallbackErrorHandler},
        prelude::{Component, Entity, Query, Res, ResMut, Resource, With},
        schedule::{
            executor::inline_systems::InlineSettings, IntoScheduleConfigs, MultiThreadedExecutor,
            Schedule,
        },
        system::{
            Commands, Local, NonSendMut, SystemAccess, SystemMeta, SystemParam, SystemParamAccessConflict,
            SystemParamValidationError,
        },
        world::{unsafe_world_cell::UnsafeWorldCell, World},
    };

    #[derive(Resource)]
    struct R;

    struct ExclusiveMarker;

    // SAFETY: No world data is accessed.
    unsafe impl SystemParam for ExclusiveMarker {
        type State = ();
        type Item<'world, 'state> = ExclusiveMarker;

        fn init_state(_world: &mut World) -> Self::State {}

        fn init_access(
            _state: &Self::State,
            _system_meta: &mut SystemMeta,
            system_access: &mut SystemAccess,
        ) -> Result<(), SystemParamAccessConflict> {
            system_access
                .try_extend_exclusive()
                .map_err(SystemParamAccessConflict::new::<Self>)
        }

        unsafe fn get_param<'world, 'state>(
            _state: &'state mut Self::State,
            _system_meta: &SystemMeta,
            _world: UnsafeWorldCell<'world>,
            _change_tick: Tick,
        ) -> Result<Self::Item<'world, 'state>, SystemParamValidationError> {
            Ok(ExclusiveMarker)
        }
    }

    #[test]
    fn skipped_systems_notify_dependents() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.set_executor(MultiThreadedExecutor::new());
        schedule.add_systems(
            (
                (|| {}).run_if(|| false),
                // This system depends on a system that is always skipped.
                |mut commands: Commands| {
                    commands.insert_resource(R);
                },
            )
                .chain(),
        );
        schedule.run(&mut world);
        assert!(world.get_resource::<R>().is_some());
    }

    /// Regression test for case where exclusive system left local thread state as not
    /// cleared and prevented subsequent non-send system runs
    #[test]
    fn exclusive_system_reporting_send_releases_the_local_thread() {
        #[derive(Default)]
        struct NonSendMarker(bool);

        let mut world = World::new();
        world.insert_non_send(NonSendMarker::default());

        let mut schedule = Schedule::default();
        schedule.set_executor(MultiThreadedExecutor::new());
        schedule.add_systems(
            (
                |_: ExclusiveMarker| {},
                |mut marker: NonSendMut<NonSendMarker>| {
                    marker.0 = true;
                },
            )
                .chain(),
        );

        schedule.run(&mut world);
        assert!(world.non_send::<NonSendMarker>().0);
    }

    /// Regression test for a weird bug flagged by MIRI in
    /// `spawn_exclusive_system_task`, related to a `&mut World` being captured
    /// inside an `async` block and somehow remaining alive even after its last use.
    #[test]
    fn check_spawn_exclusive_system_task_miri() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.set_executor(MultiThreadedExecutor::new());
        schedule.add_systems(((|_: Commands| {}), |_: Commands| {}).chain());
        schedule.run(&mut world);
    }

    #[test]
    fn dependents_run_again_after_a_panic() {
        let runs = Arc::new(AtomicUsize::new(0));
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.set_executor(MultiThreadedExecutor::new());
        let mut panics = true;
        let count = runs.clone();
        schedule.add_systems(
            (
                move || {
                    if core::mem::take(&mut panics) {
                        panic!("expected");
                    }
                },
                move || {
                    count.fetch_add(1, Relaxed);
                },
            )
                .chain(),
        );

        catch_unwind(AssertUnwindSafe(|| schedule.run(&mut world))).unwrap_err();
        assert_eq!(runs.load(Relaxed), 1);
        schedule.run(&mut world);
        assert_eq!(runs.load(Relaxed), 2);
    }

    /// The error handler panics while the state is locked if a run condition panics.
    // Without threads the run after the panic never ends: its scope keeps polling.
    #[cfg(feature = "multi_threaded")]
    #[test]
    fn schedule_runs_again_after_a_panic_in_a_run_condition() {
        for settings in [INLINE, None] {
            let (mut schedule, _) = inline_schedule(settings);
            let panics = Arc::new(AtomicBool::new(false));
            let runs = Arc::new(AtomicUsize::new(0));
            let count = || {
                let runs = runs.clone();
                move || {
                    runs.fetch_add(1, Relaxed);
                }
            };
            let panics_in_condition = panics.clone();
            schedule.add_systems((
                count(),
                (
                    count(),
                    count().run_if(move || {
                        assert!(!panics_in_condition.load(Relaxed), "expected");
                        true
                    }),
                    count(),
                    |_: &mut World| {},
                    count(),
                )
                    .chain(),
            ));

            let mut world = World::new();
            for run in 0..20 {
                panics.store(run % 2 == 0, Relaxed);
                runs.store(0, Relaxed);
                let result = catch_unwind(AssertUnwindSafe(|| schedule.run(&mut world)));
                if run % 2 == 0 {
                    result.unwrap_err();
                } else {
                    result.unwrap();
                    assert_eq!(runs.load(Relaxed), 5);
                }
            }

            // Another system makes the executor start over, also right after a panic.
            panics.store(true, Relaxed);
            catch_unwind(AssertUnwindSafe(|| schedule.run(&mut world))).unwrap_err();
            panics.store(false, Relaxed);
            schedule.add_systems(count());
            runs.store(0, Relaxed);
            schedule.run(&mut world);
            assert_eq!(runs.load(Relaxed), 6);
        }
    }

    /// Larger groups than by default, so that a few cheap systems don't need another thread.
    const INLINE: Option<InlineSettings> = Some(InlineSettings {
        limit_ns: 25_000,
        batch_ns: 25_000,
        budget_ns: 50_000,
    });

    /// A schedule with these settings, and the number of tasks it spawned.
    fn inline_schedule(settings: Option<InlineSettings>) -> (Schedule, Arc<AtomicUsize>) {
        let mut executor = MultiThreadedExecutor::new();
        executor.inline_settings = Some(settings);
        let spawned_tasks = executor.spawned_tasks.clone();
        let mut schedule = Schedule::default();
        schedule.set_executor(executor);
        (schedule, spawned_tasks)
    }

    /// Runs the schedule until a run spawns no tasks. A busy machine can make cheap systems look
    /// expensive, so this can take a while.
    fn run_until_inline(schedule: &mut Schedule, world: &mut World, spawned: &AtomicUsize) {
        for _ in 0..20_000 {
            spawned.store(0, Relaxed);
            schedule.run(world);
            if spawned.load(Relaxed) == 0 {
                return;
            }
        }
        panic!("the schedule still spawns tasks for cheap systems");
    }

    #[test]
    fn cheap_systems_stay_on_one_thread() {
        for chained in [true, false] {
            let (mut schedule, spawned) = inline_schedule(INLINE);
            let threads = Arc::new(Mutex::new(Vec::new()));
            let system = || {
                let threads = threads.clone();
                move || threads.lock().unwrap().push(thread::current().id())
            };
            let systems = (system(), system(), system(), system(), system());
            if chained {
                schedule.add_systems(systems.chain());
            } else {
                schedule.add_systems(systems);
            }

            let mut world = World::new();
            run_until_inline(&mut schedule, &mut world, &spawned);
            let threads = threads.lock().unwrap();
            assert_eq!(threads[threads.len() - 5..], [thread::current().id(); 5]);
        }
    }

    #[test]
    fn every_system_is_a_task_if_disabled() {
        let (mut schedule, spawned) = inline_schedule(None);
        schedule.add_systems((|| {}, || {}, || {}).chain());
        let mut world = World::new();
        for runs in 1..100 {
            schedule.run(&mut world);
            assert_eq!(spawned.load(Relaxed), runs * 3);
        }
    }

    // Needs a second thread.
    #[cfg(feature = "multi_threaded")]
    #[test]
    fn expensive_systems_do_not_wait() {
        /// Waits until `count` systems are here, or a second passed.
        fn meet(arrived: &AtomicUsize, count: usize) -> bool {
            arrived.fetch_add(1, Relaxed);
            let start = Instant::now();
            while arrived.load(Relaxed) < count {
                if start.elapsed() > Duration::from_secs(1) {
                    return false;
                }
                thread::yield_now();
            }
            true
        }

        let threads = ComputeTaskPool::get_or_init(TaskPool::default).thread_num();
        // Both expensive systems and the cheap one have to be here at the same time. With only one
        // worker, the expensive systems can't be.
        let expected = if threads >= 2 { 3 } else { 2 };
        let expensive_systems = expected - 1;

        let (mut schedule, spawned) = inline_schedule(INLINE);
        let measuring = Arc::new(AtomicBool::new(true));
        let arrived = Arc::new(AtomicUsize::new(0));
        let missed = Arc::new(AtomicUsize::new(0));
        for system_index in 0..expected {
            let is_expensive = system_index != 0;
            let (measuring, arrived, missed) = (measuring.clone(), arrived.clone(), missed.clone());
            schedule.add_systems(move || {
                if !measuring.load(Relaxed) {
                    if !meet(&arrived, expected) {
                        missed.fetch_add(1, Relaxed);
                    }
                } else if is_expensive {
                    thread::sleep(Duration::from_millis(1));
                }
            });
        }

        let mut world = World::new();
        for _ in 0..20_000 {
            spawned.store(0, Relaxed);
            schedule.run(&mut world);
            if spawned.load(Relaxed) == expensive_systems {
                break;
            }
        }
        assert_eq!(spawned.load(Relaxed), expensive_systems);

        measuring.store(false, Relaxed);
        schedule.run(&mut world);
        assert_eq!(missed.load(Relaxed), 0);
    }

    #[test]
    fn systems_that_turn_expensive_are_spawned_again() {
        let (mut schedule, spawned) = inline_schedule(INLINE);
        let slow = Arc::new(AtomicBool::new(false));
        for _ in 0..2 {
            let slow = slow.clone();
            schedule.add_systems(move || {
                if slow.load(Relaxed) {
                    thread::sleep(Duration::from_millis(1));
                }
            });
        }
        let mut world = World::new();
        run_until_inline(&mut schedule, &mut world, &spawned);

        slow.store(true, Relaxed);
        schedule.run(&mut world);
        for _ in 0..5 {
            spawned.store(0, Relaxed);
            schedule.run(&mut world);
            assert_eq!(spawned.load(Relaxed), 2);
        }
    }

    #[test]
    fn panics_of_inline_systems_are_propagated() {
        for settings in [INLINE, None] {
            let (mut schedule, spawned) = inline_schedule(settings);
            let panics = Arc::new(AtomicBool::new(false));
            let runs = Arc::new(AtomicUsize::new(0));
            let (panics_in_system, runs_in_system) = (panics.clone(), runs.clone());
            schedule.add_systems(
                (
                    move || {
                        if panics_in_system.load(Relaxed) {
                            panic!("expected");
                        }
                    },
                    move || {
                        runs_in_system.fetch_add(1, Relaxed);
                    },
                )
                    .chain(),
            );
            let mut world = World::new();
            if settings.is_some() {
                run_until_inline(&mut schedule, &mut world, &spawned);
            }

            runs.store(0, Relaxed);
            panics.store(true, Relaxed);
            for run in 1..3 {
                let result = catch_unwind(AssertUnwindSafe(|| schedule.run(&mut world)));
                assert_eq!(result.unwrap_err().downcast_ref(), Some(&"expected"));
                // The other system still runs.
                assert_eq!(runs.load(Relaxed), run);
            }
            panics.store(false, Relaxed);
            schedule.run(&mut world);
            assert_eq!(runs.load(Relaxed), 3);
        }
    }

    /// Runs schedules with all kinds of systems, whose costs change all the time, and checks that
    /// none runs too early or together with another one that it conflicts with.
    #[test]
    fn mixed_schedules_keep_order_and_access() {
        #[derive(Resource, Default)]
        struct Shared<const N: usize>(usize);
        #[derive(Component)]
        struct Spawned;

        fn spin(micros: usize) {
            let start = Instant::now();
            while start.elapsed() < Duration::from_micros(micros as u64) {
                core::hint::spin_loop();
            }
        }
        /// A new cost of up to 60 us for each run, which is mostly small.
        fn work(random: &mut usize) {
            *random = random.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let value = (*random >> 16) % 100;
            spin(if value < 90 { value / 15 } else { value - 40 });
        }
        fn write<const N: usize>(mut shared: ResMut<Shared<N>>, mut random: Local<usize>) {
            let before = shared.0;
            work(&mut random);
            // Nothing else has written this in the meantime.
            assert_eq!(shared.0, before);
            shared.0 += 1;
        }
        fn read<const N: usize>(shared: Res<Shared<N>>, mut random: Local<usize>) {
            let before = shared.0;
            work(&mut random);
            assert_eq!(shared.0, before);
        }
        fn spawn(mut commands: Commands, mut random: Local<usize>) {
            work(&mut random);
            commands.spawn(Spawned);
        }
        fn count_spawned(query: Query<(), With<Spawned>>) {
            assert_eq!(query.iter().count(), 1);
        }
        fn use_task_pool(mut random: Local<usize>) {
            let sum: usize = ComputeTaskPool::get()
                .scope(|scope| {
                    for i in 0..8 {
                        scope.spawn(async move { i });
                    }
                })
                .into_iter()
                .sum();
            assert_eq!(sum, 28);
            work(&mut random);
        }
        fn despawn(world: &mut World) {
            let entities: Vec<_> = world
                .query_filtered::<Entity, With<Spawned>>()
                .iter(world)
                .collect();
            for entity in entities {
                world.despawn(entity);
            }
        }
        fn add_systems(schedule: &mut Schedule, main_thread: ThreadId) {
            schedule.add_systems((
                (write::<0>, write::<1>, read::<0>, write::<2>).chain(),
                (read::<0>, read::<1>, read::<2>, write::<0>, write::<1>),
                (use_task_pool, read::<1>, use_task_pool).chain(),
                (spawn, count_spawned, despawn, read::<2>).chain(),
                (
                    read::<0>,
                    move |_: NonSendMut<usize>| assert_eq!(thread::current().id(), main_thread),
                    write::<2>.run_if(|shared: Res<Shared<0>>| shared.0.is_multiple_of(3)),
                    read::<1>.run_if(|| false),
                    write::<0>,
                )
                    .chain(),
            ));
        }

        for settings in [INLINE, Some(InlineSettings::load()), None] {
            let mut world = World::new();
            world.init_resource::<Shared<0>>();
            world.init_resource::<Shared<1>>();
            world.init_resource::<Shared<2>>();
            world.insert_non_send(0_usize);
            let main_thread = thread::current().id();

            let (mut nested, _) = inline_schedule(settings);
            add_systems(&mut nested, main_thread);
            let (mut schedule, _) = inline_schedule(settings);
            add_systems(&mut schedule, main_thread);
            schedule.add_systems(move |world: &mut World| {
                nested.run(world);
            });

            for _ in 0..500 {
                schedule.run(&mut world);
            }
            // Three systems without conditions write this in both schedules.
            assert_eq!(world.resource::<Shared<0>>().0, 3 * 2 * 500);
            assert_eq!(world.resource::<Shared<1>>().0, 2 * 2 * 500);
        }
    }

    #[test]
    fn panic_to_error() {
        let mut world = World::new();

        let mut schedule_error = Schedule::default();
        schedule_error.set_executor(MultiThreadedExecutor::new());
        schedule_error.add_systems(|| Err(BevyError::ignore("")));

        let mut schedule_panic = Schedule::default();
        schedule_panic.set_executor(MultiThreadedExecutor::new());
        schedule_panic.add_systems(|| {
            panic!("System's panic payload");
        });

        static HANDLER_CALLED: AtomicBool = AtomicBool::new(false);
        fn handle(_: BevyError, ctx: ErrorContext) {
            assert!(matches!(ctx, ErrorContext::System { .. }));
            HANDLER_CALLED.store(true, Relaxed);
        }
        world.insert_resource(FallbackErrorHandler(handle));

        // System error
        schedule_error.run(&mut world);
        assert!(HANDLER_CALLED.load(Relaxed));

        // System panic
        HANDLER_CALLED.store(false, Relaxed);
        schedule_panic.run(&mut world);
        assert!(HANDLER_CALLED.load(Relaxed));

        const PANIC_PAYLOAD: &str = "UwU";
        fn panic(_: BevyError, ctx: ErrorContext) {
            assert!(matches!(ctx, ErrorContext::System { .. }));
            panic!("{}", PANIC_PAYLOAD);
        }
        world.insert_resource(FallbackErrorHandler(panic));

        // System error, handler panic
        let result = catch_unwind(AssertUnwindSafe(|| schedule_error.run(&mut world)));
        let payload = result.unwrap_err();
        assert_eq!(
            payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .unwrap_or_else(|| payload.downcast_ref::<&str>().unwrap()),
            PANIC_PAYLOAD
        );

        // System panic, handler panic
        let result = catch_unwind(AssertUnwindSafe(|| schedule_panic.run(&mut world)));
        let payload = result.unwrap_err();
        assert_eq!(
            payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .unwrap_or_else(|| payload.downcast_ref::<&str>().unwrap()),
            PANIC_PAYLOAD
        );

        static SYSTEM_RAN: AtomicBool = AtomicBool::new(false);
        let system = || {
            SYSTEM_RAN.store(true, Relaxed);
        };
        let mut schedule_condition_error = Schedule::default();
        schedule_condition_error.set_executor(MultiThreadedExecutor::new());
        schedule_condition_error.add_systems(system.run_if(|| Err(BevyError::ignore(""))));

        let mut schedule_condition_panic = Schedule::default();
        schedule_condition_panic.set_executor(MultiThreadedExecutor::new());
        schedule_condition_panic.add_systems(system.run_if(|| {
            panic!("Condition's panic payload");
        }));

        world.insert_resource(FallbackErrorHandler(handle));

        // Condition error
        schedule_error.run(&mut world);
        assert!(HANDLER_CALLED.load(Relaxed));
        assert!(!SYSTEM_RAN.load(Relaxed));

        // Condition panic
        HANDLER_CALLED.store(false, Relaxed);
        schedule_panic.run(&mut world);
        assert!(HANDLER_CALLED.load(Relaxed));
        assert!(!SYSTEM_RAN.load(Relaxed));

        world.insert_resource(FallbackErrorHandler(panic));

        // Condition error, handler panic
        let result = catch_unwind(AssertUnwindSafe(|| schedule_error.run(&mut world)));
        let payload = result.unwrap_err();
        assert_eq!(
            payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .unwrap_or_else(|| payload.downcast_ref::<&str>().unwrap()),
            PANIC_PAYLOAD
        );
        assert!(!SYSTEM_RAN.load(Relaxed));

        // Condition panic, handler panic
        let result = catch_unwind(AssertUnwindSafe(|| schedule_panic.run(&mut world)));
        let payload = result.unwrap_err();
        assert_eq!(
            payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .unwrap_or_else(|| payload.downcast_ref::<&str>().unwrap()),
            PANIC_PAYLOAD
        );
        assert!(!SYSTEM_RAN.load(Relaxed));
    }
}
