//! Decides which systems the [`MultiThreadedExecutor`](super::MultiThreadedExecutor) runs on the
//! thread that found them ready, instead of handing them to a thread that has to be woken for them.

use alloc::{collections::VecDeque, vec::Vec};
use bevy_platform::time::Instant;
use core::{
    cell::Cell,
    sync::atomic::{AtomicU32, AtomicU8, Ordering},
    time::Duration,
};

const UNSET: u8 = 0;
const DISABLED: u8 = 1;
const ENABLED: u8 = 2;
static INLINE_SYSTEMS: AtomicU8 = AtomicU8::new(UNSET);

/// Systems that take up to this many nanoseconds are cheap: waking a thread takes about as long.
#[doc(hidden)]
pub static INLINE_SYSTEMS_LIMIT_NS: AtomicU32 = AtomicU32::new(25_000);

/// How many nanoseconds of cheap systems are grouped although they could run at the same time.
///
/// More of them mean fewer wake-ups, but the systems that wait for the last one start later. With
/// the default, this only happens to systems that do next to nothing. Larger groups made the slowest
/// frames slower on 4 cores in the `frame_schedule` example.
#[doc(hidden)]
pub static INLINE_SYSTEMS_BATCH_NS: AtomicU32 = AtomicU32::new(1_000);

/// For how many nanoseconds the thread of a schedule runs cheap systems before it looks for other
/// work that only it can do. Other threads do this four times as long, including expensive systems.
#[doc(hidden)]
pub static INLINE_SYSTEMS_BUDGET_NS: AtomicU32 = AtomicU32::new(50_000);

/// Whether the [`MultiThreadedExecutor`](super::MultiThreadedExecutor) runs cheap systems on the
/// thread that finds them ready, rather than spawning a task for every system.
///
/// This is `true` unless the environment variable `BEVY_INLINE_SYSTEMS` is `0`, or it was changed
/// by [`set_inline_systems_enabled`].
pub fn inline_systems_enabled() -> bool {
    let mut state = INLINE_SYSTEMS.load(Ordering::Relaxed);
    if state == UNSET {
        let disabled = std::env::var_os("BEVY_INLINE_SYSTEMS").is_some_and(|value| value == "0");
        state = if disabled { DISABLED } else { ENABLED };
        // Another thread could have set this in the meantime, which takes precedence.
        if let Err(current) =
            INLINE_SYSTEMS.compare_exchange(UNSET, state, Ordering::Relaxed, Ordering::Relaxed)
        {
            state = current;
        }
    }
    state == ENABLED
}

/// Changes [`inline_systems_enabled`]. Every schedule reads it once at the start of each run.
pub fn set_inline_systems_enabled(enabled: bool) {
    let state = if enabled { ENABLED } else { DISABLED };
    INLINE_SYSTEMS.store(state, Ordering::Relaxed);
}

/// The settings for one run of a schedule.
#[derive(Clone, Copy)]
pub(super) struct InlineSettings {
    pub(super) limit_ns: u32,
    pub(super) batch_ns: u32,
    pub(super) budget_ns: u32,
}

impl InlineSettings {
    pub(super) fn load() -> Self {
        Self {
            limit_ns: INLINE_SYSTEMS_LIMIT_NS.load(Ordering::Relaxed),
            batch_ns: INLINE_SYSTEMS_BATCH_NS.load(Ordering::Relaxed),
            budget_ns: INLINE_SYSTEMS_BUDGET_NS.load(Ordering::Relaxed),
        }
    }
}

/// An estimate of how long each system of a schedule takes.
///
/// It rises to the longest run at once and falls slowly. A system that is only sometimes expensive
/// should count as expensive, as it would hold up the others that wait for the same thread.
#[derive(Default)]
pub(super) struct RunTimes(Vec<AtomicU32>);

impl RunTimes {
    /// The estimate falls by one in this many parts of the difference after each shorter run.
    const FALL: u32 = 32;

    pub(super) fn new(systems: usize) -> Self {
        Self((0..systems).map(|_| AtomicU32::new(0)).collect())
    }

    /// Only the thread that ran the system may call this, before it reports it as completed.
    pub(super) fn record(&self, system_index: usize, time: Duration) {
        let time = u32::try_from(time.as_nanos()).unwrap_or(u32::MAX).max(1);
        let old = self.0[system_index].load(Ordering::Relaxed);
        let new = if time >= old {
            time
        } else {
            old - (old - time).div_ceil(Self::FALL)
        };
        self.0[system_index].store(new, Ordering::Relaxed);
    }

    /// The estimate in nanoseconds, if the system ran before and is cheap.
    fn cheap(&self, system_index: usize, settings: InlineSettings) -> Option<u32> {
        let time = self.0[system_index].load(Ordering::Relaxed);
        (time != 0 && time <= settings.limit_ns).then_some(time)
    }
}

std::thread_local! {
    /// Whether this thread is in the middle of a system of the innermost schedule it runs.
    static IN_SYSTEM: Cell<bool> = const { Cell::new(false) };
}

/// Sets [`IN_SYSTEM`] until it is dropped.
pub(super) struct InSystem {
    before: bool,
}

impl InSystem {
    pub(super) fn set(in_system: bool) -> Self {
        Self {
            before: IN_SYSTEM.replace(in_system),
        }
    }

    pub(super) fn get() -> bool {
        IN_SYSTEM.get()
    }
}

impl Drop for InSystem {
    fn drop(&mut self) {
        IN_SYSTEM.set(self.before);
    }
}

/// What a thread that ticks the executor may run by itself.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ThreadRole {
    /// The thread that runs the schedule. Exclusive systems can only run here, and usually the
    /// systems that need the main thread.
    Scope,
    /// A thread of the task pool, which would look for another task next.
    Worker,
    /// A thread that has something else to do, like the main thread when it ran a system for the
    /// schedule of another thread, or one that is waiting in the middle of a system.
    Busy,
}

/// Where a claimed system will run.
#[derive(PartialEq, Eq)]
pub(super) enum Placement {
    /// The [`InlineRun`] took the system.
    Taken,
    /// A task has to be spawned for the system.
    Spawn,
}

/// The systems that one thread runs by itself, one after the other.
///
/// All of them are claimed. For the executor they are running, as if they had been spawned.
pub(super) struct InlineRun {
    settings: InlineSettings,
    role: ThreadRole,
    /// The systems that this thread will run.
    queue: VecDeque<usize>,
    /// How many more nanoseconds of systems fit into `queue`.
    room_ns: u32,
    /// Whether this thread can take a system if it has none, even if that is above `room_ns`. This
    /// is the case until its budget is used up.
    can_take_first: bool,
    /// Cheap systems that didn't fit into `queue`, with their estimates.
    overflow: VecDeque<(usize, u32)>,
    /// An expensive system that this thread can run if it has nothing else to do.
    expensive: Option<usize>,
    /// The start of the first system after this thread last had the chance to do something else,
    /// and the end of the last one.
    since: Option<(Instant, Instant)>,
}

impl InlineRun {
    /// `queue` has to consist of claimed systems.
    pub(super) fn new(settings: InlineSettings, role: ThreadRole, queue: Vec<usize>) -> Self {
        Self {
            settings,
            role,
            queue: queue.into(),
            room_ns: 0,
            can_take_first: false,
            overflow: VecDeque::new(),
            expensive: None,
            since: None,
        }
    }

    pub(super) fn role(&self) -> ThreadRole {
        self.role
    }

    pub(super) fn next_system(&mut self) -> Option<usize> {
        self.queue.pop_front()
    }

    pub(super) fn has_next_system(&self) -> bool {
        !self.queue.is_empty()
    }

    /// Notes that this thread ran a system.
    pub(super) fn ran(&mut self, start: Instant, end: Instant) {
        let was_cheap = (end - start).as_nanos() <= u128::from(self.settings.limit_ns);
        // The budget is there to limit how long cheap systems hold up others. On the scope's
        // thread, an expensive system only runs if it holds up nothing, so what comes after it gets
        // the whole budget. But other tasks could be waiting for a worker all the time.
        let keeps_budget = was_cheap || self.role == ThreadRole::Worker;
        self.since = keeps_budget.then(|| (self.since.map_or(start, |(since, _)| since), end));
    }

    /// Has to be called before [`InlineRun::place`] in every tick.
    pub(super) fn update_room(&mut self, run_times: &RunTimes) {
        let budget = self.settings.budget_ns;
        let elapsed = self.since.map_or(0, |(start, end)| {
            u32::try_from((end - start).as_nanos()).unwrap_or(u32::MAX)
        });
        let left = match self.role {
            ThreadRole::Scope => budget.saturating_sub(elapsed),
            // Nothing has to run on this very thread, so avoid needless switches in long chains.
            ThreadRole::Worker => budget.saturating_mul(4).saturating_sub(elapsed),
            ThreadRole::Busy => 0,
        };
        let queued = self.queue.iter().fold(0_u32, |sum, &system_index| {
            sum.saturating_add(run_times.0[system_index].load(Ordering::Relaxed))
        });
        self.room_ns = left.min(self.settings.batch_ns).saturating_sub(queued);
        self.can_take_first = left > 0;
    }

    /// Decides where to run a claimed system that can run on any thread.
    pub(super) fn place(&mut self, system_index: usize, run_times: &RunTimes) -> Placement {
        if let Some(time) = run_times.cheap(system_index, self.settings) {
            if time <= self.room_ns || (self.can_take_first && self.queue.is_empty()) {
                self.room_ns = self.room_ns.saturating_sub(time);
                self.queue.push_back(system_index);
            } else {
                self.overflow.push_back((system_index, time));
            }
            Placement::Taken
        } else if self.role != ThreadRole::Busy
            && self.settings.limit_ns != 0
            && self.queue.is_empty()
            && self.expensive.is_none()
        {
            self.expensive = Some(system_index);
            Placement::Taken
        } else {
            Placement::Spawn
        }
    }

    /// Finishes placing the expensive system. Returns it if it has to be spawned after all.
    ///
    /// `is_alone` tells if only one system is claimed or running in the whole schedule.
    pub(super) fn settle_expensive(&mut self, is_alone: bool) -> Option<usize> {
        let system_index = self.expensive.take()?;
        let can_run_here = match self.role {
            // A worker would take a spawned task next anyway. Once its budget is used up, it lets
            // the tasks go first that already wait for it, which can be those of other schedules.
            ThreadRole::Worker => self.can_take_first,
            // This thread has to be there for exclusive systems and those that need the main
            // thread, but none can become ready as long as this is the only system that is running.
            ThreadRole::Scope => is_alone,
            ThreadRole::Busy => false,
        };
        if self.queue.is_empty() && can_run_here {
            self.queue.push_back(system_index);
            None
        } else {
            Some(system_index)
        }
    }

    /// Takes the next group of cheap systems that another task should run.
    pub(super) fn next_batch(&mut self) -> Option<Vec<usize>> {
        let (first, mut time) = self.overflow.pop_front()?;
        let mut batch = Vec::from([first]);
        while let Some(&(system_index, system_time)) = self.overflow.front() {
            time = time.saturating_add(system_time);
            if time > self.settings.batch_ns {
                break;
            }
            batch.push(system_index);
            self.overflow.pop_front();
        }
        Some(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETTINGS: InlineSettings = InlineSettings {
        limit_ns: 25_000,
        batch_ns: 30_000,
        budget_ns: 50_000,
    };

    #[test]
    fn estimates_rise_at_once_and_fall_slowly() {
        let run_times = RunTimes::new(1);
        assert!(run_times.cheap(0, SETTINGS).is_none());

        run_times.record(0, Duration::from_micros(5));
        assert_eq!(run_times.cheap(0, SETTINGS), Some(5_000));

        run_times.record(0, Duration::from_millis(3));
        assert!(run_times.cheap(0, SETTINGS).is_none());
        let mut runs = 0;
        while run_times.cheap(0, SETTINGS).is_none() {
            run_times.record(0, Duration::from_micros(5));
            runs += 1;
        }
        assert!((100..200).contains(&runs), "{runs}");
        for _ in 0..1000 {
            run_times.record(0, Duration::from_micros(5));
        }
        assert_eq!(run_times.cheap(0, SETTINGS), Some(5_000));
    }

    #[test]
    fn cheap_systems_above_the_room_are_grouped() {
        let run_times = RunTimes::new(12);
        for system_index in 0..12 {
            run_times.record(system_index, Duration::from_micros(10));
        }
        let mut run = InlineRun::new(SETTINGS, ThreadRole::Scope, Vec::new());
        run.update_room(&run_times);
        for system_index in 0..12 {
            assert!(run.place(system_index, &run_times) == Placement::Taken);
        }
        assert_eq!(run.queue, [0, 1, 2]);
        assert_eq!(run.next_batch(), Some(Vec::from([3, 4, 5])));
        assert_eq!(run.next_batch(), Some(Vec::from([6, 7, 8])));
        assert_eq!(run.next_batch(), Some(Vec::from([9, 10, 11])));
        assert_eq!(run.next_batch(), None);

        // A thread with nothing to do takes one system, even if it takes longer than a group.
        let settings = InlineSettings {
            batch_ns: 5_000,
            ..SETTINGS
        };
        let mut run = InlineRun::new(settings, ThreadRole::Scope, Vec::new());
        run.update_room(&run_times);
        for system_index in 0..3 {
            assert!(run.place(system_index, &run_times) == Placement::Taken);
        }
        assert_eq!(run.queue, [0]);
        assert_eq!(run.next_batch(), Some(Vec::from([1])));
        assert_eq!(run.next_batch(), Some(Vec::from([2])));

        // A thread that is needed elsewhere takes nothing.
        let mut run = InlineRun::new(SETTINGS, ThreadRole::Busy, Vec::new());
        run.update_room(&run_times);
        assert!(run.place(0, &run_times) == Placement::Taken);
        assert!(!run.has_next_system());
        assert_eq!(run.next_batch(), Some(Vec::from([0])));
    }

    #[test]
    fn the_budget_covers_a_whole_chain() {
        let run_times = RunTimes::new(1);
        run_times.record(0, Duration::from_micros(10));
        let start = Instant::now();
        let at = |micros| start + Duration::from_micros(micros);

        for (role, chain) in [(ThreadRole::Scope, 5), (ThreadRole::Worker, 20)] {
            let mut run = InlineRun::new(SETTINGS, role, Vec::new());
            let mut ran = 0;
            loop {
                run.update_room(&run_times);
                run.place(0, &run_times);
                if run.next_system().is_none() {
                    break;
                }
                run.ran(at(ran * 10), at((ran + 1) * 10));
                ran += 1;
            }
            assert_eq!(ran, chain);

            // An expensive system starts a new budget, except on a worker.
            run.next_batch();
            run.ran(at(1_000), at(2_000));
            run.update_room(&run_times);
            run.place(0, &run_times);
            assert_eq!(run.has_next_system(), role == ThreadRole::Scope);
        }
    }

    #[test]
    fn workers_run_expensive_systems_until_the_budget_is_used_up() {
        let run_times = RunTimes::new(1);
        run_times.record(0, Duration::from_micros(60));
        let start = Instant::now();
        let at = |micros| start + Duration::from_micros(micros);

        for is_alone in [true, false] {
            let mut run = InlineRun::new(SETTINGS, ThreadRole::Worker, Vec::new());
            let mut ran = 0;
            loop {
                run.update_room(&run_times);
                assert!(run.place(0, &run_times) == Placement::Taken);
                let spawn = run.settle_expensive(is_alone);
                if run.next_system().is_none() {
                    assert_eq!(spawn, Some(0));
                    break;
                }
                assert_eq!(spawn, None);
                run.ran(at(ran * 60), at((ran + 1) * 60));
                ran += 1;
                assert!(ran < 100);
            }
            // The budget of a worker is 200 us.
            assert_eq!(ran, 4);
        }
    }
}
