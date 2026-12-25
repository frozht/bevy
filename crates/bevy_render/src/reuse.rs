//! Switches and counters for work that the renderer skips when nothing changed since an earlier
//! frame.
//!
//! Each switch can be turned off with an environment variable set to `0`, or at any time with
//! [`ReuseSwitch::set`], to compare the renderer with and without it. The image is the same either
//! way.
//!
//! Set the environment variable `BEVY_MEASURE_REUSE` to log what the counters counted, every
//! [`LOG_INTERVAL`] frames.

use bevy_ecs::system::Local;
use bevy_log::info;
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Upload the instances and bins of a batch set only if they changed since they were last uploaded.
///
/// Turned off with `BEVY_SKIP_UNCHANGED_UPLOADS=0`.
pub static SKIP_UNCHANGED_UPLOADS: ReuseSwitch = ReuseSwitch::new("BEVY_SKIP_UNCHANGED_UPLOADS");

/// Keep the bind groups of the mesh preprocessing shaders while they bind the same resources.
///
/// Turned off with `BEVY_REUSE_PREPROCESS_BIND_GROUPS=0`.
pub static REUSE_PREPROCESS_BIND_GROUPS: ReuseSwitch =
    ReuseSwitch::new("BEVY_REUSE_PREPROCESS_BIND_GROUPS");

/// Leave out the late shadow pass of shadow views without occlusion culling, which draws nothing.
///
/// Turned off with `BEVY_SKIP_EMPTY_LATE_SHADOWS=0`.
pub static SKIP_EMPTY_LATE_SHADOWS: ReuseSwitch = ReuseSwitch::new("BEVY_SKIP_EMPTY_LATE_SHADOWS");

/// Counts the batch set buffers that [`SKIP_UNCHANGED_UPLOADS`] is about.
pub static BATCH_SET_UPLOADS: ReuseCounter = ReuseCounter::new();

/// Counts the bind groups that [`REUSE_PREPROCESS_BIND_GROUPS`] is about.
pub static PREPROCESS_BIND_GROUPS: ReuseCounter = ReuseCounter::new();

/// The number of frames that are summarized in one log message.
pub const LOG_INTERVAL: usize = 1000;

/// Turns the reuse of one kind of work on or off. On by default.
pub struct ReuseSwitch {
    /// The environment variable that turns this off if it is `0`.
    variable: &'static str,
    state: AtomicU8,
}

impl ReuseSwitch {
    /// The environment variable was not read yet.
    const UNREAD: u8 = 0;
    const OFF: u8 = 1;
    const ON: u8 = 2;

    const fn new(variable: &'static str) -> Self {
        Self {
            variable,
            state: AtomicU8::new(Self::UNREAD),
        }
    }

    /// Whether unchanged work is skipped.
    pub fn is_on(&self) -> bool {
        match self.state.load(Ordering::Relaxed) {
            Self::UNREAD => {
                let on = std::env::var_os(self.variable).is_none_or(|value| value != "0");
                // Don't overwrite a concurrent `set`.
                let _ = self.state.compare_exchange(
                    Self::UNREAD,
                    if on { Self::ON } else { Self::OFF },
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                self.state.load(Ordering::Relaxed) == Self::ON
            }
            state => state == Self::ON,
        }
    }

    /// Turns this on or off, whatever the environment variable says.
    ///
    /// The render world picks this up in the frame that it is working on. That is safe at any time.
    pub fn set(&self, on: bool) {
        self.state
            .store(if on { Self::ON } else { Self::OFF }, Ordering::Relaxed);
    }
}

/// Counts how often work was done, and how often it was skipped because nothing changed.
pub struct ReuseCounter {
    done: AtomicUsize,
    skipped: AtomicUsize,
}

impl ReuseCounter {
    const fn new() -> Self {
        Self {
            done: AtomicUsize::new(0),
            skipped: AtomicUsize::new(0),
        }
    }

    /// Adds to the counts.
    pub fn add(&self, done: usize, skipped: usize) {
        self.done.fetch_add(done, Ordering::Relaxed);
        self.skipped.fetch_add(skipped, Ordering::Relaxed);
    }

    /// Returns the counts of done and of skipped work since the last call, and resets them.
    pub fn take(&self) -> (usize, usize) {
        (
            self.done.swap(0, Ordering::Relaxed),
            self.skipped.swap(0, Ordering::Relaxed),
        )
    }
}

/// Logs what the counters counted. Only added if `BEVY_MEASURE_REUSE` is set.
pub(crate) fn log_reuse(mut frames: Local<usize>) {
    *frames += 1;
    if *frames < LOG_INTERVAL {
        return;
    }
    *frames = 0;

    let per_frame = |count: usize| count as f64 / LOG_INTERVAL as f64;
    let (uploads, skipped_uploads) = BATCH_SET_UPLOADS.take();
    let (bind_groups, reused_bind_groups) = PREPROCESS_BIND_GROUPS.take();
    info!(
        "Per frame: {:.1} batch set buffers uploaded, {:.1} unchanged; \
        {:.1} preprocessing bind groups created, {:.1} reused",
        per_frame(uploads),
        per_frame(skipped_uploads),
        per_frame(bind_groups),
        per_frame(reused_bind_groups),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_are_on_until_turned_off() {
        let switch = ReuseSwitch::new("BEVY_TEST_REUSE_SWITCH_THAT_NOBODY_SETS");
        assert!(switch.is_on());
        switch.set(false);
        assert!(!switch.is_on());
        switch.set(true);
        assert!(switch.is_on());
    }

    #[test]
    fn taking_the_counts_resets_them() {
        let counter = ReuseCounter::new();
        counter.add(2, 1);
        counter.add(1, 0);
        assert_eq!(counter.take(), (3, 1));
        assert_eq!(counter.take(), (0, 0));
    }
}
