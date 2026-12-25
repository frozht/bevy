//! Logs systems that take long, to find the cause of single slow frames without a profiler.

use bevy_platform::{sync::OnceLock, time::Instant};
use bevy_utils::prelude::DebugName;
use core::{fmt, time::Duration};
use std::thread;

use crate::schedule::{InternedScheduleLabel, SystemSchedule};

/// Logs what takes at least as long as the environment variable `BEVY_LOG_SLOW_SYSTEMS_MS` says,
/// in milliseconds. The names of systems need the `debug` feature.
#[derive(Clone, Copy)]
pub(super) struct SlowSystemLog {
    threshold: Duration,
    schedule: Option<InternedScheduleLabel>,
}

impl SlowSystemLog {
    /// Returns `None` if the environment variable isn't set.
    pub(super) fn new(schedule: &SystemSchedule) -> Option<Self> {
        static THRESHOLD: OnceLock<Option<Duration>> = OnceLock::new();
        let threshold = *THRESHOLD.get_or_init(|| {
            let value = std::env::var("BEVY_LOG_SLOW_SYSTEMS_MS").ok()?;
            let threshold = parse_ms(&value);
            if threshold.is_none() {
                log::warn!("BEVY_LOG_SLOW_SYSTEMS_MS is not a number of milliseconds: {value:?}");
            }
            threshold
        });
        Some(Self {
            threshold: threshold?,
            schedule: schedule.label,
        })
    }

    /// Runs `f`, and logs it as `what` if it was slow. `name` gets the name of the system.
    pub(super) fn time<S: ?Sized, R>(
        log: Option<Self>,
        what: &str,
        system: &mut S,
        name: impl FnOnce(&S) -> DebugName,
        f: impl FnOnce(&mut S) -> R,
    ) -> R {
        let Some(log) = log else {
            return f(system);
        };
        let start = Instant::now();
        let result = f(system);
        let time = start.elapsed();
        if time >= log.threshold {
            log.write(what, &name(system), time);
        }
        result
    }

    #[cold]
    fn write(&self, what: &str, name: &dyn fmt::Display, time: Duration) {
        let schedule = self
            .schedule
            .as_ref()
            .map_or(&"?" as &dyn fmt::Debug, |label| label);
        let thread = thread::current();
        log::info!(
            "Slow {what}: {:.2} ms, {name}, schedule {schedule:?}, thread {}",
            time.as_secs_f64() * 1000.0,
            thread.name().unwrap_or("?"),
        );
    }
}

fn parse_ms(value: &str) -> Option<Duration> {
    let ms: f64 = value.trim().parse().ok()?;
    Duration::try_from_secs_f64(ms / 1000.0).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_is_in_milliseconds() {
        assert_eq!(parse_ms("20"), Some(Duration::from_millis(20)));
        assert_eq!(parse_ms(" 0.5 "), Some(Duration::from_micros(500)));
        assert_eq!(parse_ms("-1"), None);
        assert_eq!(parse_ms("fast"), None);
    }
}
