//! Tests `BEVY_LOG_SLOW_SYSTEMS_MS`. It is read only once and logs for all schedules, so this needs
//! its own process.

use bevy_ecs::{
    prelude::*,
    schedule::{
        set_inline_systems_enabled, MultiThreadedExecutor, ScheduleLabel, SingleThreadedExecutor,
        SystemExecutor,
    },
};
use std::{sync::Mutex, thread, time::Duration};

static MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Logger;

impl log::Log for Logger {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        assert_eq!(record.level(), log::Level::Info);
        MESSAGES.lock().unwrap().push(record.args().to_string());
    }
    fn flush(&self) {}
}

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
struct Test;

fn sleep() {
    thread::sleep(Duration::from_millis(60));
}

fn fast() {}

fn slow() {
    sleep();
}

fn slow_exclusive(_: &mut World) {
    sleep();
}

fn slow_commands(mut commands: Commands) {
    commands.queue(|_: &mut World| sleep());
}

fn check(executor: impl SystemExecutor + 'static) {
    let mut world = World::new();
    let mut schedule = Schedule::new(Test);
    schedule.set_executor(executor);
    // The commands are applied by a sync point before `fast`.
    schedule.add_systems((slow, slow_exclusive, slow_commands, fast).chain());
    schedule.run(&mut world);

    let messages = std::mem::take(&mut *MESSAGES.lock().unwrap());
    let expected = [
        ("Slow system: ", "slow_systems::slow,"),
        ("Slow system: ", "slow_systems::slow_exclusive,"),
        ("Slow commands of a system: ", "slow_systems::slow_commands,"),
        ("Slow sync point: ", "apply_deferred,"),
    ];
    assert_eq!(messages.len(), expected.len(), "{messages:#?}");
    for (message, (start, name)) in messages.iter().zip(expected) {
        assert!(message.starts_with(start), "{message}");
        assert!(message.contains("schedule Test, thread "), "{message}");
        if cfg!(feature = "debug") {
            assert!(message.contains(name), "{message}");
        }
        let ms: f64 = message[start.len()..].split(' ').next().unwrap().parse().unwrap();
        assert!((60.0..1000.0).contains(&ms), "{message}");
    }
}

#[test]
fn slow_systems_are_logged() {
    // SAFETY: This is the only test of this process, and it has no other threads that could access
    // the environment yet.
    #[expect(unsafe_code, reason = "The variable is only read from the environment.")]
    unsafe {
        std::env::set_var("BEVY_LOG_SLOW_SYSTEMS_MS", "50");
    }
    log::set_logger(&Logger).unwrap();
    log::set_max_level(log::LevelFilter::Info);

    check(SingleThreadedExecutor::new());
    set_inline_systems_enabled(false);
    check(MultiThreadedExecutor::new());
    set_inline_systems_enabled(true);
    check(MultiThreadedExecutor::new());
}
