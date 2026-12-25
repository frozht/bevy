//! Tests that a schedule doesn't keep the only worker of the task pool for itself. The pool is shared
//! by all tests of a process, so this needs its own.
#![cfg(feature = "multi_threaded")]

use bevy_ecs::{prelude::*, schedule::MultiThreadedExecutor};
use bevy_tasks::{ComputeTaskPool, TaskPoolBuilder};
use std::{
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    thread,
    time::Duration,
};

static TASK_RAN: AtomicBool = AtomicBool::new(false);
static SYSTEMS_BEFORE_TASK: AtomicUsize = AtomicUsize::new(0);

fn queue_task() {
    TASK_RAN.store(false, Relaxed);
    SYSTEMS_BEFORE_TASK.store(0, Relaxed);
    ComputeTaskPool::get()
        .spawn(async { TASK_RAN.store(true, Relaxed) })
        .detach();
}

fn expensive() {
    thread::sleep(Duration::from_millis(1));
    if !TASK_RAN.load(Relaxed) {
        SYSTEMS_BEFORE_TASK.fetch_add(1, Relaxed);
    }
}

#[test]
fn other_tasks_get_their_turn_during_a_chain_of_expensive_systems() {
    let pool = ComputeTaskPool::get_or_init(|| TaskPoolBuilder::new().num_threads(1).build());
    assert_eq!(pool.thread_num(), 1);

    let mut world = World::new();
    let mut schedule = Schedule::default();
    schedule.set_executor(MultiThreadedExecutor::new());
    // The thread of the schedule only runs an expensive system if there is no other. With two at the
    // start, the worker gets them and continues with the chain.
    schedule.add_systems((
        expensive,
        (
            (expensive, queue_task).chain(),
            (expensive, expensive, expensive, expensive, expensive).chain(),
            (expensive, expensive, expensive, expensive, expensive).chain(),
        )
            .chain(),
    ));
    for _ in 0..10 {
        schedule.run(&mut world);
        // The chain can continue with one system before the task that was queued, but not with all.
        let systems = SYSTEMS_BEFORE_TASK.load(Relaxed);
        assert!(systems <= 2, "{systems} systems ran before the task");
    }
}
