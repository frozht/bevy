//! Compares the ways in which the `MultiThreadedExecutor` can run small systems, on schedules that
//! are shaped like the frame of a game: about 300 systems that mostly take 2 to 20 us and some that
//! take 200 us, with several sync points. A second, smaller schedule runs at the same time, like
//! the one that renders the previous frame.
//!
//! Run it on a machine that does nothing else, with the number of threads for the task pool:
//! `cargo run --release -p bevy_ecs --features multi_threaded --example frame_schedule -- 8`
#![expect(clippy::print_stdout, reason = "Allowed in examples.")]

#[cfg(all(feature = "multi_threaded", target_os = "linux"))]
fn main() {
    linux::main();
}

#[cfg(not(all(feature = "multi_threaded", target_os = "linux")))]
fn main() {
    println!("This needs the `multi_threaded` feature, and Linux to count context switches.");
}

#[cfg(all(feature = "multi_threaded", target_os = "linux"))]
mod linux {
    use bevy_ecs::{
        prelude::*,
        schedule::{
            set_inline_systems_enabled, ScheduleConfigs, INLINE_SYSTEMS_BATCH_NS,
            INLINE_SYSTEMS_BUDGET_NS, INLINE_SYSTEMS_LIMIT_NS,
        },
        system::ScheduleSystem,
    };
    use bevy_tasks::{ComputeTaskPool, TaskPoolBuilder};
    use std::{
        fs,
        sync::{atomic::Ordering::Relaxed, mpsc},
        thread,
        time::{Duration, Instant},
    };

    const WARM_UP_FRAMES: usize = 300;
    const FRAMES: usize = 150;
    const ROUNDS: usize = 8;

    #[derive(Resource, Default)]
    struct Shared<const N: usize>(u64);

    fn spin(time: Duration) {
        let start = Instant::now();
        while start.elapsed() < time {
            core::hint::spin_loop();
        }
    }

    fn system<const N: usize>(time: Duration, writes: bool) -> ScheduleConfigs<ScheduleSystem> {
        if writes {
            (move |mut shared: ResMut<Shared<N>>| {
                spin(time);
                shared.0 += 1;
            })
            .into_configs()
        } else {
            (move |shared: Res<Shared<N>>| {
                spin(time);
                core::hint::black_box(shared.0);
            })
            .into_configs()
        }
    }

    fn random_system(random: &mut impl FnMut(u64) -> u64) -> ScheduleConfigs<ScheduleSystem> {
        let time = match random(100) {
            0..60 => 2 + random(5),
            60..95 => 7 + random(14),
            _ => 200,
        };
        let time = Duration::from_micros(time);
        let writes = random(3) == 0;
        match random(8) {
            0 => system::<0>(time, writes),
            1 => system::<1>(time, writes),
            2 => system::<2>(time, writes),
            3 => system::<3>(time, writes),
            4 => system::<4>(time, writes),
            5 => system::<5>(time, writes),
            6 => system::<6>(time, writes),
            _ => system::<7>(time, writes),
        }
    }

    #[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
    struct Stage(usize);

    /// A schedule with `stages` of 50 systems, which are in chains of 1 to 6 systems. There is a
    /// sync point between the stages.
    fn schedule(stages: usize, seed: u64) -> (World, Schedule) {
        let mut state = seed;
        let mut random = move |below: u64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695);
            (state >> 33) % below
        };
        let mut world = World::new();
        world.init_resource::<Shared<0>>();
        world.init_resource::<Shared<1>>();
        world.init_resource::<Shared<2>>();
        world.init_resource::<Shared<3>>();
        world.init_resource::<Shared<4>>();
        world.init_resource::<Shared<5>>();
        world.init_resource::<Shared<6>>();
        world.init_resource::<Shared<7>>();

        let mut schedule = Schedule::default();
        for stage in 0..stages {
            let mut systems = 0;
            while systems < 48 {
                let length = 1 + random(6) as usize;
                let chain: Vec<_> = (0..length).map(|_| random_system(&mut random)).collect();
                systems += length;
                let mut chain = chain.into_iter();
                let first = chain.next().unwrap();
                let configs = chain.fold(first, |before, system| (before, system).chain());
                schedule.add_systems(configs.in_set(Stage(stage)));
            }
            schedule.add_systems(
                (|mut commands: Commands| commands.queue(|_: &mut World| {})).in_set(Stage(stage)),
            );
            schedule.add_systems((|| {}).run_if(|| false).in_set(Stage(stage)));
            schedule.configure_sets(Stage(stage).before(Stage(stage + 1)));
        }
        schedule.run(&mut world);
        (world, schedule)
    }

    /// The CPU time of all threads, and the voluntary context switches of the main thread and all
    /// others.
    fn usage() -> (Duration, u64, u64) {
        let main = std::process::id().to_string();
        let (mut cpu, mut main_switches, mut other_switches) = (0, 0, 0);
        for task in fs::read_dir("/proc/self/task").unwrap() {
            let task = task.unwrap();
            let schedstat = fs::read_to_string(task.path().join("schedstat")).unwrap();
            cpu += schedstat.split(' ').next().unwrap().parse::<u64>().unwrap();
            let status = fs::read_to_string(task.path().join("status")).unwrap();
            let switches: u64 = status
                .lines()
                .find_map(|line| line.strip_prefix("voluntary_ctxt_switches:"))
                .and_then(|count| count.trim().parse().ok())
                .unwrap();
            if *task.file_name() == *main {
                main_switches += switches;
            } else {
                other_switches += switches;
            }
        }
        (Duration::from_nanos(cpu), main_switches, other_switches)
    }

    #[derive(Default)]
    struct Measured {
        frames: Vec<Duration>,
        cpu: Duration,
        main_switches: u64,
        other_switches: u64,
    }

    pub(crate) fn main() {
        let threads: usize = std::env::args()
            .nth(1)
            .and_then(|threads| threads.parse().ok())
            .expect("needs the number of threads");
        ComputeTaskPool::get_or_init(|| TaskPoolBuilder::new().num_threads(threads).build());

        let (mut world, mut main_schedule) = schedule(6, 1);
        let (start_other, starts) = mpsc::channel::<()>();
        let (finished, wait_for_other) = mpsc::channel::<()>();
        let other = thread::spawn(move || {
            let (mut world, mut schedule) = schedule(2, 2);
            while starts.recv().is_ok() {
                schedule.run(&mut world);
                finished.send(()).unwrap();
            }
        });

        // The settings are the limit, the size of a batch and the budget in ns.
        let default = [
            &INLINE_SYSTEMS_LIMIT_NS,
            &INLINE_SYSTEMS_BATCH_NS,
            &INLINE_SYSTEMS_BUDGET_NS,
        ]
        .map(|setting| setting.load(Relaxed));
        let mut variants = vec![
            ("inline".to_string(), true, default),
            ("a task for each".to_string(), false, default),
            ("single wake only".to_string(), true, [0, default[1], default[2]]),
        ];
        // More settings to compare, like `25,12,50` in us.
        for argument in std::env::args().skip(2) {
            let settings: Vec<u32> = argument
                .split(',')
                .map(|us| us.parse::<u32>().unwrap() * 1000)
                .collect();
            variants.push((argument, true, settings.try_into().unwrap()));
        }
        let mut measured: Vec<Measured> = variants.iter().map(|_| Measured::default()).collect();
        for round in 0..=ROUNDS {
            for ((_, inline, [limit, batch, budget]), measured) in variants.iter().zip(&mut measured) {
                set_inline_systems_enabled(*inline);
                INLINE_SYSTEMS_LIMIT_NS.store(*limit, Relaxed);
                INLINE_SYSTEMS_BATCH_NS.store(*batch, Relaxed);
                INLINE_SYSTEMS_BUDGET_NS.store(*budget, Relaxed);

                let is_warm_up = round == 0;
                let frames = if is_warm_up { WARM_UP_FRAMES } else { FRAMES };
                let before = usage();
                for _ in 0..frames {
                    start_other.send(()).unwrap();
                    let start = Instant::now();
                    main_schedule.run(&mut world);
                    let time = start.elapsed();
                    wait_for_other.recv().unwrap();
                    if !is_warm_up {
                        measured.frames.push(time);
                    }
                }
                let after = usage();
                if !is_warm_up {
                    measured.cpu += after.0 - before.0;
                    measured.main_switches += after.1 - before.1;
                    measured.other_switches += after.2 - before.2;
                }
            }
        }
        drop(start_other);
        other.join().unwrap();

        println!("{threads} threads: per frame, wall time of the main schedule in ms");
        println!("| variant | median | 99% | CPU ms | sleeps main | sleeps others |");
        println!("|---|---|---|---|---|---|");
        for ((name, ..), measured) in variants.iter().zip(&mut measured) {
            measured.frames.sort();
            let count = measured.frames.len();
            let ms = |time: Duration| time.as_secs_f64() * 1000.0;
            println!(
                "| {name} | {:.2} | {:.2} | {:.2} | {:.0} | {:.0} |",
                ms(measured.frames[count / 2]),
                ms(measured.frames[count * 99 / 100]),
                ms(measured.cpu) / count as f64,
                measured.main_switches as f64 / count as f64,
                measured.other_switches as f64 / count as f64,
            );
        }
    }
}
