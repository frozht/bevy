use alloc::{boxed::Box, vec::Vec};
use bevy_platform::sync::{
    atomic::{AtomicUsize, Ordering},
    Mutex,
};
use core::{cell::RefCell, mem};

use crate::TaskPool;

/// Collects the batches of a [`TaskPool::batch_scope`].
pub struct BatchScope<'env, T> {
    batches: RefCell<Vec<Mutex<Batch<'env, T>>>>,
}

enum Batch<'env, T> {
    Queued(Box<dyn FnOnce() -> T + Send + 'env>),
    Running,
    Done(T),
}

impl<'env, T> BatchScope<'env, T> {
    /// Adds a batch. Batches start once the closure passed to [`TaskPool::batch_scope`] returns.
    pub fn spawn(&self, batch: impl FnOnce() -> T + Send + 'env) {
        self.batches
            .borrow_mut()
            .push(Mutex::new(Batch::Queued(Box::new(batch))));
    }
}

impl TaskPool {
    /// Runs synchronous batches of work on the calling thread and on every worker of the pool that
    /// is free to help, and returns their results in the order in which they were added.
    ///
    /// Unlike [`TaskPool::scope`], the calling thread never runs unrelated tasks of the pool while
    /// it waits. It runs all batches no worker has started, and then waits only for those that a
    /// worker has. Work that is queued on, or already occupies, the pool thus doesn't delay it.
    ///
    /// Tasks that must run on the calling thread (see [`Scope::spawn_on_scope`] and
    /// [`Scope::spawn_on_external`]) are still run while waiting for a worker to finish a batch, as
    /// the batch could depend on them.
    ///
    /// A batch must not block on another task that was spawned on the pool, as there may be no
    /// thread left to run it. Nested scopes are fine.
    ///
    /// # Panics
    ///
    /// Panics if a batch panics, after the batches that workers have started are finished.
    ///
    /// # Example
    ///
    /// ```
    /// use bevy_tasks::TaskPool;
    ///
    /// let numbers = [1, 2, 3, 4, 5];
    /// let sums = TaskPool::new().batch_scope(|scope| {
    ///     for batch in numbers.chunks(2) {
    ///         scope.spawn(move || batch.iter().sum::<i32>());
    ///     }
    /// });
    /// assert_eq!(sums, [3, 7, 5]);
    /// ```
    ///
    /// [`Scope::spawn_on_scope`]: crate::Scope::spawn_on_scope
    /// [`Scope::spawn_on_external`]: crate::Scope::spawn_on_external
    pub fn batch_scope<'env, T: Send>(&self, f: impl FnOnce(&BatchScope<'env, T>)) -> Vec<T> {
        let scope = BatchScope {
            batches: RefCell::new(Vec::new()),
        };
        f(&scope);
        let batches = scope.batches.into_inner();

        let next_batch = AtomicUsize::new(0);
        let run_batches = || {
            while let Some(batch) = batches.get(next_batch.fetch_add(1, Ordering::Relaxed)) {
                let claimed = mem::replace(&mut *batch.lock().unwrap(), Batch::Running);
                let Batch::Queued(work) = claimed else {
                    unreachable!("each batch is claimed only once");
                };
                let result = work();
                *batch.lock().unwrap() = Batch::Done(result);
            }
        };
        self.run_with_helpers(batches.len().saturating_sub(1), &run_batches, &run_batches);

        batches
            .into_iter()
            .map(|batch| match batch.into_inner().unwrap() {
                Batch::Done(result) => result,
                _ => unreachable!("all batches have run"),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn runs_every_batch_once_in_order() {
        let pool = TaskPool::new();
        // Several threads share the pool, so that callers and workers contend for the batches.
        std::thread::scope(|threads| {
            for _ in 0..4 {
                threads.spawn(|| {
                    for _ in 0..200 {
                        let mut visits = vec![0; 64];
                        let results = pool.batch_scope(|scope| {
                            for (index, visits) in visits.iter_mut().enumerate() {
                                scope.spawn(move || {
                                    *visits += 1;
                                    index
                                });
                            }
                        });
                        assert_eq!(visits, [1; 64]);
                        assert!(results.into_iter().eq(0..64));
                    }
                });
            }
        });
    }

    #[test]
    fn no_batches() {
        assert!(TaskPool::new().batch_scope::<()>(|_| {}).is_empty());
    }

    #[test]
    fn nested() {
        let pool = &TaskPool::new();
        let sum = || {
            let sums = pool.batch_scope(|scope| {
                for i in 0..8 {
                    scope.spawn(move || {
                        pool.batch_scope(|scope| (0..8).for_each(|j| scope.spawn(move || i * j)))
                            .into_iter()
                            .sum::<i32>()
                    });
                }
            });
            sums.into_iter().sum::<i32>()
        };
        assert_eq!(sum(), 28 * 28);

        // Start from inside of pool workers, with more tasks than there are workers.
        let tasks = 4 * pool.thread_num();
        let sums = pool.scope(|scope| {
            for _ in 0..tasks {
                scope.spawn(async { sum() });
            }
        });
        assert_eq!(sums, vec![28 * 28; tasks]);
    }

    #[test]
    fn propagates_panics() {
        let pool = TaskPool::new();
        for panicking in 0..16 {
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.batch_scope(|scope| {
                    for i in 0..16 {
                        scope.spawn(move || assert_ne!(i, panicking));
                    }
                })
            }));
            assert!(result.is_err());
        }
        assert_eq!(pool.batch_scope(|scope| scope.spawn(|| 1)), [1]);
    }
}
