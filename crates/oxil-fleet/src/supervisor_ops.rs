//! Request accounting, child-exit detection, and shutdown for the supervisor.

use std::process::Child;
use std::sync::atomic::Ordering;

use crate::supervisor::{Phase, Supervisor};

impl Supervisor {
    /// True once SIGINT/SIGTERM shutdown has begun.
    pub(crate) fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    /// Flags shutdown and wakes every waiter so listener and reaper loops exit.
    pub(crate) fn begin_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        for cv in &self.seat_cv {
            cv.notify_all();
        }
        self.capacity.notify_all();
    }

    /// Removes every live child from the seat table so it can be stopped.
    pub(crate) fn take_children(&self) -> Vec<Child> {
        let mut state = self.lock_state();
        let mut children = Vec::new();
        for runtime in &mut state.seats {
            if let Some(child) = runtime.child.take() {
                runtime.phase = Phase::Reaping;
                runtime.internal_port = None;
                runtime.generation = runtime.generation.wrapping_add(1);
                runtime.busy = 0;
                children.push(child);
            } else if runtime.phase != Phase::Sleeping {
                runtime.phase = Phase::Sleeping;
                runtime.internal_port = None;
            }
        }
        children
    }

    /// Marks every seat sleeping after shutdown stops its child.
    pub(crate) fn finish_shutdown(&self) {
        {
            let mut state = self.lock_state();
            for runtime in &mut state.seats {
                runtime.phase = Phase::Sleeping;
                runtime.internal_port = None;
            }
        }
        for index in 0..self.seat_ids.len() {
            self.notify_seat(index);
        }
    }

    /// Counts one in-flight HTTP request for the current child generation.
    pub(crate) fn begin_request(&self, index: usize, generation: u64) -> bool {
        let mut state = self.lock_state();
        let Some(runtime) = state.seats.get_mut(index) else {
            return false;
        };
        if runtime.generation != generation || runtime.phase != Phase::Running {
            return false;
        }
        runtime.busy = runtime.busy.saturating_add(1);
        self.touch(index);
        true
    }

    /// Releases one in-flight request; stale generations are ignored.
    pub(crate) fn end_request(&self, index: usize, generation: u64) {
        self.touch(index);
        let mut state = self.lock_state();
        if let Some(runtime) = state.seats.get_mut(index)
            && runtime.generation == generation
        {
            runtime.busy = runtime.busy.saturating_sub(1);
        }
    }

    /// Reaps exited children even for pinned seats; returns their seat indices.
    pub(crate) fn reap_exited(&self) -> Vec<usize> {
        let mut exited = Vec::new();
        let mut state = self.lock_state();
        for (index, runtime) in state.seats.iter_mut().enumerate() {
            if runtime.phase != Phase::Running {
                continue;
            }
            let dead = match runtime.child.as_mut() {
                Some(child) => matches!(child.try_wait(), Ok(Some(_))),
                None => true,
            };
            if dead {
                runtime.phase = Phase::Sleeping;
                runtime.child = None;
                runtime.internal_port = None;
                runtime.generation = runtime.generation.wrapping_add(1);
                runtime.busy = 0;
                exited.push(index);
            }
        }
        drop(state);
        for index in &exited {
            self.notify_seat(*index);
        }
        exited
    }
}
