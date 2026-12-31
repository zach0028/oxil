//! Fleet supervisor state, wake decisions, and seat spawning.

use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::config::{OverCapPolicy, SeatConfig};
use crate::error::FleetError;
use crate::process::{RunOptions, log_dir, spawn_seat, stop_child};
use crate::scheduler::{SeatUsage, WakeDecision, decide_wake};

const QUEUE_TIMEOUT: Duration = Duration::from_secs(120);
const WAIT_TICK: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    Sleeping,
    Starting,
    Running,
    Reaping,
}

/// A healthy child target plus the seat generation that owns it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SeatTarget {
    pub(crate) port: u16,
    pub(crate) generation: u64,
}

pub(crate) struct SeatRuntime {
    pub(crate) phase: Phase,
    pub(crate) child: Option<Child>,
    pub(crate) internal_port: Option<u16>,
    pub(crate) busy: u32,
    pub(crate) generation: u64,
    attempt: u64,
    last_error: Option<String>,
}

impl SeatRuntime {
    fn sleeping() -> Self {
        Self {
            phase: Phase::Sleeping,
            child: None,
            internal_port: None,
            busy: 0,
            generation: 0,
            attempt: 0,
            last_error: None,
        }
    }
}

pub(crate) struct FleetState {
    pub(crate) seats: Vec<SeatRuntime>,
}

/// Runtime supervisor shared by seat listeners and reapers.
pub(crate) struct Supervisor {
    pub(crate) seat_ids: Vec<String>,
    pub(crate) seat_cfgs: Vec<SeatConfig>,
    pub(crate) ceiling_gb: u64,
    pub(crate) over_cap: OverCapPolicy,
    pub(crate) options: RunOptions,
    pub(crate) log_dir: std::path::PathBuf,
    pub(crate) seat_cv: Vec<Condvar>,
    pub(crate) last_active: Vec<AtomicU64>,
    pub(crate) state: Mutex<FleetState>,
    pub(crate) capacity: Condvar,
    pub(crate) shutdown: AtomicBool,
}

impl Supervisor {
    pub(crate) fn new(
        plan: &crate::plan::FleetPlan,
        options: RunOptions,
    ) -> Result<Arc<Self>, FleetError> {
        let log_dir = log_dir()?;
        let mut seat_ids = Vec::new();
        let mut seat_cfgs = Vec::new();
        for (id, seat) in &plan.config.seats {
            seat_ids.push(id.clone());
            seat_cfgs.push(seat.clone());
        }
        let count = seat_ids.len();
        let supervisor = Arc::new(Self {
            seat_ids,
            seat_cfgs,
            ceiling_gb: plan.ceiling_gb,
            over_cap: plan.config.over_cap,
            options,
            log_dir,
            seat_cv: (0..count).map(|_| Condvar::new()).collect(),
            last_active: (0..count).map(|_| AtomicU64::new(now_secs())).collect(),
            state: Mutex::new(FleetState {
                seats: (0..count).map(|_| SeatRuntime::sleeping()).collect(),
            }),
            capacity: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });
        Ok(supervisor)
    }

    pub(crate) fn lock_state(&self) -> MutexGuard<'_, FleetState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn label(&self, index: usize) -> &str {
        self.seat_ids
            .get(index)
            .map_or("?", std::string::String::as_str)
    }

    pub(crate) fn last_active_secs(&self, index: usize) -> u64 {
        self.last_active
            .get(index)
            .map_or(0, |value| value.load(Ordering::Relaxed))
    }

    /// Records traffic on a seat connection.
    pub(crate) fn touch(&self, index: usize) {
        if let Some(value) = self.last_active.get(index) {
            value.store(now_secs(), Ordering::Relaxed);
        }
    }

    pub(crate) fn notify_seat(&self, index: usize) {
        if let Some(cv) = self.seat_cv.get(index) {
            cv.notify_all();
        }
        self.capacity.notify_all();
    }

    fn usages(&self, state: &FleetState) -> Vec<SeatUsage> {
        let mut usages = Vec::with_capacity(self.seat_ids.len());
        for (index, id) in self.seat_ids.iter().enumerate() {
            let Some(cfg) = self.seat_cfgs.get(index) else {
                continue;
            };
            let Some(seat) = state.seats.get(index) else {
                continue;
            };
            let transitional = matches!(seat.phase, Phase::Starting | Phase::Reaping);
            let busy = seat.busy.saturating_add(u32::from(transitional));
            usages.push(SeatUsage {
                id: id.clone(),
                mem_gb: cfg.mem_gb,
                resident: seat.phase != Phase::Sleeping,
                pinned: cfg.idle_timeout == 0,
                busy,
                last_active_secs: self.last_active_secs(index),
            });
        }
        usages
    }

    /// Ensures a seat is running; callers pair `begin_request`/`end_request`.
    pub(crate) fn ensure_running(&self, index: usize) -> Result<SeatTarget, FleetError> {
        let started = Instant::now();
        let mut waited_attempt: Option<u64> = None;
        let mut state = self.lock_state();
        let mut victims_to_stop: Vec<(usize, Option<Child>)> = Vec::new();
        loop {
            if self.is_shutting_down() {
                return Err(FleetError::Message("fleet is shutting down".to_owned()));
            }
            let Some(seat) = state.seats.get(index) else {
                return Err(FleetError::Message("seat index out of range".to_owned()));
            };
            match seat.phase {
                Phase::Running => {
                    let dead = match state.seats.get_mut(index) {
                        Some(runtime) => match runtime.child.as_mut() {
                            Some(child) => matches!(child.try_wait(), Ok(Some(_))),
                            None => true,
                        },
                        None => true,
                    };
                    if !dead
                        && let Some(runtime) = state.seats.get(index)
                        && let Some(port) = runtime.internal_port
                    {
                        return Ok(SeatTarget {
                            port,
                            generation: runtime.generation,
                        });
                    }
                    if let Some(runtime) = state.seats.get_mut(index) {
                        runtime.phase = Phase::Sleeping;
                        runtime.child = None;
                        runtime.internal_port = None;
                        runtime.generation = runtime.generation.wrapping_add(1);
                        runtime.busy = 0;
                    }
                    continue;
                }
                Phase::Starting | Phase::Reaping => {
                    let attempt = seat.attempt;
                    waited_attempt = Some(attempt);
                    let Some(cv) = self.seat_cv.get(index) else {
                        return Err(FleetError::Message("seat condvar missing".to_owned()));
                    };
                    let (guard, _) = cv
                        .wait_timeout(state, WAIT_TICK)
                        .unwrap_or_else(PoisonError::into_inner);
                    state = guard;
                    continue;
                }
                Phase::Sleeping => {}
            }

            if let Some(attempt) = waited_attempt
                && let Some(runtime) = state.seats.get(index)
                && runtime.attempt == attempt
                && let Some(error) = runtime.last_error.clone()
            {
                return Err(FleetError::Message(error));
            }

            let usages = self.usages(&state);
            match decide_wake(index, &usages, self.ceiling_gb, self.over_cap) {
                WakeDecision::AlreadyResident => {
                    return Err(FleetError::Message(
                        "seat reported resident while sleeping".to_owned(),
                    ));
                }
                WakeDecision::StartNow => {
                    if let Some(runtime) = state.seats.get_mut(index) {
                        runtime.attempt = runtime.attempt.wrapping_add(1);
                        runtime.last_error = None;
                        runtime.phase = Phase::Starting;
                    }
                    break;
                }
                WakeDecision::EvictThenStart { victims } => {
                    for (victim_index, id) in self.seat_ids.iter().enumerate() {
                        if !victims.contains(id) {
                            continue;
                        }
                        if let Some(runtime) = state.seats.get_mut(victim_index)
                            && runtime.phase == Phase::Running
                        {
                            runtime.phase = Phase::Reaping;
                            runtime.internal_port = None;
                            runtime.generation = runtime.generation.wrapping_add(1);
                            runtime.busy = 0;
                            let child = runtime.child.take();
                            victims_to_stop.push((victim_index, child));
                        }
                    }
                    if let Some(runtime) = state.seats.get_mut(index) {
                        runtime.attempt = runtime.attempt.wrapping_add(1);
                        runtime.last_error = None;
                        runtime.phase = Phase::Starting;
                    }
                    break;
                }
                WakeDecision::Queue => {
                    if started.elapsed() >= QUEUE_TIMEOUT {
                        return Err(FleetError::Message(format!(
                            "seat {} queued: RAM ceiling {} GiB stayed full for {}s",
                            self.label(index),
                            self.ceiling_gb,
                            QUEUE_TIMEOUT.as_secs()
                        )));
                    }
                    let (guard, _) = self
                        .capacity
                        .wait_timeout(state, WAIT_TICK)
                        .unwrap_or_else(PoisonError::into_inner);
                    state = guard;
                }
            }
        }
        drop(state);

        for (victim_index, child) in victims_to_stop {
            if let Some(child) = child {
                stop_child(child);
            }
            let mut state = self.lock_state();
            if let Some(runtime) = state.seats.get_mut(victim_index) {
                runtime.phase = Phase::Sleeping;
                runtime.internal_port = None;
            }
            drop(state);
            self.notify_seat(victim_index);
        }

        let seat_id = self.label(index).to_owned();
        let Some(seat_cfg) = self.seat_cfgs.get(index).cloned() else {
            return Err(FleetError::Message("seat config missing".to_owned()));
        };
        let result = spawn_seat(&seat_id, &seat_cfg, &self.options, &self.log_dir);
        let mut state = self.lock_state();
        match result {
            Ok((child, port)) => {
                if self.is_shutting_down() {
                    drop(state);
                    stop_child(child);
                    return Err(FleetError::Message("fleet is shutting down".to_owned()));
                }
                let Some(runtime) = state.seats.get_mut(index) else {
                    drop(state);
                    return Err(FleetError::Message("seat index out of range".to_owned()));
                };
                runtime.phase = Phase::Running;
                runtime.child = Some(child);
                runtime.internal_port = Some(port);
                runtime.generation = runtime.generation.wrapping_add(1);
                runtime.busy = 0;
                runtime.last_error = None;
                let generation = runtime.generation;
                self.touch(index);
                drop(state);
                self.notify_seat(index);
                Ok(SeatTarget { port, generation })
            }
            Err(error) => {
                if let Some(runtime) = state.seats.get_mut(index) {
                    runtime.phase = Phase::Sleeping;
                    runtime.internal_port = None;
                    runtime.last_error = Some(error.to_string());
                }
                drop(state);
                self.notify_seat(index);
                Err(error)
            }
        }
    }
}

pub(crate) fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

#[cfg(test)]
mod tests;
