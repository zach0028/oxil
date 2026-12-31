//! Fleet supervisor entry point, listeners, reapers, watcher, and shutdown.

use std::sync::Arc;
use std::time::Duration;

use crate::error::{FleetError, io_error};
use crate::plan::FleetPlan;
use crate::process::{RunOptions, stop_children};
use crate::scheduler::{poll_interval_secs, should_reap};
use crate::signals;
use crate::supervisor::{Phase, Supervisor, now_secs};

/// Runs the fleet supervisor in the foreground until SIGINT or SIGTERM.
///
/// Binds every seat's public port, starts the idle reapers and child watcher,
/// and serves wake-on-demand proxy listeners. On SIGINT/SIGTERM every resident
/// child is marked shutting down, sent `SIGINT`, given a bounded grace, and
/// escalated to `SIGKILL` if needed.
pub fn run(plan: &FleetPlan, options: RunOptions) -> Result<(), FleetError> {
    if !options.server_bin.is_file() {
        return Err(FleetError::Message(format!(
            "oxil-server binary not found at {}",
            options.server_bin.display()
        )));
    }
    signals::install()?;
    let supervisor = Supervisor::new(plan, options)?;
    let count = supervisor.seat_cfgs.len();
    let mut bound = vec![false; count];
    let mut listeners = Vec::new();
    for (index, seat) in supervisor.seat_cfgs.iter().enumerate() {
        let address = format!("{}:{}", supervisor.options.bind_host, seat.port);
        match std::net::TcpListener::bind(&address) {
            Ok(listener) => match listener.set_nonblocking(true) {
                Ok(()) => {
                    bound[index] = true;
                    listeners.push((index, listener));
                }
                Err(err) => eprintln!(
                    "fleet: seat {} skipped: cannot configure {address}: {err}",
                    supervisor.label(index)
                ),
            },
            Err(err) => eprintln!(
                "fleet: seat {} skipped: cannot bind {address}: {err}",
                supervisor.label(index)
            ),
        }
    }
    if listeners.is_empty() {
        return Err(FleetError::Message(
            "no seat listeners could be bound".to_owned(),
        ));
    }
    let mut reapers = Vec::new();
    for (index, seat) in supervisor.seat_cfgs.iter().enumerate() {
        if !bound[index] || seat.idle_timeout == 0 {
            continue;
        }
        let sup = Arc::clone(&supervisor);
        match std::thread::Builder::new()
            .name(format!("oxil-fleet-reaper-{index}"))
            .spawn(move || reap_loop(&sup, index))
        {
            Ok(handle) => reapers.push(handle),
            Err(err) => eprintln!(
                "fleet: cannot start reaper for seat {}: {err}",
                supervisor.label(index)
            ),
        }
    }
    let watch_sup = Arc::clone(&supervisor);
    let watcher = match std::thread::Builder::new()
        .name("oxil-fleet-watch".to_owned())
        .spawn(move || watch_loop(&watch_sup))
    {
        Ok(handle) => Some(handle),
        Err(err) => {
            eprintln!("fleet: cannot start child watcher: {err}");
            None
        }
    };
    let mut handles = Vec::new();
    for (index, listener) in listeners {
        println!(
            "fleet: seat {} listening on {}:{}",
            supervisor.label(index),
            supervisor.options.bind_host,
            supervisor.seat_cfgs.get(index).map_or(0, |seat| seat.port)
        );
        let sup = Arc::clone(&supervisor);
        let handle = std::thread::Builder::new()
            .name(format!("oxil-fleet-listen-{index}"))
            .spawn(move || crate::proxy::serve_seat(&sup, index, &listener))
            .map_err(|err| io_error("cannot start listener thread", err))?;
        handles.push(handle);
    }
    println!(
        "fleet: supervising {} seat(s); press Ctrl+C to stop",
        handles.len()
    );
    while !signals::shutdown_requested() {
        std::thread::sleep(Duration::from_millis(50));
    }
    println!("fleet: shutdown requested; stopping seats");
    supervisor.begin_shutdown();
    let children = supervisor.take_children();
    stop_children(children);
    for handle in handles {
        let _ = handle.join();
    }
    for handle in reapers {
        let _ = handle.join();
    }
    if let Some(handle) = watcher {
        let _ = handle.join();
    }
    supervisor.finish_shutdown();
    println!("fleet: stopped");
    Ok(())
}

fn reap_loop(supervisor: &Arc<Supervisor>, index: usize) {
    let Some(cfg) = supervisor.seat_cfgs.get(index) else {
        return;
    };
    let timeout = cfg.idle_timeout;
    let step = poll_interval_secs(timeout);
    if step == 0 {
        return;
    }
    while sleep_unless_shutdown(supervisor, Duration::from_secs(step)) {
        let now = now_secs();
        let child = {
            let mut state = supervisor.lock_state();
            let Some(runtime) = state.seats.get_mut(index) else {
                return;
            };
            if runtime.phase != Phase::Running {
                continue;
            }
            let last_active = supervisor.last_active_secs(index);
            if !should_reap(now, last_active, timeout, runtime.busy) {
                continue;
            }
            runtime.phase = Phase::Reaping;
            runtime.internal_port = None;
            runtime.generation = runtime.generation.wrapping_add(1);
            runtime.busy = 0;
            runtime.child.take()
        };
        if let Some(child) = child {
            crate::process::stop_child(child);
        }
        {
            let mut state = supervisor.lock_state();
            if let Some(runtime) = state.seats.get_mut(index)
                && runtime.phase == Phase::Reaping
            {
                runtime.phase = Phase::Sleeping;
            }
        }
        supervisor.notify_seat(index);
    }
}

fn watch_loop(supervisor: &Arc<Supervisor>) {
    while sleep_unless_shutdown(supervisor, Duration::from_millis(500)) {
        let exited = supervisor.reap_exited();
        for index in exited {
            eprintln!(
                "fleet: seat {} child exited; marking sleeping",
                supervisor.label(index)
            );
        }
    }
}

fn sleep_unless_shutdown(supervisor: &Supervisor, duration: Duration) -> bool {
    let mut remaining = duration;
    let slice = Duration::from_millis(100);
    while !remaining.is_zero() {
        if supervisor.is_shutting_down() {
            return false;
        }
        let chunk = remaining.min(slice);
        std::thread::sleep(chunk);
        remaining = remaining.saturating_sub(chunk);
    }
    !supervisor.is_shutting_down()
}
