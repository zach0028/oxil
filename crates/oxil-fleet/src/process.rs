//! `oxil-server` child process construction, logging, and shutdown.

use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::config::SeatConfig;
use crate::error::{FleetError, io_error};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
const STOP_GRACE: Duration = Duration::from_secs(10);

/// Options for running the fleet supervisor.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// Path to the `oxil-server` binary spawned for each seat.
    pub server_bin: PathBuf,
    /// Host interface for the supervisor's public seat listeners.
    pub bind_host: String,
    /// Extra environment variables injected into every seat child.
    pub child_env: Vec<(String, OsString)>,
}

/// Builds the `oxil-server` argument list for a seat on an internal port.
///
/// The declared `ctx` is scheduler metadata: `oxil-server` derives its context
/// window from the checkpoint and has no override flag, so it is validated
/// and reported but not passed on the command line. The seat's `mem_gb` is
/// passed as `--memory-ceiling-gib` so the child's memory guard enforces the
/// same budget the scheduler accounts for. When `draft_dir` is absent the
/// child gets `--no-dflash`, disabling DFlash2 auto-discovery so no
/// unbudgeted drafter is loaded.
#[must_use]
pub fn build_server_args(seat: &SeatConfig, port: u16) -> Vec<String> {
    let mut args = vec![
        "--model-dir".to_owned(),
        seat.model_dir.to_string_lossy().into_owned(),
        "--host".to_owned(),
        "127.0.0.1".to_owned(),
        "--port".to_owned(),
        port.to_string(),
        "--kv-quant".to_owned(),
        seat.kv_tier.as_arg().to_owned(),
        "--memory-ceiling-gib".to_owned(),
        seat.mem_gb.to_string(),
    ];
    if let Some(draft) = &seat.draft_dir {
        args.push("--dflash-dir".to_owned());
        args.push(draft.to_string_lossy().into_owned());
    } else {
        args.push("--no-dflash".to_owned());
    }
    if let Some(think) = seat.think {
        args.push("--default-reasoning".to_owned());
        args.push(if think { "high" } else { "off" }.to_owned());
    }
    args.extend(seat.flags.iter().cloned());
    args
}

/// Returns the directory that receives per-seat child logs.
pub(crate) fn log_dir() -> Result<PathBuf, FleetError> {
    if let Some(dir) = std::env::var_os("OXIL_FLEET_LOG_DIR")
        && !dir.is_empty()
    {
        let path = PathBuf::from(dir);
        fs::create_dir_all(&path)
            .map_err(|err| io_error(format!("cannot create {}", path.display()), err))?;
        return Ok(path);
    }
    let base = if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".cache")
            .join("oxil-hypic")
            .join("fleet")
    } else {
        PathBuf::from(".oxil-fleet")
    };
    fs::create_dir_all(&base)
        .map_err(|err| io_error(format!("cannot create {}", base.display()), err))?;
    Ok(base)
}

/// Spawns one `oxil-server` child for a seat, logging stdout and stderr.
pub(crate) fn spawn_child(
    seat_id: &str,
    seat: &SeatConfig,
    port: u16,
    options: &RunOptions,
    log_dir: &Path,
) -> Result<Child, FleetError> {
    let log_path = log_dir.join(format!("seat-{}.log", sanitize_id(seat_id)));
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|err| io_error(format!("cannot open {}", log_path.display()), err))?;
    let log_err = log
        .try_clone()
        .map_err(|err| io_error("cannot clone log handle", err))?;

    let mut command = Command::new(&options.server_bin);
    for (key, value) in &options.child_env {
        command.env(key, value);
    }
    command
        .args(build_server_args(seat, port))
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err));
    command.spawn().map_err(|err| {
        io_error(
            format!(
                "cannot spawn {} for seat {seat_id}",
                options.server_bin.display()
            ),
            err,
        )
    })
}

/// Reserves an internal port, spawns a child, and waits for `/health`.
pub(crate) fn spawn_seat(
    seat_id: &str,
    seat: &SeatConfig,
    options: &RunOptions,
    log_dir: &Path,
) -> Result<(Child, u16), FleetError> {
    let port = reserve_internal_port()?;
    let mut child = spawn_child(seat_id, seat, port, options, log_dir)?;
    if let Err(error) = wait_healthy(&mut child, seat_id, port, STARTUP_TIMEOUT) {
        stop_child(child);
        return Err(error);
    }
    if seat.warm_tokens > 0
        && let Err(error) = crate::http::warm_up(port, &seat.alias, seat.warm_tokens)
    {
        eprintln!("fleet: seat {seat_id} warmup failed: {error}");
    }
    Ok((child, port))
}

/// Picks a free loopback port for a child process by binding port zero.
pub(crate) fn reserve_internal_port() -> Result<u16, FleetError> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))
        .map_err(|err| io_error("cannot reserve an internal port", err))?;
    let address = listener
        .local_addr()
        .map_err(|err| io_error("cannot read the reserved port", err))?;
    drop(listener);
    Ok(address.port())
}

/// Waits until the child's `/health` responds 200, or the child exits.
pub(crate) fn wait_healthy(
    child: &mut Child,
    seat_id: &str,
    port: u16,
    timeout: Duration,
) -> Result<(), FleetError> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return Err(FleetError::Message(format!(
                    "seat {seat_id} exited during startup ({status})"
                )));
            }
            Ok(None) => {}
            Err(err) => {
                return Err(io_error(format!("cannot poll seat {seat_id}"), err));
            }
        }
        if crate::http::health_ok(port) {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(FleetError::Message(format!(
                "seat {seat_id} did not become healthy within {}s",
                timeout.as_secs()
            )));
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

fn send_sigint(child: &Child) {
    let Ok(pid) = i32::try_from(child.id()) else {
        return;
    };
    if pid <= 0 {
        return;
    }
    // SAFETY: the owned `Child` handle has not been reaped (`try_wait` saw
    // `Ok(None)`), so `pid` still names this child and cannot be reused yet.
    #[allow(unsafe_code)]
    let _ = unsafe { libc::kill(pid, libc::SIGINT) };
}

/// Sends `SIGINT` to every live child, waits up to 10s, then `SIGKILL`s survivors.
pub(crate) fn stop_children(mut children: Vec<Child>) {
    let mut live = Vec::new();
    for mut child in children.drain(..) {
        let alive = matches!(child.try_wait(), Ok(None));
        if alive {
            send_sigint(&child);
            live.push(child);
        }
    }
    let deadline = Instant::now() + STOP_GRACE;
    loop {
        let mut remaining = Vec::new();
        for mut child in live.drain(..) {
            if let Ok(None) = child.try_wait() {
                remaining.push(child);
            }
        }
        live = remaining;
        if live.is_empty() || Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    for mut child in live {
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Sends `SIGINT` for a graceful exit, escalates to `SIGKILL` after 10s.
pub(crate) fn stop_child(child: Child) {
    stop_children(vec![child]);
}

fn sanitize_id(id: &str) -> String {
    id.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}
