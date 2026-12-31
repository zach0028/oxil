//! Runtime integration tests: shutdown, keep-alive reaping, argv, port skip.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::time::Duration;

use common::{
    SupervisorProc, TempDir, free_port, process_alive, read_record, send_health_request,
    wait_for_pid, wait_until_gone, write_config, write_stub,
};
use oxil_fleet::{RunOptions, load_plan, run};

#[test]
fn supervisor_helper_process() {
    let Some(config) = std::env::var_os("OXIL_FLEET_HELPER_CONFIG") else {
        return;
    };
    let Some(server) = std::env::var_os("OXIL_FLEET_HELPER_SERVER") else {
        return;
    };
    let plan = match load_plan(Path::new(&config)) {
        Ok(plan) => plan,
        Err(error) => {
            eprintln!("helper load_plan failed: {error}");
            std::process::exit(2);
        }
    };
    let options = RunOptions {
        server_bin: PathBuf::from(server),
        bind_host: "127.0.0.1".to_owned(),
        child_env: Vec::new(),
    };
    if let Err(error) = run(&plan, options) {
        eprintln!("helper run failed: {error}");
        std::process::exit(3);
    }
}

fn wait_exit_required(
    supervisor: &mut SupervisorProc,
    timeout: Duration,
) -> Result<ExitStatus, Box<dyn std::error::Error>> {
    match supervisor.wait_exit(timeout)? {
        Some(status) => Ok(status),
        None => Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "supervisor did not exit after SIGTERM",
        )
        .into()),
    }
}

fn setup(
    name: &str,
    seats: &[(&str, u16, u64, u64)],
) -> Result<(TempDir, PathBuf, PathBuf, PathBuf), Box<dyn std::error::Error>> {
    let temp = TempDir::new(name)?;
    let log_dir = temp.path.join("logs");
    fs::create_dir_all(&log_dir)?;
    let stub = write_stub(&temp.path)?;
    let config = temp.path.join("seats.json");
    write_config(&config, seats)?;
    let record = temp.path.join("record.txt");
    Ok((temp, stub, config, record))
}

#[test]
fn supervisor_sigterm_stops_child() -> Result<(), Box<dyn std::error::Error>> {
    let port = free_port()?;
    let (temp, stub, config, record) = setup("shutdown", &[("alpha", port, 0, 2)])?;
    let log_dir = temp.path.join("logs");
    let mut supervisor = SupervisorProc::spawn(&config, &stub, &record, &log_dir)?;
    let _stream = send_health_request(port, false)?;
    let stub_pid = wait_for_pid(&record, Duration::from_secs(10))?;
    assert!(process_alive(stub_pid), "stub child should be running");
    supervisor.signal(libc::SIGTERM);
    let status = wait_exit_required(&mut supervisor, Duration::from_secs(15))?;
    assert!(status.success(), "supervisor exited with {status}");
    assert!(
        wait_until_gone(stub_pid, Duration::from_secs(2)),
        "child survived supervisor SIGTERM; record: {}",
        read_record(&record)
    );
    let recorded = read_record(&record);
    assert!(
        recorded.contains("SIGNAL=2"),
        "child did not receive SIGINT: {recorded}"
    );
    Ok(())
}

#[test]
fn idle_keep_alive_does_not_pin_seat() -> Result<(), Box<dyn std::error::Error>> {
    let port = free_port()?;
    let (temp, stub, config, record) = setup("keepalive", &[("alpha", port, 3, 2)])?;
    let log_dir = temp.path.join("logs");
    let mut supervisor = SupervisorProc::spawn(&config, &stub, &record, &log_dir)?;
    let idle_socket = send_health_request(port, true)?;
    let stub_pid = wait_for_pid(&record, Duration::from_secs(10))?;
    let recorded = read_record(&record);
    let argv_line = recorded.lines().next().unwrap_or("");
    assert!(
        argv_line.contains("--memory-ceiling-gib 2"),
        "argv missing memory ceiling: {argv_line}"
    );
    assert!(
        argv_line.contains("--no-dflash"),
        "argv missing --no-dflash: {argv_line}"
    );
    std::thread::sleep(Duration::from_millis(900));
    assert!(process_alive(stub_pid), "seat reaped before idle_timeout");
    let reaped = wait_until_gone(stub_pid, Duration::from_secs(7));
    assert!(
        reaped,
        "idle keep-alive socket pinned seat; record: {}",
        read_record(&record)
    );
    drop(idle_socket);
    supervisor.signal(libc::SIGTERM);
    let status = wait_exit_required(&mut supervisor, Duration::from_secs(15))?;
    assert!(status.success(), "supervisor exited with {status}");
    Ok(())
}

#[test]
fn pinned_crashed_child_is_reaped_without_traffic() -> Result<(), Box<dyn std::error::Error>> {
    let port = free_port()?;
    let (temp, stub, config, record) = setup("zombie", &[("alpha", port, 0, 2)])?;
    let log_dir = temp.path.join("logs");
    let mut supervisor = SupervisorProc::spawn(&config, &stub, &record, &log_dir)?;
    let _stream = send_health_request(port, false)?;
    let stub_pid = wait_for_pid(&record, Duration::from_secs(10))?;
    common::send_signal(stub_pid, libc::SIGKILL);
    assert!(
        wait_until_gone(stub_pid, Duration::from_secs(5)),
        "pinned crashed child stayed unreaped; record: {}",
        read_record(&record)
    );
    supervisor.signal(libc::SIGTERM);
    let status = wait_exit_required(&mut supervisor, Duration::from_secs(15))?;
    assert!(status.success(), "supervisor exited with {status}");
    Ok(())
}

#[test]
fn occupied_public_port_skips_only_that_seat() -> Result<(), Box<dyn std::error::Error>> {
    let taken = free_port()?;
    let alpha = free_port()?;
    let occupied = std::net::TcpListener::bind(("127.0.0.1", taken))?;
    let (temp, stub, config, record) = setup(
        "occupied",
        &[("taken", taken, 60, 2), ("alpha", alpha, 60, 2)],
    )?;
    let log_dir = temp.path.join("logs");
    let mut supervisor = SupervisorProc::spawn(&config, &stub, &record, &log_dir)?;
    let _stream = send_health_request(alpha, false)?;
    let stub_pid = wait_for_pid(&record, Duration::from_secs(10))?;
    assert!(process_alive(stub_pid), "remaining seat did not serve");
    drop(occupied);
    supervisor.signal(libc::SIGTERM);
    let status = wait_exit_required(&mut supervisor, Duration::from_secs(15))?;
    assert!(status.success(), "supervisor exited with {status}");
    assert!(wait_until_gone(stub_pid, Duration::from_secs(2)));
    Ok(())
}
