//! Shared helpers for the fleet runtime integration tests.

#![allow(dead_code)]

use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

const STUB: &str = include_str!("../support/stub_server.py");

pub struct TempDir {
    pub path: PathBuf,
}

impl TempDir {
    pub fn new(name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path =
            std::env::temp_dir().join(format!("oxil-fleet-{name}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub struct SupervisorProc {
    child: Option<Child>,
    pub pid: i32,
}

impl SupervisorProc {
    pub fn spawn(
        config: &Path,
        server_bin: &Path,
        record: &Path,
        log_dir: &Path,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let exe = std::env::current_exe()?;
        let child = Command::new(exe)
            .args(["supervisor_helper_process", "--exact", "--nocapture"])
            .env("OXIL_FLEET_HELPER_CONFIG", config)
            .env("OXIL_FLEET_HELPER_SERVER", server_bin)
            .env("OXIL_FLEET_TEST_RECORD", record)
            .env("OXIL_FLEET_LOG_DIR", log_dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let pid = i32::try_from(child.id())?;
        Ok(Self {
            child: Some(child),
            pid,
        })
    }

    pub fn signal(&self, signal: i32) {
        send_signal(self.pid, signal);
    }

    pub fn wait_exit(
        &mut self,
        timeout: Duration,
    ) -> Result<Option<ExitStatus>, Box<dyn std::error::Error>> {
        let deadline = Instant::now() + timeout;
        loop {
            let Some(child) = self.child.as_mut() else {
                return Ok(None);
            };
            if let Some(status) = child.try_wait()? {
                self.child = None;
                return Ok(Some(status));
            }
            if Instant::now() >= deadline {
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for SupervisorProc {
    fn drop(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        if matches!(child.try_wait(), Ok(None)) {
            send_signal(self.pid, libc::SIGTERM);
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    _ => break,
                }
            }
            let _ = child.kill();
        }
        let _ = child.wait();
    }
}

pub fn send_signal(pid: i32, signal: i32) {
    if pid > 0 {
        #[allow(unsafe_code)]
        let _ = unsafe { libc::kill(pid, signal) };
    }
}

pub fn process_alive(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    #[allow(unsafe_code)]
    let rc = unsafe { libc::kill(pid, 0) };
    rc == 0
}

pub fn write_stub(dir: &Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let path = dir.join("stub_server.py");
    fs::write(&path, STUB)?;
    let mut permissions = fs::metadata(&path)?.permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&path, permissions)?;
    Ok(path)
}

pub fn free_port() -> Result<u16, Box<dyn std::error::Error>> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

pub fn write_config(
    path: &Path,
    seats: &[(&str, u16, u64, u64)],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut entries = Vec::new();
    for (id, port, idle_timeout, mem_gb) in seats {
        entries.push(format!(
            r#"    "{id}": {{
      "model_dir": "/tmp/fake-{id}",
      "alias": "{id}",
      "port": {port},
      "ctx": 1024,
      "kv_tier": "tq4",
      "idle_timeout": {idle_timeout},
      "mem_gb": {mem_gb},
      "engine": "oxil"
    }}"#
        ));
    }
    let config = format!(
        "{{\n  \"ceiling_gb\": 8,\n  \"seats\": {{\n{}\n  }}\n}}\n",
        entries.join(",\n")
    );
    fs::write(path, config)?;
    Ok(())
}

pub fn send_health_request(
    port: u16,
    keep_alive: bool,
) -> Result<TcpStream, Box<dyn std::error::Error>> {
    // The cold-CI lesson (PR #113 check run 52818559474): on a cold runner
    // the first python spawn can hold the proxied connection past any single
    // read timeout, so a one-shot read surfaces as an empty response and the
    // test reports a false failure. Retry the whole request until the
    // deadline; only an empty-after-deadline is fatal.
    let overall_deadline = Instant::now() + Duration::from_secs(60);
    let mut last_error = String::new();
    while Instant::now() < overall_deadline {
        match send_health_request_once(port, keep_alive) {
            Ok(stream) => return Ok(stream),
            Err(error) => {
                last_error = error.to_string();
                std::thread::sleep(Duration::from_millis(250));
            }
        }
    }
    Err(std::io::Error::other(format!("health request never returned 200: {last_error}")).into())
}

fn send_health_request_once(
    port: u16,
    keep_alive: bool,
) -> Result<TcpStream, Box<dyn std::error::Error>> {
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let connect_deadline = Instant::now() + Duration::from_secs(10);
    let mut stream = loop {
        match TcpStream::connect_timeout(&address, Duration::from_millis(250)) {
            Ok(stream) => break stream,
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::ConnectionRefused | ErrorKind::TimedOut
                ) && Instant::now() < connect_deadline =>
            {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(error) => return Err(error.into()),
        }
    };
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let connection = if keep_alive { "keep-alive" } else { "close" };
    let request =
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: {connection}\r\n\r\n");
    stream.write_all(request.as_bytes())?;
    let mut response = Vec::new();
    let mut buffer = [0u8; 1024];
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => {
                if let Some(chunk) = buffer.get(..count) {
                    response.extend_from_slice(chunk);
                }
                if response_complete(&response) {
                    break;
                }
            }
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                break;
            }
            Err(error) => return Err(error.into()),
        }
    }
    let text = String::from_utf8_lossy(&response);
    if !text.starts_with("HTTP/1.1 200") {
        return Err(std::io::Error::other(format!("unexpected health response: {text}")).into());
    }
    Ok(stream)
}

fn response_complete(response: &[u8]) -> bool {
    let text = String::from_utf8_lossy(response);
    let Some((headers, body)) = text.split_once("\r\n\r\n") else {
        return false;
    };
    let length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            if name.eq_ignore_ascii_case("content-length") {
                value.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    body.len() >= length
}

pub fn read_record(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_default()
}

pub fn recorded_pid(record: &str) -> Option<i32> {
    record
        .lines()
        .find_map(|line| line.strip_prefix("PID="))
        .and_then(|value| value.trim().parse::<i32>().ok())
}

pub fn wait_for_pid(
    record_path: &Path,
    timeout: Duration,
) -> Result<i32, Box<dyn std::error::Error>> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(pid) = recorded_pid(&read_record(record_path)) {
            return Ok(pid);
        }
        if Instant::now() >= deadline {
            let record = read_record(record_path);
            return Err(std::io::Error::new(
                ErrorKind::TimedOut,
                format!("stub server did not start; record: {record}"),
            )
            .into());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

pub fn wait_until_gone(pid: i32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !process_alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    !process_alive(pid)
}
