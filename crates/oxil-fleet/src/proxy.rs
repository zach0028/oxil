//! Per-seat public listeners and byte-stream proxying to woken children.

use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use crate::http::write_error_response;
use crate::http_frame::ResponseFramer;
use crate::supervisor::{SeatTarget, Supervisor};

/// Accepts public connections for one seat and forwards them to its child.
pub(crate) fn serve_seat(supervisor: &Arc<Supervisor>, index: usize, listener: &TcpListener) {
    loop {
        if supervisor.is_shutting_down() {
            return;
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let sup = Arc::clone(supervisor);
                let spawned = thread::Builder::new()
                    .name(format!("oxil-fleet-proxy-{index}"))
                    .spawn(move || handle_connection(&sup, index, stream));
                if let Err(error) = spawned {
                    eprintln!("fleet: cannot spawn proxy thread: {error}");
                }
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(50));
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => {
                eprintln!("fleet: accept error on seat {index}: {error}");
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

fn handle_connection(supervisor: &Arc<Supervisor>, index: usize, mut client: TcpStream) {
    let _ = client.set_nodelay(true);
    let target = match supervisor.ensure_running(index) {
        Ok(target) => target,
        Err(error) => {
            write_error_response(&mut client, 503, "Service Unavailable", &error.to_string());
            return;
        }
    };
    if let Err(error) = forward(supervisor, index, client, target) {
        eprintln!(
            "fleet: seat {} proxy error: {error}",
            supervisor.label(index)
        );
    }
}

/// Tracks whether an HTTP request is in flight for one proxied connection.
struct ConnTracker {
    supervisor: Arc<Supervisor>,
    index: usize,
    generation: u64,
    active: AtomicBool,
}

impl ConnTracker {
    fn new(supervisor: Arc<Supervisor>, index: usize, generation: u64) -> Self {
        Self {
            supervisor,
            index,
            generation,
            active: AtomicBool::new(false),
        }
    }

    fn request_started(&self) {
        if self.active.swap(true, Ordering::SeqCst) {
            return;
        }
        if !self.supervisor.begin_request(self.index, self.generation) {
            self.active.store(false, Ordering::SeqCst);
        }
    }

    fn response_finished(&self) {
        if self.active.swap(false, Ordering::SeqCst) {
            self.supervisor.end_request(self.index, self.generation);
        }
    }
}

impl Drop for ConnTracker {
    fn drop(&mut self) {
        self.response_finished();
    }
}

fn forward(
    supervisor: &Arc<Supervisor>,
    index: usize,
    mut client: TcpStream,
    target: SeatTarget,
) -> std::io::Result<()> {
    let upstream = match TcpStream::connect(("127.0.0.1", target.port)) {
        Ok(stream) => stream,
        Err(error) => {
            write_error_response(
                &mut client,
                502,
                "Bad Gateway",
                &format!("seat child refused the connection: {error}"),
            );
            return Ok(());
        }
    };
    let _ = upstream.set_nodelay(true);
    let client_reader = client.try_clone()?;
    let upstream_writer = upstream.try_clone()?;
    let tracker = Arc::new(ConnTracker::new(
        Arc::clone(supervisor),
        index,
        target.generation,
    ));
    let request_tracker = Arc::clone(&tracker);
    let outbound = thread::Builder::new()
        .name(format!("oxil-fleet-up-{index}"))
        .spawn(move || copy_request(&request_tracker, client_reader, upstream_writer))?;
    let mut framer = ResponseFramer::new();
    let result = copy_response(&tracker, &mut framer, upstream, client);
    if result.is_ok() {
        let _ = outbound.join();
    }
    result
}

fn copy_request(
    tracker: &ConnTracker,
    mut reader: TcpStream,
    mut writer: TcpStream,
) -> std::io::Result<()> {
    let mut buffer = [0u8; 16 * 1024];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => {
                let _ = writer.shutdown(Shutdown::Write);
                return Ok(());
            }
            Ok(count) => {
                tracker.request_started();
                tracker.supervisor.touch(tracker.index);
                let chunk = buffer.get(..count).unwrap_or(&[]);
                if writer.write_all(chunk).is_err() {
                    let _ = writer.shutdown(Shutdown::Write);
                    return Ok(());
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => {
                let _ = writer.shutdown(Shutdown::Write);
                return Err(error);
            }
        }
    }
}

fn copy_response(
    tracker: &ConnTracker,
    framer: &mut ResponseFramer,
    mut reader: TcpStream,
    mut writer: TcpStream,
) -> std::io::Result<()> {
    let mut buffer = [0u8; 16 * 1024];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => {
                tracker.response_finished();
                let _ = writer.shutdown(Shutdown::Write);
                return Ok(());
            }
            Ok(count) => {
                tracker.supervisor.touch(tracker.index);
                let chunk = buffer.get(..count).unwrap_or(&[]);
                if framer.feed(chunk) > 0 {
                    tracker.response_finished();
                }
                if writer.write_all(chunk).is_err() {
                    let _ = writer.shutdown(Shutdown::Write);
                    return Ok(());
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => {
                tracker.response_finished();
                let _ = writer.shutdown(Shutdown::Write);
                return Err(error);
            }
        }
    }
}
