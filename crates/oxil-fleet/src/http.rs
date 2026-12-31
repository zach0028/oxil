//! Minimal HTTP helpers for health checks, warmup, and proxy errors.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use crate::error::{FleetError, io_error};

/// Returns true when `GET /health` on the internal port answers HTTP 200.
pub(crate) fn health_ok(port: u16) -> bool {
    let Ok(mut stream) = connect(port, Duration::from_secs(2)) else {
        return false;
    };
    let request = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    if stream.write_all(request).is_err() {
        return false;
    }
    let mut buffer = [0u8; 128];
    match stream.read(&mut buffer) {
        Ok(count) => {
            let head = buffer.get(..count).unwrap_or(&[]);
            let line = String::from_utf8_lossy(head);
            line.starts_with("HTTP/1.1 200") || line.starts_with("HTTP/1.0 200")
        }
        Err(_) => false,
    }
}

/// Sends one small non-streaming completion request to prime a woken seat.
pub(crate) fn warm_up(port: u16, alias: &str, max_tokens: u32) -> Result<(), FleetError> {
    let payload = serde_json::json!({
        "model": alias,
        "messages": [{"role": "user", "content": "warmup"}],
        "max_tokens": max_tokens,
        "stream": false
    });
    let body = serde_json::to_string(&payload)?;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let mut stream = connect(port, Duration::from_secs(120))?;
    stream
        .write_all(request.as_bytes())
        .map_err(|err| io_error("warmup request write failed", err))?;
    let mut buffer = [0u8; 4096];
    let mut status_seen = false;
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => {
                if !status_seen {
                    let head = buffer.get(..count).unwrap_or(&[]);
                    let line = String::from_utf8_lossy(head);
                    let status_ok =
                        line.starts_with("HTTP/1.1 200") || line.starts_with("HTTP/1.0 200");
                    if !status_ok {
                        let first = line.lines().next().unwrap_or("no status line");
                        return Err(FleetError::Message(format!("warmup returned {first}")));
                    }
                    status_seen = true;
                }
            }
            Err(err) => return Err(io_error("warmup response read failed", err)),
        }
    }
    if status_seen {
        Ok(())
    } else {
        Err(FleetError::Message(
            "warmup returned an empty response".to_owned(),
        ))
    }
}

/// Writes a small plain-text HTTP error and closes the connection.
pub(crate) fn write_error_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    message: &str,
) {
    let clean = message.replace(['\r', '\n'], " ");
    let body = format!("fleet: {clean}\n");
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn connect(port: u16, timeout: Duration) -> Result<TcpStream, FleetError> {
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let stream = TcpStream::connect_timeout(&address, timeout)
        .map_err(|err| io_error(format!("cannot connect to 127.0.0.1:{port}"), err))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    Ok(stream)
}
