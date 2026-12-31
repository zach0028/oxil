//! Minimal HTTP/1.1 response framing to detect completed responses.

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_LINE_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Headers,
    Body(u64),
    ChunkSize,
    ChunkData(u64),
    ChunkDataEnd(u8),
    ChunkTrailers,
    UntilClose,
}

enum HeaderOutcome {
    Informational,
    Complete,
    Body(u64),
    Chunked,
    UntilClose,
}

/// Tracks response boundaries on a proxied byte stream.
pub(crate) struct ResponseFramer {
    state: State,
    headers: Vec<u8>,
    line: Vec<u8>,
}

impl ResponseFramer {
    pub(crate) fn new() -> Self {
        Self {
            state: State::Headers,
            headers: Vec::new(),
            line: Vec::new(),
        }
    }

    /// Feeds response bytes and returns how many responses completed.
    pub(crate) fn feed(&mut self, data: &[u8]) -> usize {
        let mut completed = 0usize;
        let mut index = 0usize;
        while index < data.len() {
            match self.state {
                State::Headers => {
                    let Some(&byte) = data.get(index) else {
                        break;
                    };
                    index += 1;
                    self.headers.push(byte);
                    if self.headers.ends_with(b"\r\n\r\n") {
                        let outcome = parse_headers(&self.headers);
                        self.headers.clear();
                        self.state = match outcome {
                            HeaderOutcome::Informational => State::Headers,
                            HeaderOutcome::Complete => {
                                completed += 1;
                                State::Headers
                            }
                            HeaderOutcome::Body(remaining) => State::Body(remaining),
                            HeaderOutcome::Chunked => {
                                self.line.clear();
                                State::ChunkSize
                            }
                            HeaderOutcome::UntilClose => State::UntilClose,
                        };
                    } else if self.headers.len() > MAX_HEADER_BYTES {
                        self.headers.clear();
                        self.state = State::UntilClose;
                    }
                }
                State::Body(remaining) => {
                    let available = data.len().saturating_sub(index);
                    let take = take_from(remaining, available);
                    index += take;
                    let left = remaining.saturating_sub(usize_to_u64(take));
                    if left == 0 {
                        completed += 1;
                        self.state = State::Headers;
                        self.headers.clear();
                    } else {
                        self.state = State::Body(left);
                    }
                }
                State::ChunkSize => {
                    let Some(&byte) = data.get(index) else {
                        break;
                    };
                    index += 1;
                    self.line.push(byte);
                    if byte == b'\n' {
                        let text = String::from_utf8_lossy(&self.line);
                        let size = text
                            .trim()
                            .split(';')
                            .next()
                            .and_then(|part| u64::from_str_radix(part.trim(), 16).ok());
                        self.line.clear();
                        self.state = match size {
                            Some(0) => State::ChunkTrailers,
                            Some(length) => State::ChunkData(length),
                            None => State::UntilClose,
                        };
                    } else if self.line.len() > MAX_LINE_BYTES {
                        self.line.clear();
                        self.state = State::UntilClose;
                    }
                }
                State::ChunkData(remaining) => {
                    let available = data.len().saturating_sub(index);
                    let take = take_from(remaining, available);
                    index += take;
                    let left = remaining.saturating_sub(usize_to_u64(take));
                    if left == 0 {
                        self.state = State::ChunkDataEnd(2);
                    } else {
                        self.state = State::ChunkData(left);
                    }
                }
                State::ChunkDataEnd(remaining) => {
                    let Some(&_byte) = data.get(index) else {
                        break;
                    };
                    index += 1;
                    if remaining <= 1 {
                        self.line.clear();
                        self.state = State::ChunkSize;
                    } else {
                        self.state = State::ChunkDataEnd(remaining - 1);
                    }
                }
                State::ChunkTrailers => {
                    let Some(&byte) = data.get(index) else {
                        break;
                    };
                    index += 1;
                    self.line.push(byte);
                    if byte == b'\n' {
                        let empty = self.line == b"\r\n" || self.line == b"\n";
                        self.line.clear();
                        if empty {
                            completed += 1;
                            self.state = State::Headers;
                            self.headers.clear();
                        }
                    } else if self.line.len() > MAX_LINE_BYTES {
                        self.line.clear();
                        self.state = State::UntilClose;
                    }
                }
                State::UntilClose => {
                    index = data.len();
                }
            }
        }
        completed
    }
}

fn take_from(remaining: u64, available: usize) -> usize {
    let available_u64 = u64::try_from(available).unwrap_or(u64::MAX);
    let take = remaining.min(available_u64);
    usize::try_from(take).unwrap_or(available)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn parse_headers(raw: &[u8]) -> HeaderOutcome {
    let text = String::from_utf8_lossy(raw);
    let mut lines = text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(0);
    if (100..200).contains(&status) && status != 101 {
        return HeaderOutcome::Informational;
    }
    if status == 204 || status == 304 {
        return HeaderOutcome::Complete;
    }
    let mut chunked = false;
    let mut content_length: Option<u64> = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.eq_ignore_ascii_case("transfer-encoding") {
            chunked = value.to_ascii_lowercase().contains("chunked");
        } else if name.eq_ignore_ascii_case("content-length") {
            content_length = value.trim().parse::<u64>().ok();
        }
    }
    if chunked {
        HeaderOutcome::Chunked
    } else if let Some(length) = content_length {
        if length == 0 {
            HeaderOutcome::Complete
        } else {
            HeaderOutcome::Body(length)
        }
    } else {
        HeaderOutcome::UntilClose
    }
}

#[cfg(test)]
mod tests {
    use super::ResponseFramer;

    #[test]
    fn content_length_response_completes_once() {
        let mut framer = ResponseFramer::new();
        assert_eq!(
            framer.feed(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhe"),
            0
        );
        assert_eq!(framer.feed(b"llo"), 1);
        assert_eq!(framer.feed(b"HTTP/1.1 204 No Content\r\n\r\n"), 1);
    }

    #[test]
    fn chunked_stream_completes_at_zero_chunk() {
        let mut framer = ResponseFramer::new();
        let head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
        assert_eq!(framer.feed(head), 0);
        assert_eq!(framer.feed(b"5\r\nhello\r\n0\r\n\r\n"), 1);
    }

    #[test]
    fn informational_response_is_skipped() {
        let mut framer = ResponseFramer::new();
        let bytes = b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
        assert_eq!(framer.feed(bytes), 1);
    }
}
