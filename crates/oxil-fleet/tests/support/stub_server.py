#!/usr/bin/env python3
"""Fake oxil-server used by the fleet runtime tests."""
import http.server
import os
import signal
import sys

ARGS = sys.argv[1:]
RECORD = os.environ.get("OXIL_FLEET_TEST_RECORD", "")


def record(line):
    if not RECORD:
        return
    with open(RECORD, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def flag_value(name, default):
    if name in ARGS:
        index = ARGS.index(name)
        if index + 1 < len(ARGS):
            return ARGS[index + 1]
    return default


def on_signal(signum, _frame):
    record("SIGNAL=%d" % signum)
    os._exit(0)


signal.signal(signal.SIGINT, on_signal)
signal.signal(signal.SIGTERM, on_signal)
record("ARGV=" + " ".join(ARGS))
record("PID=%d" % os.getpid())

HOST = flag_value("--host", "127.0.0.1")
PORT = int(flag_value("--port", "8080"))


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def send_json(self, payload):
        body = payload.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/health":
            self.send_json('{"status":"ok"}')
            return
        self.send_json('{"error":"not found"}')

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length > 0:
            self.rfile.read(length)
        self.send_json('{"choices":[]}')


http.server.ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
