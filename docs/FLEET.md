# Fleet Supervisor (`oxil fleet`)

`oxil fleet seats.json` runs a native multi-seat supervisor over
`oxil-server` child processes. A seats file declares each seat's model,
alias, public port, memory budget, idle timeout, drafter, and engine flags.
The supervisor wakes seats on demand, reaps them when idle, and keeps the
sum of resident seat budgets under the machine's unified-memory ceiling.

## Command

```bash
oxil fleet seats.json
oxil fleet seats.json --dry-run
```

`--dry-run` parses and validates the file, resolves the RAM ceiling, and
prints the seat plan without binding ports or spawning children.

## Config Schema

The schema is strict: missing required fields, unknown fields, duplicate seat
ids, duplicate aliases, duplicate ports, and invalid values are rejected at
load time. A set of pinned seats whose combined `mem_gb` exceeds the ceiling
is also rejected at load time. Fields outside this schema (for example
operator status metadata) are not accepted.

Top level:

| Field | Required | Meaning |
| --- | --- | --- |
| `ceiling_gb` | no | Explicit RAM ceiling in GiB; overrides the machine probe. |
| `reserve_gb` | no | GiB subtracted from machine memory when `ceiling_gb` is omitted. Default `16`. |
| `over_cap` | no | `evict` (default) or `queue` when a wake would exceed the ceiling. |
| `seats` | yes | Map of seat id to seat object; must not be empty. |

Each seat:

| Field | Required | Meaning |
| --- | --- | --- |
| `model_dir` | yes | Model checkpoint directory (`--model-dir`). |
| `alias` | yes | Model alias served by the seat. |
| `port` | yes | Public port the supervisor binds for this seat. |
| `ctx` | yes | Declared context length in tokens. |
| `kv_tier` | yes | `tq4` or `bf16` (mapped to `--kv-quant`). |
| `idle_timeout` | yes | Seconds of inactivity before reaping; `0` pins the seat resident. |
| `mem_gb` | yes | Scheduler memory budget in GiB. |
| `draft_dir` | no | `DFlash2` draft checkpoint directory (`--dflash-dir`). |
| `engine` | yes | `oxil` in v1 (spawns `oxil-server`). |
| `think` | no | Optional boolean shorthand (`true` -> `--default-reasoning high`, `false` -> `--default-reasoning off`). Rejected if `flags` also sets `--default-reasoning`. |
| `flags` | no | Extra `oxil-server` flags appended verbatim. Managed flags are rejected. |
| `warm_tokens` | no | Warmup completion length after wake; `0` disables warmup. |

Example:

```json
{
  "ceiling_gb": 48,
  "reserve_gb": 16,
  "over_cap": "evict",
  "seats": {
    "glimmer-orch": {
      "model_dir": "/models/Muse-Glimmer-1.5-30B-orch-sft-merged-v5",
      "alias": "glimmer-orch",
      "port": 8000,
      "ctx": 16384,
      "kv_tier": "tq4",
      "idle_timeout": 0,
      "mem_gb": 15,
      "engine": "oxil",
      "flags": []
    },
    "qwen-judgment": {
      "model_dir": "/models/Qwen4-35B-A3B-judge-t22c",
      "alias": "qwen-judgment",
      "port": 8909,
      "ctx": 16384,
      "kv_tier": "tq4",
      "idle_timeout": 1800,
      "mem_gb": 10,
      "engine": "oxil",
      "flags": [],
      "warm_tokens": 60
    },
    "qwen-exec": {
      "model_dir": "/models/Qwen3-8B-4bit",
      "alias": "qwen-exec",
      "port": 8910,
      "ctx": 16384,
      "kv_tier": "tq4",
      "idle_timeout": 1800,
      "mem_gb": 9,
      "draft_dir": "/models/arbora-qwen3-8b-dflash2-drafter",
      "engine": "oxil",
      "flags": [],
      "warm_tokens": 60
    }
  }
}
```

## Design

### Crate boundary

The supervisor lives in a new `crates/oxil-fleet` library. `crates/oxil-cli`
adds the `oxil fleet` subcommand, binary discovery, and `libmlx` environment
wiring, and splits the existing CLI argument and dispatch code into
`args.rs`, `args_actions.rs`, and `dispatch.rs` so the new subcommand fits.
Existing engine and server crates are untouched.

### Public port and child port

Each seat keeps its declared public port. The bind host comes from the
common `--host` option (or `OXIL_HOST` / saved config; default `127.0.0.1`),
so `oxil --host 0.0.0.0 fleet seats.json` exposes the public listeners on
that interface while children always bind loopback. At startup the supervisor
binds every public port and spawns no children. A seat whose public port is
already in use is skipped with an error line naming the seat, and the
remaining seats still start; startup fails only when no seat port can be
bound. On the first connection to a port, the supervisor wakes the seat: it
reserves a free loopback port, spawns `oxil-server` on that internal port,
waits for `/health`, optionally runs warmup, and then forwards the original
connection. Subsequent connections reuse the running child. The proxy is a
raw TCP byte proxy, so OpenAI and Anthropic streaming responses pass through
unchanged.

### Wake on demand and health pass-through

The proxy handles every path the same way. A request to `/health` on a
sleeping seat wakes the seat first, then returns the child's response. While
a child is running, `/health` is passed straight through. If a seat cannot
start or cannot meet the RAM ceiling within the queue timeout, the proxy
returns HTTP 503 with the reason; a refused child connection returns 502.

### Idle reaping

Every seat with `idle_timeout > 0` gets its own background reaper thread,
not a global thread. The reaper polls at `idle_timeout / 4` seconds clamped
to `[1, 30]` and stops the child after the seat has been quiet for the full
timeout with no in-flight HTTP request. Busy counts HTTP requests, not TCP
connections: an idle HTTP/1.1 keep-alive socket does not pin the seat, and
the socket is closed when the child is reaped. Response boundaries are
tracked with `Content-Length`, chunked transfer encoding, or connection
close. Shutdown sends `SIGINT` first (so `oxil-server` can flush its SSD
cache) and escalates to `SIGKILL` after 10 seconds. `idle_timeout: 0` marks a
seat pinned: it is never reaped and is not an eviction candidate. A separate
watcher thread detects exited children for every seat, including pinned
seats, and reaps them without waiting for traffic.

### RAM-cap scheduling

The ceiling is `ceiling_gb` when present. Otherwise the supervisor reads
macOS unified memory with `sysctl -n hw.memsize`, converts to GiB, and
subtracts `reserve_gb` (default `16`, so a 64 GiB machine yields a 48 GiB
ceiling). Each seat declares a `mem_gb` budget; the scheduler sums budgets
of resident seats (including seats that are starting or being evicted) and
checks the wake against the ceiling.

Under `over_cap: evict`, if the wake does not fit, the scheduler picks the
coldest idle, non-pinned resident seats by last activity until the wake
fits, stops them, and then starts the requested seat. Busy, pinned,
starting, and reaping seats are never evicted. If no sequence of eligible
evictions makes the wake fit, or `over_cap: queue` is selected, the wake
waits for budget to free; it fails with HTTP 503 after 120 seconds.

Each child is also launched with `--memory-ceiling-gib <mem_gb>` so its own
memory guard enforces the same budget the scheduler accounts for, rather
than auto-detecting a ceiling near whole-machine RAM. When `draft_dir` is
omitted the child gets `--no-dflash`, so DFlash2 auto-discovery cannot load
an unbudgeted drafter. The combined `mem_gb` of pinned seats must fit under
the ceiling, validated at load time.

### Child arguments and engine flags

For each seat the supervisor runs `oxil-server` with:

- `--model-dir <model_dir>`
- `--host 127.0.0.1` and `--port <internal_port>`
- `--kv-quant <kv_tier>`
- `--memory-ceiling-gib <mem_gb>`
- `--dflash-dir <draft_dir>` when `draft_dir` is set, otherwise `--no-dflash`
- `flags` appended verbatim

Managed flags (`--model-dir`, `--host`, `--port`, `--kv-quant`,
`--memory-ceiling-gib`, `--dflash-dir`, `--no-dflash`) are rejected inside
`flags` to avoid conflicting argv.

`ctx` is declared scheduler metadata. `oxil-server` derives its context
window from the checkpoint and has no override flag, so `ctx` is validated
and shown in `--dry-run` output but is not passed on the command line.

Warmup is a single non-streaming `/v1/chat/completions` request with
`max_tokens` set to `warm_tokens` after the health check. A warmup failure
is logged and does not prevent the seat from serving.

### Process lifecycle and logs

The supervisor handles `SIGINT` and `SIGTERM`: it marks every seat shutting
down, sends `SIGINT` to each live child, waits a bounded 10 second grace,
escalates survivors to `SIGKILL`, joins the listener and reaper threads, and
exits 0. `SIGKILL` sent to the supervisor cannot be intercepted and may
leave children running. Child stdout and stderr go to
`$OXIL_FLEET_LOG_DIR/seat-<id>.log`, or
`~/.cache/oxil-hypic/fleet/seat-<id>.log` when the environment override is
unset. `oxil-server` resolves from `OXIL_BIN`, a sibling of the `oxil`
binary, or `PATH` via the existing CLI discovery path. The resolved
`libmlx` directory is passed through `DYLD_FALLBACK_LIBRARY_PATH` using the
same helper as other CLI launchers.

## Non-goals in v1

- Per-request LoRA adapter routing. It composes with the fleet seat choice
  from #93 but is not implemented here.
- Dynamic config reload or a control socket.
- Cross-machine scheduling, metrics export, or priority tiers beyond
  eviction of the coldest idle seat.
- Engines other than `oxil` (the schema validates `engine: "oxil"`).

## Tests

`crates/oxil-fleet/tests` covers the strict config schema (full field set,
missing required fields, unknown fields, duplicate seat ids, duplicate
ports/aliases, invalid values, pinned-sum ceiling validation),
managed-flag rejection, the `oxil-server` argument construction (including
`--memory-ceiling-gib`, `--dflash-dir`, and `--no-dflash`), the RAM-cap
scheduler arithmetic (under cap, over cap with coldest-idle eviction, busy
and pinned exclusions, multi-seat eviction, queue policy), idle-timeout
deadlines and poll intervals, machine-ceiling arithmetic, and runtime
integration tests with a fake `oxil-server`: SIGTERM shutdown stops resident
children, an idle keep-alive socket does not block reaping, spawned argv
carries the memory ceiling and drafter disable flag, pinned crashed children
are reaped without traffic, and an occupied public port skips only that
seat.
