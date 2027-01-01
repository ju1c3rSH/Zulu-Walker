# Multi-Domain Runtime & IPC

Zulu-Walker isolates workloads into **domains** configured declaratively in YAML (`domains`, `modules`, `links`) and managed by `DomainSupervisor` (`framework/runtime/supervisor.py`).

## Domain Execution Modes

| Mode | Isolation | Typical Use |
|---|---|---|
| `in_process` | Host main thread | `core` control loop, battery polling, pose/state consumers |
| `thread` | Background Python thread | Lightweight I/O when platform `SUPPORTS_PROCESS = False` |
| `process` | Spawned child process (`multiprocessing` `spawn`) | CPU-heavy `vision` pipelines on multi-core targets (e.g., MaixCAM2) |
| `auto` | Resolves to `process` if platform `SUPPORTS_PROCESS`, else `thread` | Portable configs shared across MaixCAM1/2 and desktop |

Each domain declares:
- `cores`: optional CPU affinity list (e.g. `core: [0]`, `vision: [0, 1]`).
- `tick_hz` / `tick_idle_s`: scheduling cadence in `DomainRunner`.
- `resources`: exclusive or shared HAL resources initialized via `Machine.create_for_domain()`.
- `critical`, `restart_policy` (`none` / `backoff`), `startup_timeout_s`, `heartbeat_timeout_s`.

## Module Lifecycle (`RuntimeModule`)

Modules implement four methods driven by `DomainRunner`:

1. `setup(ctx: DomainContext) -> None` — obtain role-typed channel endpoints from `ctx.channels`.
2. `start() -> None` — allocate runtime state before the tick loop begins.
3. `step() -> bool` — execute one non-blocking tick; return `True` if work was performed.
4. `stop() -> None` — release resources in reverse start order.

Per-module `interval_s` in YAML divides execution frequency within a domain without blocking other modules.

## Channel Kinds & IPC Primitives

`links` enforces single-writer / multi-reader rules for shared-memory channels and MPSC fan-in for command queues at startup (`validate_topology()`):

| Channel `kind` | Cross-Process Transport | Semantics |
|---|---|---|
| `slot` | `ShmSeqLockSlot` (`framework/ipc/shm_slot.py`) | Latest-value structured state (`json`, `bytes`, or custom `SlotCodec`), single writer |
| `frame_slot` | `ShmDoubleBufferSlot` (`framework/ipc/shm_slot.py`) | Zero-pickle double-buffered image frames (`size_from_camera` supported), single writer |
| `cmd_queue` | `PipeCmdSender` / `MultiPipeCmdReceiver` (`framework/ipc/pipe_channels.py`) | Lossless MPSC command queue with optional `replace=True` coalescing |
| `event_bridge` | `PipeEventEmitter` / `PipeEventReceiver` | Domain events, forwarded logs (`LOG`), errors (`ERROR`), and worker heartbeats (`HB`) |

## Heartbeat & Fault Handling

- **Process domains**: Workers emit a throttled 10 Hz `"HB"` frame over the existing `PipeEventEmitter` (`evt_send` → `evt_recv`). `DomainSupervisor.poll()` drains events and updates `_last_hb_ns` on the supervisor side. Using the kernel pipe avoids user-space shared-memory torn reads across 32-bit and 64-bit CPUs and requires no dedicated heartbeat SHM segment.
- **Thread domains**: `DomainThreadRunner` updates `_last_hb_ns` directly on each loop iteration.
- **Fault policy**: If a domain exits or `(now - _last_hb_ns) >= heartbeat_timeout_s`, a `critical: true` domain raises immediately (fail-fast), while a non-critical domain emits `DomainExitedEvent` and optionally restarts with exponential backoff (`_ChannelProxy` hot-rebinds channels on restart).
