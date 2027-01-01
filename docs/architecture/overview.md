# Architecture Overview

Zulu-Walker is a declarative, multi-domain Python scheduling and vision-control framework. Every workload—from camera capture and detection to pose estimation, battery telemetry, and desktop HUD—is a `RuntimeModule` wired through YAML configuration (`domains`, `modules`, `links`).

> **Scope note**: This document describes the current `main` architecture. Older competition branches use the legacy `AppCoordinator` / `ModuleManager` layout (see [`docs/archive/legacy_architecture/`](../archive/legacy_architecture/)).

## Four-Layer Structure

Dependencies flow strictly downward. `framework/` never imports `modules/`, `app/`, or `apps/` (enforced by `scripts/check_platform_isolation.py`).

```text
apps/        Self-contained applications & demos (apriltag_pose, example_tracker)
app/         Thin bootstrap entrypoints (app/main.py -> framework/runtime/bootstrap.py)
modules/     Reusable domain modules (vision, desktop panel, UART v2.1, battery, WiFi)
framework/   Core runtime: DomainSupervisor, IPC, HAL, inference kernel, HUD, FSM
```

## Boot & Execution Flow

1. **Entrypoint**: `main.py` (MaixVision) or `run.py main --config <yaml>` invokes `app/main.py`, which delegates to `framework/runtime/bootstrap.py`.
2. **Plan & Topology Validation**: `build_runtime_plan()` parses `domains`, `modules`, and `links`, resolves `module.yaml` descriptors across `modules/` and `apps/`, validates codecs and HAL resource ownership (`validate_topology()`), and fails fast before any process starts.
3. **Domain Startup (`DomainSupervisor`)**:
   - `in_process` domain (typically `core`) initializes its declared HAL resources via `Machine.create_for_domain()` and runs modules on the host loop.
   - `process` / `thread` domains (typically `vision`) spawn isolated workers, allocate only their own HAL resources (e.g., `cameras`, `display`), and signal `"READY"` over the event pipe.
4. **Steady-State Loop**:
   - Workers exchange latest-value data over lock-free shared memory (`slot`, `frame_slot`), commands over MPSC pipes (`cmd_queue`), and events/logs/10 Hz heartbeats over the event pipe (`event_bridge`).
   - `DomainSupervisor.poll()` drains worker events and checks liveness against `heartbeat_timeout_s`.

## Design Principles

- **Fail-fast over silent fallback**: Missing inference engines, bad configs, invalid codecs, or dead critical domains raise immediately rather than degrading silently.
- **Per-domain resource isolation**: A domain only instantiates the HAL resources it declares in YAML (`resources: [cameras, display]`).
- **Headless testability**: Pure algorithms (`logic.py`) and HUD layouts (`framework/ui/`) have zero hardware dependencies and run under `pytest` with `platform: mock`.
- **Explicit packaging closure**: `deploy/maixcam/app.yaml` lists every file packaged by `maixpack`, verified by `scripts/check_package.py`.

## Related Docs

- [Multi-Domain Runtime & IPC](runtime.md)
- [Hardware Abstraction Layer (HAL)](hal.md)
- [Building Applications](building_apps.md)
- [Inference Kernel Spec](inference/README.md)
