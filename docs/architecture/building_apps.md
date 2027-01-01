# Building Applications on Zulu-Walker

Zulu-Walker follows an **everything-is-a-`RuntimeModule`** architecture. There is no privileged `AppCoordinator`; project-specific logic lives under `apps/<project>/` as standard `RuntimeModule` packages wired through declarative YAML (`domains`, `modules`, `links`).

## Recommended Layout

```text
apps/
  my_project/
    __init__.py
    logic.py        # Pure Python algorithm/control logic (zero HAL/framework imports)
    module.py       # RuntimeModule adapter reading/writing via ctx.channels
    module.yaml     # Module descriptor (entrypoint, hal_requires, depends_on)
    app_config.yaml # Declarative domains, channels, modules, and links
```

Working references in the repository:
- [`apps/apriltag_pose/`](../../apps/apriltag_pose/) — Default MaixCAM2 & desktop 6-DoF AprilTag pose demo (`config.maixcam2.yaml`, `config.windows.yaml`, plus `tools/apriltag_screen.py` and root `main.py`).
- [`apps/example_tracker/`](../../apps/example_tracker/) — Minimal multi-domain tracker template.

## Module Contract (`RuntimeModule`)

Every module implements four methods:

- `setup(self, ctx: DomainContext) -> None`: acquire role-typed channel endpoints from `ctx.channels` (`slot_reader`, `slot_writer`, `frame_reader`, `frame_writer`, `cmd_sender`, `cmd_receiver`, `event_publisher`).
- `start(self) -> None`: initialize runtime state before the domain loop begins.
- `step(self) -> bool`: perform one non-blocking tick and return `True` if work was done.
- `stop(self) -> None`: release resources deterministically (called in reverse start order).

## Declarative Configuration

Each application config declares three top-level sections:

1. `domains`: execution domains (`in_process`, `thread`, `process`, or `auto`), CPU affinity (`cores`), cadence (`tick_hz` or `tick_idle_s`), `critical` / `restart_policy`, HAL `resources`, and owned `channels`.
2. `modules`: enabled modules assigned to domains, with optional per-module `interval_s` frequency division.
3. `links`: explicit `writers` and `readers` for every channel. Topology validation (`validate_topology`) rejects orphan channels, multi-writer lock-free slots, invalid codecs, and resource conflicts at startup before any worker starts.

## Isolation Rules

- `framework/` never imports `modules/`, `app/`, or `apps/` (enforced by `scripts/check_platform_isolation.py`).
- Platform-specific code belongs exclusively under `framework/hal/platforms/<name>/` and declares `SUPPORTS_PROCESS: bool`.

## Cross-Process Serialization & Packaging

- Channels using `codec: json` across `process` domains deserialize to `dict` payloads; either accept `Mapping` inputs in your module or configure a custom `SlotCodec` (`module.path:CodecClass`).
- When deploying an app module under `apps/<project>/` to MaixCAM / MaixCAM2, list its Python files and `module.yaml` in `deploy/maixcam/app.yaml` (`scripts/check_package.py` verifies both `modules/` and `apps/`).
