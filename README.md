# Zulu-Walker

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Platforms](https://img.shields.io/badge/platform-MaixCAM%20%7C%20Linux%20%7C%20Windows-orange.svg)](#platforms-and-engines)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE)

A modular Python scheduling and vision-control framework for robotics and edge vision systems. It decouples hardware backends, inference engines, multi-process domain scheduling, and application logic so the same app runs on **Linux / Windows** desktops for development and deploys directly to embedded targets like **MaixCAM / MaixCAM2**.

**`main`** holds the reusable core (`framework/` + `modules/`), sample applications (`apps/`), and a ready-to-run, model-free **AprilTag 6-DoF pose estimation demo** (`apps/apriltag_pose`) configured as the default MaixCAM2 entry point. Full competition robots live on separate [branches](#competition-branches).

---

## Quick Start

### 1. Run the Default AprilTag 6-DoF Demo on MaixCAM2

![MaixCAM2 AprilTag 6-DoF Demo](docs/assets/apriltag_demo_maixcam2.jpg)

No external neural-network weights are required (`project_config.yaml` defaults to `platform: maixcam2`, `640x480 @60fps`, `apps/apriltag_pose` running at ~58–60 FPS on MaixCAM2).

On the device (MaixPy firmware ships `maix` and `cv2`; install `numpy` and `pyyaml` from `requirements.txt` if needed):

- **MaixVision**: open the project and click **Run** directly — root [`main.py`](main.py) bootstraps `project_config.yaml`.
- **CLI**:
  ```bash
  python run.py main
  ```

To test pose estimation immediately without printing paper tags, run the interactive PC screen target on a desktop monitor and point MaixCAM2 at the screen:

```bash
python tools/apriltag_screen.py --tag-id 0 --size-px 320 --screen-ppi 96
```

Hotkeys in the screen target window: `+`/`-` resize tag, `n`/`p` switch tag ID, `m` cycle motion (`STATIC` / `HORIZONTAL` / `CIRCLE`), `r` toggle roll rotation, `f` fullscreen, `q` quit.

### 2. Run on Desktop (Linux / Windows)

```bash
git clone https://github.com/ju1c3rSH/Zulu-Walker.git
cd Zulu-Walker

# Linux
python -m pip install -r requirements-linux.txt
# Windows
py -m pip install -r requirements-windows.txt
```

Run the same **AprilTag 6-DoF demo** on a desktop webcam:

```bash
python run.py main --config apps/apriltag_pose/config.windows.yaml
```

Or launch the desktop YOLO11n panel (`display.backend: "panel"` with `onnxruntime` and `deploy/models/yolo11n/yolo11n.onnx` on camera `0`):

```bash
python run.py main --config configs/project_config.desktop.yaml
```

To debug a standalone OpenCV detector directly against a camera (`cargo`, `circle`, `ring`, `line`, `pendulum_calib`):

```bash
python run.py debug line -c 0
```

### 3. Build Your Own Application

Add a package under `apps/<your_app>/` containing:
- `module.yaml` — declares the module ID, entrypoint, and required/provided channels.
- Pure domain logic (`logic.py`, testable headless without hardware) and `RuntimeModule` implementations (e.g., vision worker + pose/control consumer).
- A YAML config (`domains`, `modules`, `links`) that assigns modules to `in_process`, `thread`, or `process` domains.

See [`apps/apriltag_pose`](apps/apriltag_pose) and [`apps/example_tracker`](apps/example_tracker) for complete multi-domain references.

---

## Architecture

Dependencies flow strictly downward; `framework/` never imports `apps/` or `app/`.

```text
apps/         Self-contained applications & demos (apriltag_pose, example_tracker)
app/          Application wiring & host loop entrypoints
modules/      Reusable hardware/service modules (vision, UART v2.1, battery, WiFi)
framework/    Core runtime: declarative domain scheduler, IPC, HAL, inference, HUD
tools/        Host utilities (e.g. tools/apriltag_screen.py)
```

Four design decisions shape the codebase:

1. **Declarative Multi-Domain Runtime (`framework/runtime/`)** — `DomainSupervisor` isolates workloads into `in_process`, `thread`, or `process` domains declared in YAML (`domains` / `modules` / `links`) with CPU core pinning, shared-memory data slots (`slot` / `frame_slot`), command pipes (`cmd_queue`), and throttled Pipe heartbeats for fail-fast fault detection.
2. **Structural HAL (`framework/hal/`)** — `Camera`, `Display`, `Uart`, `AIInference`, `FrameSink`, `Watchdog`, and `SysInfo` are Python `Protocol`s. `Machine.create_for_domain()` instantiates only the resources declared by each domain (`maixcam2`, `maixcam1`, `linux`, or `mock`).
3. **Inference Engine as Deployment Config (`framework/inference/`)** — `ai.engine` selects one backend (`maix_nn`, `onnxruntime`, or `ncnn`; omit to use firmware `maix.nn` directly). There is no fallback chain: a missing engine or a `manifest.yaml` runtime version mismatch fails immediately at startup.
4. **Data-Only HUD (`framework/ui/`)** — Layouts convert `ViewState` into a `Scene` of drawing primitives and hit boxes (`device` and `desktop` built-in, or `"module.path:ClassName"` via `display.layout`). Layout code never touches pixels and can be unit-tested headless before rendering onto `MaixCanvas` or `CvCanvas`.

---

## Competition Branches

`main` carries the evolving framework base and default demos. Full robot implementations from past competitions are preserved on separate branches:

> **Compatibility Warning**: Because `main` undergoes frequent architectural changes (such as declarative multi-domain scheduling, `RuntimeModule`, `apps/`, and Pipe heartbeats), **many features, configs, and docs on `main` do not apply to older competition branches**. When working on a competition branch, refer to the docs and configs checked into that branch.

| Branch | Competition / Scope |
|---|---|
| `release/2026H` | 2026 NUEDC Problem H (balancing rolling-ball control: UART bridge, alpha-beta state estimation, two-phase rail calibration, WiFi streaming) |
| `ElectricCompetition2026-Spacial` | 2026 Electronics Design Competition (电赛) |
| `LoongXiang-Spacial` | 2025 NUEDC Problem E (2025 电赛 E 题) |
| `GongChuang2026-Spacial` | 2026 Engineering Practice & Innovation Competition (工创赛) |
| `EOD2026-Spacial` / `EOD2026-NearCam` | 2026 Engineering Competition (2026 工科赛) |

---

## Platforms and Engines

| `platform` | Host / Target | Camera & Display | `ai.engine` options |
|---|---|---|---|
| `maixcam2` | MaixCAM2 (AX630C) | MIPI CSI, 640×480 LCD | `maix_nn` (kernel) or omit (firmware `maix.nn`) |
| `maixcam1` | MaixCAM / Pro | MIPI CSI, 552×368 screen | `maix_nn` or omit |
| `linux` | Linux / Windows PC | V4L2 / DirectShow (`cv2`), OpenCV panel | `onnxruntime`, `ncnn` |
| `mock` | Headless / CI | Synthetic frames | Mock |

To check which desktop hardware accelerators (CUDA, DirectML, ROCm, Vulkan) are active in your environment:

```bash
python scripts/check_accelerators.py --config configs/project_config.desktop.yaml
```

---

## Packaging for MaixCAM

`deploy/maixcam/app.yaml` is an explicit file allow-list — anything omitted from `files` is not packaged by `maixpack`. Root `main.py` is already in place; verify import closure before packaging:

```bash
python scripts/check_package.py   # verify AST import closure (case-sensitive)
cp deploy/maixcam/app.yaml ./app.yaml
maixpack
```

---

## Checks and Documentation

```bash
python -m pytest tests -q
python scripts/check_platform_isolation.py   # enforce HAL / engine import boundaries
python scripts/check_boot_scope.py           # guard app/main.py boot-order scoping
python scripts/check_package.py              # verify MaixCAM package import closure
```

All checks are also configured in `.pre-commit-config.yaml`.

Detailed docs:
- [Documentation Index](docs/README.md) — branch compatibility notice and full guide map
- [Architecture Overview](docs/architecture/overview.md) · [Multi-Domain Runtime & IPC](docs/architecture/runtime.md) · [HAL](docs/architecture/hal.md) · [Building Apps](docs/architecture/building_apps.md)
- [Inference Kernel Spec](docs/architecture/inference/) · [Desktop Backends](docs/architecture/desktop_inference_backends.md)
- [Archived Legacy & Competition Docs](docs/archive/README.md)

## License

[CC BY-NC-SA 4.0](LICENSE) — share and adapt for non-commercial use with attribution and under the same license; commercial use requires a separate agreement with the author.
