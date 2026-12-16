# Zulu-Walker

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Platforms](https://img.shields.io/badge/platform-MaixCAM%20%7C%20Linux%20%7C%20Windows-orange.svg)](#platforms-and-engines)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE)

A modular Python scheduling and vision-control framework for robotics and edge vision systems. It decouples hardware backends, inference engines, UI layouts, and mission orchestration so the same application runs on **Linux / Windows** desktops for development and deploys to embedded targets like **MaixCAM / MaixCAM2**.

The goal is a general-purpose orchestration framework rather than a single-purpose robot codebase: **`main`** holds the reusable core (`framework/` + `modules/`) and a blank `app/` skeleton, while concrete competition implementations live on separate [branches](#competition-branches).

---

## Quick Start

### 1. Run on Desktop (Linux / Windows)

```bash
git clone https://github.com/ju1c3rSH/Zulu-Walker.git
cd Zulu-Walker

# Linux
python -m pip install -r requirements-linux.txt
# Windows
py -m pip install -r requirements-windows.txt

python run.py main --config configs/project_config.desktop.yaml
```

This launches the OpenCV desktop panel (`display.backend: "panel"`) with `onnxruntime` running the bundled `deploy/models/yolo11n/yolo11n.onnx` model on camera `0`.

To debug a standalone OpenCV detector directly against a camera (`cargo`, `circle`, `ring`, `line`, `pendulum_calib`):

```bash
python run.py debug line -c 0
```

### 2. Run on MaixCAM2

On the device (MaixPy firmware already ships `maix`), only `numpy` and `pyyaml` are required (`requirements.txt`):

```bash
python run.py main
```

This reads `project_config.yaml` (`platform: maixcam2`, `1280x352 @60fps`, `ai.engine: "maix_nn"`, UART `/dev/ttyS4 @921600`).

### 3. Write Your Mission

All project-specific orchestration goes into [`app/coordinator.py`](app/coordinator.py) (`AppCoordinator.loop()`). `app/main.py` wires `EventBus`, `Machine.create(config)`, and `ModuleManager` — replacing `AppCoordinator` is the entire integration surface for a new robot or contest task.

---

## Architecture

Dependencies flow strictly downward; `framework/` never imports `app/`.

```text
app/          Application wiring (main.py) & mission logic (coordinator.py)
modules/      Optional capabilities: vision pipeline, UART v2.1, battery, WiFi stream
framework/    Reusable core: HAL, inference kernel, data-only HUD, FSM, EventBus
```

Three design decisions shape the codebase:

1. **Structural HAL (`framework/hal/`)** — `Camera`, `Display`, `Uart`, `AIInference`, `FrameSink`, `Watchdog`, and `SysInfo` are Python `Protocol`s. `Machine.create()` instantiates the active backend (`maixcam2`, `maixcam1`, `linux`, or `mock`); optional platform capabilities are probed by name.
2. **Inference Engine as Deployment Config (`framework/inference/`)** — `ai.engine` selects one backend (`maix_nn`, `onnxruntime`, or `ncnn`; omit to use firmware `maix.nn` directly). There is no fallback chain: a missing engine or a `manifest.yaml` runtime version mismatch fails immediately at startup.
3. **Data-Only HUD (`framework/ui/`)** — Layouts convert `ViewState` into a `Scene` of drawing primitives and hit boxes (`device` and `desktop` built-in, or `"module.path:ClassName"` via `display.layout`). Layout code never touches pixels and can be unit-tested headless before rendering onto `MaixCanvas` or `CvCanvas`.

---

## Competition Branches

`main` only carries the framework base. Full robot implementations from past and ongoing competitions are preserved on separate branches:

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

`deploy/maixcam/app.yaml` is an explicit file allow-list — anything omitted from `files` is not packaged by `maixpack`.

```bash
# Copy deploy/maixcam/app.yaml and deploy/maixcam/main.py to repo root, then:
python scripts/check_package.py   # verify AST import closure (case-sensitive)
maixpack
```

---

## Checks and Documentation

```bash
python -m pytest tests -q
python scripts/check_platform_isolation.py   # enforce HAL / engine import boundaries
python scripts/check_boot_scope.py           # guard app/main.py boot-order scoping
```

All checks are also configured in `.pre-commit-config.yaml`.

Detailed docs (mostly in Chinese; code and config keys in English):
- [Project Context](PROJECT_CONTEXT.md) — directory map, threading model, data flow, and known caveats
- [Architecture Overview](docs/architecture/overview.md) · [HAL](docs/architecture/hal.md) · [Threading](docs/architecture/threading.md) · [Building Apps](docs/architecture/building_apps.md)
- [Inference Kernel Spec](docs/architecture/inference/) · [Desktop Backends](docs/architecture/desktop_inference_backends.md)
- [Competition Notes & Protocols](docs/competition/)

## License

[CC BY-NC-SA 4.0](LICENSE) — share and adapt for non-commercial use with attribution and under the same license; commercial use requires a separate agreement with the author.
