<img align="right" src="https://github-readme-stats.vercel.app/api?username=ju1c3rSH&show_icons=true&hide_border=true&theme=vue-dark&custom_title=Zulu-Walker&count_private=true">

# Zulu-Walker
## Hi there 👋
### 😄 Introduction
Zulu-Walker is a modular Python framework for vision-driven robotics on MaixCAM2 (AX630C): hardware abstraction, a generic state-machine engine, a pluggable inference kernel and a data-only HUD — with only the mission logic left to you.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Platforms](https://img.shields.io/badge/platform-MaixCAM%20%7C%20Linux%20%7C%20Windows-orange.svg)](#-supported-platforms)
[![License](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE)

**Status:** active — beta. The core API is stable enough to build on, but expect churn while the contest runs. This branch carries the reusable framework; the complete mission implementation (UART bridge, ball state estimation, two-phase rail calibration, WiFi streaming) lives on `release/2026H`.

### 🚀 Features
- **Three layers, one direction** — `app/` is mission logic, `modules/` optional capabilities, `framework/` the engine. The framework never imports application code.
- **Hardware abstraction** — `Camera`, `Display`, `Uart`, `AIInference`, `FrameSink`, `Watchdog`, `SysInfo` are structural `Protocol`s with four backends: MaixCAM, Linux, Windows and `mock`.
- **Pluggable inference** — one `ai.engine` key selects `maix_nn`, `onnxruntime` or `ncnn`. A named engine that is unavailable fails at startup; no candidate chain, no silent downgrade.
- **Generic state machine & event bus** — event- or return-value-driven transitions, a `run_to_completion()` cascade guard, thread-safe pub/sub with bounded history.
- **Vision pipeline** — capture → `image2cv` → serial tasks; results land in a latest-value slot consumed by the main thread.
- **Data-only HUD** — a layout turns `ViewState` into a `Scene` of primitives plus hit boxes, rendered through OpenCV or straight onto a `maix.Image`. Layouts are registered by name and swappable from configuration.
- **Framed UART protocol** — SOF, length, type, payload, CRC16-CCITT, parsed by a byte-level state machine that re-anchors on noise.
- **No hard dependencies** — `numpy` and `pyyaml` only; OpenCV, pyserial, Rich and the inference runtimes are platform extras.

### 🧩 Supported Platforms
| Platform | `platform` value | Camera | Display |
|---|---|---|---|
| MaixCAM2 | `maixcam2` | MIPI CSI (`maix.camera`) | 640×480 LCD, AX630C NPU |
| MaixCAM / Pro | `maixcam1` | MIPI CSI | 552×368 touchscreen |
| Linux | `linux` | V4L2 (`cv2.VideoCapture`) | OpenCV window |
| Windows | `linux` | DirectShow (`cv2.VideoCapture`) | OpenCV window |
| None | `mock` | synthetic frames | headless, for CI |

Optional capabilities — watchdog, memory stats, exit check, panel — are probed by name, so a backend can add one without the framework knowing.

### 🧠 Inference Engines
| Engine | `ai.engine` | Runs on | Artifact |
|---|---|---|---|
| MaixPy NPU | `maix_nn` | MaixCAM / MaixCAM2 | `.mud` + `manifest.yaml` |
| ONNX Runtime | `onnxruntime` | Linux / Windows | `.onnx` + `manifest.yaml` |
| ncnn | `ncnn` | Linux / Windows | `.param` / `.bin` + `manifest.yaml` |
| Platform backend | *(omit the key)* | MaixCAM | `.mud` only |

All engines share one kernel (`framework/inference/`): the manifest pins artifact, labels and frame contract, so swapping an engine does not change calling code. `python scripts/check_accelerators.py` reports which execution providers are actually live.

### ⚡ Quick Start
```bash
git clone https://github.com/ju1c3rSH/Zulu-Walker.git
cd Zulu-Walker
python -m pip install -r requirements.txt      # MaixCAM / minimal
python -m pip install -r requirements-linux.txt # desktop extras

python run.py main                              # device
python run.py main --config configs/project_config.desktop.yaml
python run.py debug line                        # live detector debugger
```

```yaml
platform: maixcam2                # maixcam2 | maixcam1 | linux | mock
cameras:
  - camera_id: "main"
    width: 1280
    height: 352
    fps: 60
uart_defaults: { port: "/dev/ttyS4", baudrate: 921600 }
ai:
  engine: "maix_nn"               # maix_nn | onnxruntime | ncnn | omit
display:
  layout: "desktop"               # device | desktop | "module.path:ClassName"
```

Booting from Python is three objects and one coordinator: `EventBus` → `Machine.create(yaml)` → `ModuleManager.run_main_loop(coordinator=...)`. `MyCoordinator` is the only project-specific piece — it drains the bus, advances the state machines and turns vision results into actuator commands.

### 📦 Deploying to MaixCAM
Copy `deploy/maixcam/app.yaml` and `main.py` to the repository root, then adjust `files` in `app.yaml`. It is an exact allow-list: an imported module that is not listed is not shipped, and the failure appears only after flashing.

```bash
python scripts/check_package.py   # verify the dependency closure first
maixpack
```

### 🧪 Checks
```bash
python -m pytest tests -q
python scripts/check_platform_isolation.py && python scripts/check_boot_scope.py
```
Both run in `.pre-commit-config.yaml`.

### 📚 Documentation
- [Architecture overview](docs/architecture/overview.md) · [Core framework](docs/architecture/core_framework.md) · [HAL](docs/architecture/hal.md)
- [Threading model](docs/architecture/threading.md) · [State machines](docs/architecture/state_machine.md) · [Building applications](docs/architecture/building_apps.md)
- [Inference kernel](docs/architecture/inference/) · [Desktop inference backends](docs/architecture/desktop_inference_backends.md)
- [Competition notes and protocol specs](docs/competition/)

Most documents are written in Chinese; code, comments and configuration keys are in English.

### 📫 Contact me
* GitHub: https://github.com/ju1c3rSH
* Issues: https://github.com/ju1c3rSH/Zulu-Walker/issues
* Docs: `docs/`

### 📄 License
[CC BY-NC-SA 4.0](LICENSE) — share and modify for any non-commercial purpose with credit and the same license; commercial use needs a separate agreement with the author.
