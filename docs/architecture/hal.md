# Hardware Abstraction Layer (HAL)

`framework/hal/` decouples hardware access from application and runtime code via Python `Protocol`s (`framework/hal/interface/`). Platform implementations live exclusively under `framework/hal/platforms/<name>/` and are selected at startup by `platform:` in YAML.

## Structural Protocols

Core hardware interfaces are defined as structural `Protocol`s so mock objects and platform adapters work without inheritance:

- `Camera` / `CameraHub` — frame acquisition (BGR `np.ndarray` or native raw frames) and multi-camera lifecycle.
- `Display` / `FrameSink` — screen output (`MaixCam2Display`, `MaixLcdSink`, OpenCV desktop `panel` or window).
- `Uart` — serial framing and I/O.
- `AIInference` — unified inference facade backed by `framework/inference/` (see [Inference Kernel Spec](inference/README.md)).
- `Battery`, `Watchdog`, `SysInfo`, `ExitCheck` — board telemetry, hardware WDT feeding, and graceful exit checks.

## Per-Domain Resource Initialization

Instead of initializing every device globally in one process, each domain declares the subset of HAL resources it owns:

```yaml
domains:
  core:
    mode: in_process
    resources: [battery, sysinfo, exit_check, watchdog]
  vision:
    mode: process
    resources: [cameras, display]
```

`Machine.create_for_domain(config_path, resources=..., cfg=...)` instantiates only those requested resources inside that domain's process or thread. `validate_topology()` checks exclusive vs. shared resource conflicts (including `custom_resources`) before any domain starts.

## Supported Platforms

| `platform` | Target Hardware | `SUPPORTS_PROCESS` | Camera & Display | AI Backends |
|---|---|---|---|---|
| `maixcam2` | MaixCAM2 (AX630C) | `True` | MIPI CSI, 640×480 LCD (`maix.display`) | `maix_nn` or firmware `maix.nn` (optional) |
| `maixcam1` | MaixCAM / Pro (SG2002) | `False` | MIPI CSI, 552×368 screen | `maix_nn` or firmware `maix.nn` |
| `linux` | Linux / Windows PC | `True` | OpenCV (`cv2.VideoCapture`), desktop panel / window | `onnxruntime`, `ncnn` |
| `mock` | Headless / CI | `True` | Synthetic frames | Mock |

## Isolation Enforcement

- Platform-specific imports (`maix`, `cv2`, `serial`, `onnxruntime`, etc.) must stay inside `framework/hal/platforms/<name>/` or dedicated backend modules.
- Run `python scripts/check_platform_isolation.py` to verify HAL and inference import boundaries.
