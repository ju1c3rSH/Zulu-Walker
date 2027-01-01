# Zulu-Walker Documentation

> **架构演进与分支兼容性提示**
>
> `main` 分支的框架架构仍在持续迭代演进（例如已迁移至声明式多域调度 `domains`/`modules`/`links`、`RuntimeModule` 统一契约、`apps/` 应用层以及 `Pipe` 心跳保活，移除了早期的 `AppCoordinator` 与 `ModuleManager`）。
>
> **旧比赛分支**（如 `release/2026H`、`ElectricCompetition2026-Spacial`、`LoongXiang-Spacial`、`GongChuang2026-Spacial`、`EOD2026-Spacial` / `EOD2026-NearCam`）基于历史上某一阶段的旧架构构建，**`main` 分支上的许多新功能、配置格式与本文档内容在旧比赛分支中并不适用**。如果在维护旧比赛分支，请以对应分支内检出的文档和代码为准。

---

## Current Architecture (`main`)

| Document | Scope |
|---|---|
| [Architecture Overview](architecture/overview.md) | 4-layer structure (`apps/` → `app/` → `modules/` → `framework/`), data flow, and isolation boundaries |
| [Multi-Domain Runtime & IPC](architecture/runtime.md) | `DomainSupervisor`, `in_process`/`thread`/`process` domains, `ChannelRegistry`, SHM slots, `Pipe` heartbeat, and fault recovery |
| [Hardware Abstraction Layer (HAL)](architecture/hal.md) | Structural `Protocol`s, `Machine.create_for_domain()`, `SUPPORTS_PROCESS`, and platform backends (`maixcam2`, `maixcam1`, `linux`, `mock`) |
| [Building Applications](architecture/building_apps.md) | Creating `apps/<project>/` packages (`module.yaml`, `RuntimeModule`, declarative YAML, packaging) |
| [Inference Kernel Spec](architecture/inference/README.md) | Inference contracts, `manifest.yaml`, engine selection, and backend specs (`maix_nn`, `ncnn`, `onnxruntime`, `rknn_lite`) |
| [Desktop Inference Backends](architecture/desktop_inference_backends.md) | Linux / Windows desktop accelerator setup (CUDA, DirectML, ROCm, Vulkan) |

## Default Demo & Tools

- [`apps/apriltag_pose/`](../apps/apriltag_pose/) — Default model-free 6-DoF AprilTag pose demo (`project_config.yaml` on MaixCAM2, `apps/apriltag_pose/config.windows.yaml` on desktop).
- [`apps/example_tracker/`](../apps/example_tracker/) — Minimal multi-domain tracker template.
- [`tools/apriltag_screen.py`](../tools/apriltag_screen.py) — Interactive PC screen target generator for testing MaixCAM2 / webcam pose estimation.

## Archive (Legacy & Competition Docs)

Historical competition specifications, serial protocols, pre-refactor design notes, and retrospectives are preserved under [`docs/archive/`](archive/README.md). They are kept for reference only and do **not** reflect the current `main` runtime.
