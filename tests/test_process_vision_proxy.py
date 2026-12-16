"""End-to-end tests for VisionPort and ProcessVisionProxy (real spawn IPC)."""

from __future__ import annotations

import time

import pytest

from framework.hal.interface import VisionPort
from framework.hal.machine import ProcessConfig
from framework.ipc import ProcessVisionProxy


def _write_configs(tmp_path):
    viz_cfg = tmp_path / "vision_config.yaml"
    viz_cfg.write_text(
        "pipelines:\n"
        "  - pipeline_id: main\n"
        "    camera_id: mock_cam\n"
        "    width: 320\n"
        "    height: 240\n"
        "    tasks: []\n",
        encoding="utf-8",
    )
    proj_cfg = tmp_path / "project_config.yaml"
    proj_cfg.write_text(
        "platform: mock\n"
        "runtime_mode: process\n"
        "display_enabled: false\n"
        "cameras:\n"
        "  - camera_id: mock_cam\n"
        "    source: 0\n"
        "    width: 320\n"
        "    height: 240\n",
        encoding="utf-8",
    )
    return str(proj_cfg), str(viz_cfg)


def test_process_vision_proxy_satisfies_vision_port_and_runs_spawn_worker(tmp_path) -> None:
    proj_cfg, viz_cfg = _write_configs(tmp_path)
    wdt_calls = 0

    def _wdt():
        nonlocal wdt_calls
        wdt_calls += 1

    proxy = ProcessVisionProxy(
        config_path=proj_cfg,
        cfg={
            "platform": "mock",
            "runtime_mode": "process",
            "display_enabled": False,
            "cameras": [{"camera_id": "mock_cam", "source": 0}],
        },
        process_cfg=ProcessConfig(heartbeat_timeout_s=2.0, startup_timeout_s=10.0),
        enable_frame_shm=False,
        wdt_feed=_wdt,
        vision_config_path=viz_cfg,
    )
    assert isinstance(proxy, VisionPort)

    try:
        proxy.start()
        assert wdt_calls >= 1
        assert proxy.is_alive() is True
        assert proxy.is_healthy() is True

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            proxy.poll_events()
            if proxy.results_gen >= 1:
                pipe = proxy.get_pipeline("main")
                if pipe is not None and pipe.camera.frame_serial >= 2:
                    break
            time.sleep(0.02)

        assert proxy.results_gen >= 1
        pipe = proxy.get_pipeline("main")
        assert pipe is not None
        assert pipe.camera.frame_serial >= 2
        res = proxy.get_results("main")
        assert "ai_inference" in res
        assert proxy.get_composed() is None
        assert proxy.set_render_enabled(False) is None
        proxy.set_display_cadence_ms(50)
        assert proxy.set_task_enabled("main", "ai_inference", False) is True

        # Expired heartbeat fails health check immediately.
        hb = proxy._result_shm.read_heartbeat_ns()
        assert hb > 0
        assert proxy.is_healthy(now_ns=hb + 5_000_000_000) is False
    finally:
        proxy.stop()

    assert proxy.is_alive() is False
    assert proxy._result_shm is None


def test_process_vision_proxy_fails_fast_when_worker_crashes_at_startup(tmp_path) -> None:
    proj_cfg = tmp_path / "bad.yaml"
    proj_cfg.write_text("platform: non_existent_platform_xyz\n", encoding="utf-8")
    viz_cfg = tmp_path / "vision.yaml"
    viz_cfg.write_text("pipelines: []\n", encoding="utf-8")

    proxy = ProcessVisionProxy(
        config_path=str(proj_cfg),
        cfg={"platform": "mock"},
        process_cfg=ProcessConfig(startup_timeout_s=10.0),
        vision_config_path=str(viz_cfg),
    )
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="Vision worker"):
        proxy.start()
    assert time.monotonic() - t0 < 5.0
    assert proxy._result_shm is None
