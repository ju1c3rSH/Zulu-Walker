"""Tests for runtime_mode config resolution, Machine role assembly, and lazy numpy."""

from __future__ import annotations

import subprocess
import sys

import pytest

from framework.hal.camera_hub import CameraHub
from framework.hal.machine import (
    Machine,
    parse_process_config,
    resolve_runtime_mode,
)


def _reset_hub():
    if CameraHub._instance is not None:
        CameraHub._instance.release_all()
    CameraHub._instance = None
    CameraHub._platform_module = None


def test_resolve_runtime_mode_defaults_and_auto() -> None:
    assert resolve_runtime_mode({}) == "thread"
    assert resolve_runtime_mode({"runtime_mode": None}) == "thread"
    assert resolve_runtime_mode({"runtime_mode": "thread", "platform": "maixcam2"}) == "thread"
    assert resolve_runtime_mode({"runtime_mode": "process", "platform": "maixcam2"}) == "process"
    assert resolve_runtime_mode({"runtime_mode": "auto", "platform": "maixcam1"}) == "thread"
    assert resolve_runtime_mode({"runtime_mode": "auto", "platform": "maixcam2"}) == "process"
    assert resolve_runtime_mode({"runtime_mode": "auto", "platform": "linux"}) == "process"


def test_resolve_runtime_mode_rejects_invalid_and_maixcam1_process() -> None:
    with pytest.raises(ValueError, match="Invalid runtime_mode"):
        resolve_runtime_mode({"runtime_mode": "multiprocess"})
    with pytest.raises(ValueError, match="maixcam1"):
        resolve_runtime_mode({"runtime_mode": "process", "platform": "maixcam1"})


def test_parse_process_config() -> None:
    d = parse_process_config({})
    assert d.heartbeat_timeout_s == 3.0
    assert d.startup_timeout_s == 15.0
    assert d.control_affinity == (0,)
    assert d.vision_affinity == (1,)

    custom = parse_process_config({
        "process": {
            "heartbeat_timeout_s": 4.5,
            "startup_timeout_s": 20.0,
            "control_affinity": [0],
            "vision_affinity": [1, 2],
        }
    })
    assert custom.heartbeat_timeout_s == 4.5
    assert custom.startup_timeout_s == 20.0
    assert custom.control_affinity == (0,)
    assert custom.vision_affinity == (1, 2)

    with pytest.raises(ValueError):
        parse_process_config({"process": {"heartbeat_timeout_s": 0}})
    with pytest.raises(ValueError):
        parse_process_config({"process": "bad"})


def test_machine_create_role_control_and_vision(tmp_path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "platform: mock\n"
        "runtime_mode: process\n"
        "display_enabled: true\n"
        "cameras:\n"
        "  - camera_id: main\n"
        "    source: 0\n",
        encoding="utf-8",
    )

    _reset_hub()
    try:
        ctrl = Machine.create(str(cfg), role="control")
        assert ctrl.camera_hub.list_ids() == []
        assert ctrl.ai is None
        assert ctrl.display is None
        assert ctrl.canvas_factory is None
        ctrl.close()
    finally:
        _reset_hub()

    try:
        viz = Machine.create(str(cfg), role="vision")
        assert viz.camera_hub.list_ids() == ["main"]
        assert viz.uart is None
        assert viz.battery is None
        assert viz.sys_info is None
        assert viz.exit_check is None
        viz.close()
    finally:
        _reset_hub()

    with pytest.raises(ValueError, match="Invalid Machine role"):
        Machine.create(str(cfg), role="bad")


def test_control_role_does_not_import_numpy(tmp_path) -> None:
    cfg = tmp_path / "linux_ctrl.yaml"
    cfg.write_text(
        "platform: linux\n"
        "runtime_mode: process\n"
        "display_enabled: false\n",
        encoding="utf-8",
    )
    code = (
        "import sys\n"
        "from framework.hal.machine import Machine\n"
        f"m = Machine.create({str(cfg)!r}, role='control')\n"
        "m.close()\n"
        "assert 'numpy' not in sys.modules, 'numpy leaked into control role'\n"
        "assert 'cv2' not in sys.modules, 'cv2 leaked into control role'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
