"""Tests for HAL resource ownership validation and Machine.create_for_domain."""

from __future__ import annotations

import pytest

from framework.hal.camera_hub import CameraHub
from framework.hal.machine import Machine
from framework.runtime import (
    ModuleDescriptor,
    ResourceConflictError,
    validate_domain_resources,
    validate_module_resources,
    validate_resource_names,
)


def _reset_hub() -> None:
    if CameraHub._instance is not None:
        CameraHub._instance.release_all()
    CameraHub._instance = None
    CameraHub._platform_module = None


def test_validate_resource_names_and_domain_conflicts() -> None:
    assert validate_resource_names(["cameras", "cameras", "ai"]) == ("cameras", "ai")
    with pytest.raises(ValueError, match="Unknown HAL resource"):
        validate_resource_names(["lidar"])

    validate_domain_resources({
        "core": ("uart", "battery", "sysinfo", "exit_check"),
        "perception": ("cameras", "ai", "canvas", "display", "sysinfo", "exit_check"),
    })

    with pytest.raises(ResourceConflictError, match="Exclusive HAL resource 'cameras'"):
        validate_domain_resources({
            "core": ("uart", "cameras"),
            "perception": ("cameras", "ai"),
        })


def test_validate_module_resources_enforces_hal_requires() -> None:
    desc = ModuleDescriptor(
        name="zw_opencv_module",
        entrypoint="modules.zw_opencv_module.module:PerceptionModule",
        hal_requires=("cameras",),
        hal_optional=("ai", "canvas", "display"),
    )
    validate_module_resources(desc, "perception", ("cameras",))

    with pytest.raises(ResourceConflictError, match="requires HAL resource"):
        validate_module_resources(desc, "core", ("uart", "battery"))


def test_machine_create_for_domain_splits_canvas_and_display(tmp_path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "platform: mock\n"
        "display_enabled: true\n"
        "cameras:\n"
        "  - camera_id: main\n"
        "    source: 0\n",
        encoding="utf-8",
    )

    _reset_hub()
    try:
        m_cam_only = Machine.create_for_domain(str(cfg), resources=("cameras",))
        assert m_cam_only.camera_hub.list_ids() == ["main"]
        assert m_cam_only.display is None
        assert m_cam_only.uart is None
        assert m_cam_only.battery is None
        m_cam_only.close()
    finally:
        _reset_hub()

    try:
        m_disp = Machine.create_for_domain(str(cfg), resources=("display", "uart", "sysinfo"))
        assert m_disp.camera_hub.list_ids() == []
        assert m_disp.display is not None
        assert m_disp.uart is not None
        m_disp.close()
    finally:
        _reset_hub()
