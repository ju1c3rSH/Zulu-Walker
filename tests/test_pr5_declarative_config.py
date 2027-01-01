from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from framework.runtime import (
    ModuleDescriptor,
    ResourceConflictError,
    TopologyError,
    build_runtime_plan,
)
from framework.runtime.loader import instantiate_module


@pytest.mark.parametrize(
    "rel_path,expected_domains",
    [
        ("project_config.yaml", {"core", "vision"}),
        ("configs/project_config.desktop.yaml", {"core", "vision"}),
        ("configs/project_config.maixcam1.yaml", {"core"}),
    ],
)
def test_real_project_configs_build_clean_runtime_plans(rel_path: str, expected_domains: set[str]) -> None:
    cfg = yaml.safe_load(Path(rel_path).read_text(encoding="utf-8"))
    plan = build_runtime_plan(cfg)
    assert set(plan.domains.keys()) == expected_domains


def test_desktop_config_computes_preview_frame_size_from_camera() -> None:
    cfg = yaml.safe_load(Path("configs/project_config.desktop.yaml").read_text(encoding="utf-8"))
    plan = build_runtime_plan(cfg)
    preview = plan.domains["vision"].channels["preview_frm"]
    assert preview.size_from_camera == "main"
    assert preview.max_bytes == 640 * 480 * 3


def test_size_from_camera_rejects_ambiguous_or_missing_camera() -> None:
    with pytest.raises(ValueError, match="not both"):
        build_runtime_plan({
            "platform": "mock",
            "cameras": [{"camera_id": "main", "width": 320, "height": 240}],
            "domains": {
                "core": {
                    "mode": "in_process",
                    "channels": {
                        "frm": {"kind": "frame_slot", "max_bytes": 10000, "size_from_camera": "main"}
                    },
                }
            },
        })

    with pytest.raises(ValueError, match="not found"):
        build_runtime_plan({
            "platform": "mock",
            "cameras": [{"camera_id": "other", "width": 320, "height": 240}],
            "domains": {
                "core": {
                    "mode": "in_process",
                    "channels": {
                        "frm": {"kind": "frame_slot", "size_from_camera": "main"}
                    },
                }
            },
        })


def test_custom_resources_exclusive_and_shared_validation() -> None:
    plan = build_runtime_plan({
        "platform": "mock",
        "custom_resources": {"exclusive": ["lidar"], "shared": ["telemetry_bus"]},
        "domains": {
            "core": {"mode": "in_process", "resources": ["telemetry_bus"]},
            "nav": {"mode": "thread", "resources": ["lidar", "telemetry_bus"]},
        },
    })
    assert "lidar" in plan.domains["nav"].resources

    with pytest.raises(ResourceConflictError, match="lidar"):
        build_runtime_plan({
            "platform": "mock",
            "custom_resources": {"exclusive": ["lidar"]},
            "domains": {
                "core": {"mode": "in_process", "resources": ["lidar"]},
                "nav": {"mode": "thread", "resources": ["lidar"]},
            },
        })


def test_prestart_codec_validation_rejects_bad_codec() -> None:
    with pytest.raises(TopologyError, match="invalid codec"):
        build_runtime_plan({
            "platform": "mock",
            "domains": {
                "core": {
                    "mode": "in_process",
                    "channels": {
                        "s": {"kind": "slot", "codec": "nonexistent.pkg:BadCodec"}
                    },
                }
            },
            "modules": [{"id": "zw_battery_module", "domain": "core"}],
            "links": [{"channel": "s", "writers": "zw_battery_module", "readers": "core"}],
        })


def test_instantiate_module_rejects_legacy_entrypoint_and_non_runtime_module() -> None:
    with pytest.raises(ValueError, match="module.path:ClassName"):
        instantiate_module(ModuleDescriptor(name="bad", entrypoint="modules.zw_battery_module"))

    with pytest.raises(TypeError, match="RuntimeModule"):
        instantiate_module(ModuleDescriptor(name="not_mod", entrypoint="framework.event_bus:EventBus"))


def test_prestart_codec_validation_rejects_non_codec_object() -> None:
    with pytest.raises(TopologyError, match="encode\(\) and decode\(\)"):
        build_runtime_plan({
            "platform": "mock",
            "domains": {
                "core": {
                    "mode": "in_process",
                    "channels": {
                        "s": {"kind": "slot", "codec": "framework.event_bus:EventBus"}
                    },
                }
            },
            "modules": [{"id": "zw_battery_module", "domain": "core"}],
            "links": [{"channel": "s", "writers": "zw_battery_module", "readers": "core"}],
        })


def test_size_from_camera_rejects_zero_channels_and_non_frame_slot() -> None:
    with pytest.raises(ValueError, match="invalid dimensions"):
        build_runtime_plan({
            "platform": "mock",
            "cameras": [{"camera_id": "main", "width": 320, "height": 240, "channels": 0}],
            "domains": {
                "core": {
                    "mode": "in_process",
                    "channels": {"frm": {"kind": "frame_slot", "size_from_camera": "main"}},
                }
            },
        })

    with pytest.raises(ValueError, match="only valid for frame_slot"):
        build_runtime_plan({
            "platform": "mock",
            "cameras": [{"camera_id": "main", "width": 320, "height": 240}],
            "domains": {
                "core": {
                    "mode": "in_process",
                    "channels": {"s": {"kind": "slot", "size_from_camera": "main"}},
                }
            },
        })
