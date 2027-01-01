from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from apps.example_tracker.logic import compute_tracking_error
from framework.runtime import (
    ChannelRegistry,
    DomainContext,
    DomainRunner,
    DomainSupervisor,
    build_runtime_plan,
    discover_module_descriptor,
)
from modules.zw_opencv_module.ipc_codec import DetectionPayload


@dataclass(frozen=True)
class _FakeDet:
    x: float
    y: float
    w: float
    h: float
    score: float


def test_compute_tracking_error_pure_logic() -> None:
    assert compute_tracking_error([], 320, 240) is None
    err = compute_tracking_error(
        [_FakeDet(x=140, y=100, w=40, h=40, score=0.9), _FakeDet(x=0, y=0, w=10, h=10, score=0.2)],
        320,
        240,
    )
    assert err == {"dx": 0.0, "dy": 0.0, "score": 0.9}

    right_err = compute_tracking_error([_FakeDet(x=240, y=100, w=80, h=40, score=0.8)], 320, 240)
    assert right_err is not None
    assert right_err["dx"] == pytest.approx(0.75)

    with pytest.raises(ValueError, match="Invalid frame dimensions"):
        compute_tracking_error([], 0, 240)


def test_discover_module_descriptor_finds_apps_package() -> None:
    desc = discover_module_descriptor("example_tracker")
    assert desc.name == "example_tracker"
    assert desc.entrypoint == "apps.example_tracker.module:TrackerModule"


def test_example_tracker_end_to_end_with_channel_registry() -> None:
    cfg = yaml.safe_load(Path("apps/example_tracker/app_config.yaml").read_text(encoding="utf-8"))
    plan = build_runtime_plan(cfg)
    assert "example_tracker" in [d.name for d in plan.modules_by_domain["core"]]

    sup = DomainSupervisor(plan)
    try:
        tracker_reg = sup.registry_for("example_tracker")
        core_reg = sup.registry_for("core")
        vision_reg = sup.registry_for("zw_opencv_module")

        with pytest.raises(PermissionError):
            tracker_reg.slot_writer("det_results")
        with pytest.raises(PermissionError):
            core_reg.slot_writer("track_cmd")

        core_descs = [d for d in plan.modules_by_domain["core"] if d.name == "example_tracker"]
        runner = DomainRunner(plan.domains["core"], core_descs)
        runner.setup(
            DomainContext(domain_name="core", machine=object(), config=cfg),
            channel_resolver=sup.registry_for,
        )
        runner.start()

        vision_reg.slot_writer("det_results").publish(
            DetectionPayload(
                frame_serial=1,
                fps=30.0,
                ai_ok=True,
                success=True,
                fresh=True,
                detections=(_FakeDet(x=240, y=100, w=80, h=40, score=0.95),),
            )
        )
        assert runner.step_once() is True
        snap = core_reg.slot_reader("track_cmd").read()
        assert snap is not None
        assert snap.value["dx"] == pytest.approx(0.75)
        assert snap.value["score"] == pytest.approx(0.95)
        runner.stop()
    finally:
        sup.stop_all()


def test_tracker_supports_json_dict_payloads_for_process_mode() -> None:
    from apps.example_tracker.module import TrackerModule
    from framework.runtime.channels import InProcessSlotChannel

    det_ch = InProcessSlotChannel()
    cmd_ch = InProcessSlotChannel()
    mod = TrackerModule()
    mod.setup(
        DomainContext(
            domain_name="core",
            machine=object(),
            config={"cameras": [{"camera_id": "main", "width": 320, "height": 240}]},
            channels=ChannelRegistry(slot_readers={"det_results": det_ch}, slot_writers={"track_cmd": cmd_ch}),
        )
    )
    mod.start()
    det_ch.publish({"detections": [{"x": 240, "y": 100, "w": 80, "h": 40, "score": 0.88}]})
    assert mod.step() is True
    snap = cmd_ch.read()
    assert snap is not None
    assert snap.value["dx"] == pytest.approx(0.75)
    assert snap.value["score"] == pytest.approx(0.88)


def test_discover_module_descriptor_rejects_modules_apps_collision(tmp_path, monkeypatch) -> None:
    mod_dir = tmp_path / "modules" / "dup_mod"
    app_dir = tmp_path / "apps" / "dup_mod"
    mod_dir.mkdir(parents=True)
    app_dir.mkdir(parents=True)
    (mod_dir / "module.yaml").write_text("name: dup_mod\nentrypoint: a:B\n", encoding="utf-8")
    (app_dir / "module.yaml").write_text("name: dup_mod\nentrypoint: c:D\n", encoding="utf-8")
    monkeypatch.setattr("framework.runtime.loader._DEFAULT_MODULES_DIR", tmp_path / "modules")
    monkeypatch.setattr("framework.runtime.loader._DEFAULT_APPS_DIR", tmp_path / "apps")
    with pytest.raises(ValueError, match="Ambiguous module"):
        discover_module_descriptor("dup_mod")
