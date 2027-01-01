"""End-to-end tests for RuntimePlan, DomainSupervisor, and domain_worker_main."""

from __future__ import annotations

import time

import pytest

from modules.zw_desktop_panel import build_panel_tick
from framework.cmd_queue import Cmd
from framework.event_bus import EventBus
from framework.runtime import (
    DomainSupervisor,
    ResourceConflictError,
    build_runtime_plan,
)
from modules.zw_opencv_module.ipc_codec import DetectionCodec


def _write_configs(tmp_path, *, domain_mode: str = "process", display_remote: bool = False):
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
        "display_enabled: false\n"
        "cameras:\n"
        "  - camera_id: main\n"
        "    source: 0\n"
        "    width: 320\n"
        "    height: 240\n"
        "domains:\n"
        "  core:\n"
        "    mode: in_process\n"
        "    cores: [0]\n"
        "    resources: ['uart', 'battery', 'watchdog', 'sysinfo', 'exit_check']\n"
        "  perception:\n"
        f"    mode: {domain_mode}\n"
        "    cores: [0]\n"
        "    critical: true\n"
        "    startup_timeout_s: 10.0\n"
        "    heartbeat_timeout_s: 2.0\n"
        "    runtime:\n"
        "      opencv_threads: 1\n"
        "    resources: ['cameras', 'ai', 'canvas']\n"
        "    channels:\n"
        "      det_results:\n"
        "        kind: slot\n"
        "        codec: json\n"
        "        bytes: 4096\n"
        + (
            "      preview_frm:\n"
            "        kind: frame_slot\n"
            "        max_bytes: 327680\n"
            if display_remote
            else ""
        )
        + "      det_cmd:\n"
        "        kind: cmd_queue\n"
        "        maxlen: 64\n"
        "      det_events:\n"
        "        kind: event_bridge\n"
        "modules:\n"
        "  - id: zw_battery_module\n"
        "    domain: core\n"
        "  - id: zw_opencv_module\n"
        "    domain: perception\n"
        "links:\n"
        "  - channel: det_results\n"
        "    writers: zw_opencv_module\n"
        "    readers: core\n"
        + (
            "  - channel: preview_frm\n"
            "    writers: zw_opencv_module\n"
            "    readers: core\n"
            if display_remote
            else ""
        )
        + "  - channel: det_cmd\n"
        "    writers: core\n"
        "    readers: zw_opencv_module\n"
        "  - channel: det_events\n"
        "    writers: zw_opencv_module\n",
        encoding="utf-8",
    )
    import yaml

    cfg = yaml.safe_load(proj_cfg.read_text(encoding="utf-8"))
    plan = build_runtime_plan(cfg, display_remote=display_remote)
    return str(proj_cfg), plan


def test_build_runtime_plan_legacy_migration_and_validation() -> None:
    legacy_thread = build_runtime_plan({"platform": "mock", "runtime_mode": "thread"})
    assert list(legacy_thread.domains.keys()) == ["core"]
    assert [d.name for d in legacy_thread.modules_by_domain["core"]] == [
        "zw_opencv_module",
        "zw_battery_module",
    ]

    legacy_proc = build_runtime_plan(
        {"platform": "mock", "runtime_mode": "process"},
        display_remote=True,
    )
    assert set(legacy_proc.domains.keys()) == {"core", "vision"}
    assert legacy_proc.domains["vision"].mode == "process"
    assert "display" in legacy_proc.domains["core"].resources

    with pytest.raises(ValueError, match="maixcam1"):
        build_runtime_plan({
            "platform": "maixcam1",
            "domains": {"core": {"mode": "in_process"}, "p": {"mode": "process"}},
        })

    with pytest.raises(ResourceConflictError, match="Exclusive HAL resource 'cameras'"):
        build_runtime_plan({
            "platform": "mock",
            "domains": {
                "core": {"mode": "in_process", "resources": ["cameras"]},
                "p": {"mode": "thread", "resources": ["cameras"]},
            },
        })

    with pytest.raises(ResourceConflictError, match="requires HAL resource"):
        build_runtime_plan({
            "platform": "mock",
            "domains": {
                "core": {"mode": "in_process", "resources": ["uart"]},
            },
            "modules": [{"id": "zw_opencv_module", "domain": "core"}],
        })


def test_domain_supervisor_runs_process_domain_and_panel_feed(tmp_path) -> None:
    proj_cfg, plan = _write_configs(tmp_path, domain_mode="process", display_remote=True)
    wdt_calls = 0

    def _wdt():
        nonlocal wdt_calls
        wdt_calls += 1

    bus = EventBus()
    sup = DomainSupervisor(plan, config_path=proj_cfg, event_bus=bus, wdt_feed=_wdt)

    try:
        sup.start_all()
        assert wdt_calls >= 1
        assert sup.all_healthy() is True

        core_reg = sup.registry_for("core")
        assert "det_results" in core_reg
        with pytest.raises(PermissionError):
            core_reg.slot_writer("det_results")
        ch = core_reg.slot_reader("det_results")
        ch.bind_codec(DetectionCodec())

        latest_snap = None
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            sup.poll()
            snap = ch.read(0 if latest_snap is None else latest_snap.seq)
            if snap is not None:
                latest_snap = snap
                if snap.value.frame_serial >= 2:
                    break
            time.sleep(0.02)

        assert latest_snap is not None
        assert latest_snap.value.frame_serial >= 2
        assert core_reg.cmd_sender("det_cmd").send(
            Cmd("DISABLE_TASK", {"pipeline_id": "cam_main", "task_name": "ai_inference"}),
            replace=True,
        )

        # Panel feed consumes det_results + preview_frm uniformly.
        compose_calls = 0

        class _FakePanel:
            size = (320, 240)
            exit_requested = False

            def needs_compose(self, _key):
                return True

            def compose(self, _frame, _hits, _state, state_key=None):
                nonlocal compose_calls
                compose_calls += 1

            def present(self):
                pass

            def pump(self):
                pass

        class _EmptyMgr:
            modules = {}

        class _DummyMachine:
            camera_hub = None
            ai = None
            display = None

        tick = build_panel_tick(_DummyMachine(), plan.raw_config, panel=_FakePanel(), channels=core_reg)
        tick()
        assert compose_calls == 1

        hb = sup._processes["perception"]._hb_shm.read_heartbeat_ns()
        assert hb > 0
        assert sup.all_healthy(now_ns=hb + 5_000_000_000) is False
    finally:
        sup.stop_all()

    assert sup.core_channels == {}


def test_domain_supervisor_runs_thread_domain(tmp_path) -> None:
    proj_cfg, plan = _write_configs(tmp_path, domain_mode="thread", display_remote=False)
    sup = DomainSupervisor(plan, config_path=proj_cfg)
    try:
        sup.start_all()
        assert sup.all_healthy() is True
        ch = sup.registry_for("core").slot_reader("det_results")
        deadline = time.monotonic() + 3.0
        snap = None
        while time.monotonic() < deadline:
            sup.poll()
            cur = ch.read(0 if snap is None else snap.seq)
            if cur is not None:
                snap = cur
                if cur.value.frame_serial >= 1:
                    break
            time.sleep(0.02)
        assert snap is not None
        assert snap.value.frame_serial >= 1
    finally:
        sup.stop_all()


def test_domain_supervisor_fails_fast_when_worker_crashes_at_startup(tmp_path) -> None:
    proj_cfg = tmp_path / "bad.yaml"
    proj_cfg.write_text("platform: non_existent_platform_xyz\n", encoding="utf-8")
    plan = build_runtime_plan({
        "platform": "non_existent_platform_xyz",
        "domains": {
            "core": {"mode": "in_process"},
            "perception": {
                "mode": "process",
                "critical": True,
                "startup_timeout_s": 10.0,
            },
        },
    })
    sup = DomainSupervisor(plan, config_path=str(proj_cfg))
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="Domain 'perception'"):
        sup.start_all()
    assert time.monotonic() - t0 < 5.0
