from __future__ import annotations

import multiprocessing
import time
from typing import Any

import pytest

from framework.cmd_queue import Cmd, CmdQueue
from framework.event_bus import EventBus
from framework.ipc.pipe_channels import MultiPipeCmdReceiver, PipeCmdSender
from framework.runtime import (
    ChannelRegistry,
    DomainContext,
    DomainExitedEvent,
    DomainRunner,
    DomainSpec,
    DomainSupervisor,
    ModuleDescriptor,
    build_runtime_plan,
)
from framework.runtime.channels import InProcessSlotChannel
from modules.zw_desktop_panel.module import ChannelPanelFeed
from modules.zw_opencv_module.ipc_codec import DetectionPayload


def test_multi_pipe_cmd_receiver_aggregates_multiple_writers() -> None:
    ctx = multiprocessing.get_context("spawn")
    r1, w1 = ctx.Pipe(duplex=False)
    r2, w2 = ctx.Pipe(duplex=False)
    s1 = PipeCmdSender(w1)
    s2 = PipeCmdSender(w2)
    rx = MultiPipeCmdReceiver([r1, r2])
    try:
        s1.send(Cmd("A", {"from": 1}))
        s2.send(Cmd("B", {"from": 2}))
        q = CmdQueue(maxlen=16)
        assert rx.drain_into(q) == 2
        drained = q.drain()
        assert [(c.kind, c.payload) for c in drained] == [
            ("A", {"from": 1}),
            ("B", {"from": 2}),
        ]
    finally:
        s1.close()
        s2.close()
        rx.close()

    with pytest.raises(ValueError, match="at least one"):
        MultiPipeCmdReceiver([])


def test_domain_runner_interval_s_and_tick_hz(monkeypatch) -> None:
    counts = {"fast": 0, "slow": 0}

    class _CounterMod:
        def __init__(self, key: str) -> None:
            self._key = key

        def setup(self, ctx: DomainContext) -> None:
            pass

        def start(self) -> None:
            pass

        def step(self) -> bool:
            counts[self._key] += 1
            return False

        def stop(self) -> None:
            pass

    monkeypatch.setattr(
        "framework.runtime.runner.instantiate_module",
        lambda desc: _CounterMod(desc.name),
    )

    descs = [
        ModuleDescriptor(name="fast", entrypoint="x:F"),
        ModuleDescriptor(name="slow", entrypoint="x:S", interval_s=1.0),
    ]
    runner = DomainRunner(DomainSpec(name="core", mode="in_process", tick_hz=200.0), descs)
    runner.setup(DomainContext(domain_name="core", machine=object()))
    runner.start()

    runner.step_once(now=10.0)
    runner.step_once(now=10.2)
    runner.step_once(now=10.9)
    runner.step_once(now=11.0)
    assert counts == {"fast": 4, "slow": 2}

    ticks = 0

    def _stop() -> bool:
        nonlocal ticks
        ticks += 1
        return ticks > 3

    runner.run_loop(should_stop=_stop)
    assert counts["fast"] >= 7
    runner.stop()


def test_config_rejects_invalid_tick_hz_restart_policy_and_interval() -> None:
    with pytest.raises(ValueError, match="tick_hz"):
        build_runtime_plan({
            "platform": "mock",
            "domains": {"core": {"mode": "in_process", "tick_hz": 0}},
        })
    with pytest.raises(ValueError, match="restart_policy"):
        build_runtime_plan({
            "platform": "mock",
            "domains": {"core": {"mode": "in_process", "restart_policy": "always"}},
        })
    with pytest.raises(ValueError, match="interval_s"):
        build_runtime_plan({
            "platform": "mock",
            "domains": {"core": {"mode": "in_process", "resources": ["battery"]}},
            "modules": [{"id": "zw_battery_module", "domain": "core", "interval_s": -1}],
        })


def test_supervisor_fault_semantics_for_critical_and_non_critical() -> None:
    plan = build_runtime_plan({
        "platform": "mock",
        "domains": {
            "core": {"mode": "in_process"},
            "aux": {"mode": "thread", "critical": False, "restart_policy": "never"},
            "crit": {"mode": "thread", "critical": True},
        },
    })
    bus = EventBus()
    exited: list[DomainExitedEvent] = []
    bus.subscribe(DomainExitedEvent, exited.append)

    sup = DomainSupervisor(plan, event_bus=bus)
    sup._handle_domain_fault("aux", plan.domains["aux"], "simulated crash")
    assert sup.fatal_error is None
    assert len(exited) == 1
    assert exited[0] == DomainExitedEvent(domain="aux", critical=False, reason="simulated crash")

    sup._handle_domain_fault("crit", plan.domains["crit"], "heartbeat timeout")
    assert sup.fatal_error is not None
    assert "crit" in sup.fatal_error


def test_channel_panel_feed_merges_det_meta_channel() -> None:
    results_raw = InProcessSlotChannel()
    meta_raw = InProcessSlotChannel()
    reg = ChannelRegistry(
        slot_readers={"det_results": results_raw, "det_meta": meta_raw}
    )
    meta_raw.publish({"labels": ["ball"], "engine_id": "ncnn", "active_model": "yolo11n", "pipeline_id": "main"})
    results_raw.publish(
        DetectionPayload(frame_serial=5, fps=30.0, ai_ok=True, success=True, fresh=True, extra={})
    )

    class _Machine:
        camera_hub = None
        ai = None

    feed = ChannelPanelFeed(
        reg.slot_reader("det_results"),
        None,
        _Machine(),
        {},
        meta_ch=reg.slot_reader("det_meta"),
    )
    feed.refresh()
    _frame, _hits, state = feed.content()
    assert state.fps == 30.0
    assert state.link_ok is True
    assert "ncnn" in state.line2
    assert "yolo11n" in state.line2


def test_supervisor_poll_ignores_unstarted_domains_and_proxy_rebinds() -> None:
    from framework.runtime.supervisor import _ChannelProxy

    plan = build_runtime_plan({
        "platform": "mock",
        "domains": {
            "core": {"mode": "in_process"},
            "crit": {"mode": "thread", "critical": True},
        },
    })
    sup = DomainSupervisor(plan)
    sup.poll()
    assert sup.fatal_error is None

    ch1 = InProcessSlotChannel()
    ch2 = InProcessSlotChannel()
    proxy = _ChannelProxy(ch1)
    reg = ChannelRegistry(slot_readers={"s": proxy})
    reader = reg.slot_reader("s")
    ch1.publish({"v": 1})
    assert reader.read().value == {"v": 1}
    proxy.rebind(ch2)
    ch2.publish({"v": 2})
    assert reader.read().value == {"v": 2}


def test_domain_runner_rejects_non_positive_tick_hz() -> None:
    runner = DomainRunner(DomainSpec(name="core", mode="in_process"), [])
    with pytest.raises(ValueError, match="tick_hz"):
        runner.run_loop(should_stop=lambda: True, tick_hz=0.0)


def test_channel_panel_feed_fingerprint_tracks_det_meta_updates() -> None:
    results_raw = InProcessSlotChannel()
    meta_raw = InProcessSlotChannel()
    reg = ChannelRegistry(
        slot_readers={"det_results": results_raw, "det_meta": meta_raw}
    )

    class _Machine:
        camera_hub = None
        ai = None

    feed = ChannelPanelFeed(
        reg.slot_reader("det_results"),
        None,
        _Machine(),
        {},
        meta_ch=reg.slot_reader("det_meta"),
    )
    fp1 = feed.fingerprint()
    meta_raw.publish({"active_model": "yolo11s", "engine_id": "ncnn", "labels": ["ball"]})
    fp2 = feed.fingerprint()
    assert fp2 != fp1
