from __future__ import annotations

import numpy as np
import pytest

from framework.cmd_queue import Cmd
from framework.event_bus import EventBus
from framework.hal.machine import platform_supports_process
from framework.runtime import (
    ChannelRegistry,
    ChannelSpec,
    DomainSpec,
    InProcessCmdChannel,
    InProcessEventBridge,
    InProcessFrameChannel,
    InProcessSlotChannel,
    LinkSpec,
    ModuleDescriptor,
    RuntimePlan,
    TopologyError,
    build_channel_registry,
    build_runtime_plan,
    validate_topology,
)


def _sample_plan(
    *,
    links: tuple[LinkSpec, ...],
    extra_domains: dict[str, DomainSpec] | None = None,
) -> RuntimePlan:
    domains = {
        "core": DomainSpec(name="core", mode="in_process"),
        "perception": DomainSpec(
            name="perception",
            mode="thread",
            channels={
                "det_results": ChannelSpec(name="det_results", kind="slot"),
                "preview_frm": ChannelSpec(name="preview_frm", kind="frame_slot"),
                "det_cmd": ChannelSpec(name="det_cmd", kind="cmd_queue"),
                "det_events": ChannelSpec(name="det_events", kind="event_bridge", events=("PingEvent",)),
            },
        ),
    }
    if extra_domains:
        domains.update(extra_domains)
    return RuntimePlan(
        platform="mock",
        domains=domains,
        modules_by_domain={
            "core": [
                ModuleDescriptor(name="app_ctrl", entrypoint="fake:Ctrl"),
                ModuleDescriptor(name="hud_panel", entrypoint="fake:Hud"),
            ],
            "perception": [
                ModuleDescriptor(name="vision_mod", entrypoint="fake:Vision"),
            ],
        },
        raw_config={},
        links=links,
    )


def test_platform_supports_process_capability() -> None:
    assert platform_supports_process("maixcam1") is False
    assert platform_supports_process("maixcam2") is True
    assert platform_supports_process("linux") is True
    assert platform_supports_process("mock") is True


def test_channel_registry_read_write_separation_and_no_get_has() -> None:
    assert not hasattr(ChannelRegistry, "get")
    assert not hasattr(ChannelRegistry, "has")

    plan = _sample_plan(
        links=(
            LinkSpec(channel="det_results", writers=("vision_mod",), readers=("app_ctrl", "hud_panel")),
            LinkSpec(channel="preview_frm", writers=("vision_mod",), readers=("hud_panel",)),
            LinkSpec(channel="det_cmd", writers=("app_ctrl", "hud_panel"), readers=("vision_mod",)),
            LinkSpec(channel="det_events", writers=("vision_mod",)),
        )
    )
    topo = validate_topology(plan)

    bus = EventBus()
    seen_events: list[str] = []

    class PingEvent:
        pass

    bus.subscribe(PingEvent, lambda _e: seen_events.append("ping"))

    raw = {
        "det_results": InProcessSlotChannel(),
        "preview_frm": InProcessFrameChannel(),
        "det_cmd": InProcessCmdChannel(),
        "det_events": InProcessEventBridge(bus, allowlist=("PingEvent",)),
    }

    vision_reg = build_channel_registry("vision_mod", raw, topo)
    ctrl_reg = build_channel_registry("app_ctrl", raw, topo)
    hud_reg = build_channel_registry("hud_panel", raw, topo)

    seq = vision_reg.slot_writer("det_results").publish({"ok": True})
    snap = ctrl_reg.slot_reader("det_results").read(0)
    assert snap is not None and snap.seq == seq and snap.value == {"ok": True}
    assert hud_reg.slot_reader("det_results").latest().value == {"ok": True}

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    vision_reg.frame_writer("preview_frm").write_frame(frame, frame_serial=3, pixfmt=1)
    f_out = hud_reg.frame_reader("preview_frm").read_frame_with_fmt(0)
    assert f_out is not None and f_out[1] == 3 and f_out[2] == 1

    ctrl_reg.cmd_sender("det_cmd").send(Cmd("START"))
    hud_reg.cmd_sender("det_cmd").send(Cmd("PAUSE"))
    assert [c.kind for c in vision_reg.cmd_receiver("det_cmd").drain()] == ["START", "PAUSE"]

    vision_reg.event_publisher("det_events").emit(PingEvent())
    assert seen_events == ["ping"]

    with pytest.raises(PermissionError):
        vision_reg.slot_reader("det_results")
    with pytest.raises(PermissionError):
        ctrl_reg.slot_writer("det_results")
    with pytest.raises(PermissionError):
        ctrl_reg.cmd_receiver("det_cmd")
    with pytest.raises(KeyError):
        ctrl_reg.frame_reader("preview_frm")
    with pytest.raises(KeyError):
        vision_reg.slot_writer("nonexistent")


def test_topology_validation_rejects_invalid_links() -> None:
    with pytest.raises(TopologyError, match="Orphan channel"):
        validate_topology(_sample_plan(links=()))

    with pytest.raises(TopologyError, match="does not accept readers"):
        validate_topology(
            _sample_plan(
                links=(
                    LinkSpec(channel="det_results", writers=("vision_mod",)),
                    LinkSpec(channel="preview_frm", writers=("vision_mod",)),
                    LinkSpec(channel="det_cmd", writers=("app_ctrl",), readers=("vision_mod",)),
                    LinkSpec(channel="det_events", writers=("vision_mod",), readers=("app_ctrl",)),
                )
            )
        )

    with pytest.raises(TopologyError, match="unknown channel"):
        validate_topology(_sample_plan(links=(LinkSpec(channel="missing", writers=("vision_mod",)),)))

    with pytest.raises(TopologyError, match="unknown writer"):
        validate_topology(_sample_plan(links=(LinkSpec(channel="det_results", writers=("ghost",)),)))

    with pytest.raises(TopologyError, match="unknown reader"):
        validate_topology(
            _sample_plan(links=(LinkSpec(channel="det_results", writers=("vision_mod",), readers=("ghost",)),))
        )

    with pytest.raises(TopologyError, match="cannot both read and write"):
        validate_topology(
            _sample_plan(links=(LinkSpec(channel="det_results", writers=("vision_mod",), readers=("vision_mod",)),))
        )

    with pytest.raises(TopologyError, match="requires exactly 1 writer"):
        validate_topology(
            _sample_plan(links=(LinkSpec(channel="det_results", writers=("vision_mod", "app_ctrl")),))
        )

    with pytest.raises(TopologyError, match="requires exactly 1 reader"):
        validate_topology(
            _sample_plan(
                links=(LinkSpec(channel="det_cmd", writers=("app_ctrl",), readers=("vision_mod", "hud_panel")),)
            )
        )

    with pytest.raises(TopologyError, match="Duplicate channel"):
        validate_topology(
            _sample_plan(
                links=(),
                extra_domains={
                    "dup": DomainSpec(
                        name="dup",
                        mode="thread",
                        channels={"det_results": ChannelSpec(name="det_results", kind="slot")},
                    )
                },
            )
        )


def test_build_runtime_plan_parses_declarative_links() -> None:
    plan = build_runtime_plan({
        "platform": "mock",
        "domains": {
            "core": {"mode": "in_process", "resources": ["battery"]},
            "perception": {
                "mode": "thread",
                "resources": ["cameras", "ai", "canvas"],
                "channels": {
                    "det_results": {"kind": "slot", "codec": "json"},
                    "det_cmd": {"kind": "cmd_queue", "maxlen": 16},
                },
            },
        },
        "modules": [
            {"id": "zw_battery_module", "domain": "core"},
            {"id": "zw_opencv_module", "domain": "perception"},
        ],
        "links": [
            {"channel": "det_results", "writers": "zw_opencv_module", "readers": ["core", "zw_battery_module"]},
            {"channel": "det_cmd", "writers": "core", "readers": "zw_opencv_module"},
        ],
    })
    assert len(plan.links) == 2
    assert plan.links[0].writers == ("zw_opencv_module",)
    assert plan.links[0].readers == ("core", "zw_battery_module")
