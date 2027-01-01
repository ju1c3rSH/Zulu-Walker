from __future__ import annotations

import importlib.metadata
import sys
from types import SimpleNamespace

import pytest

from framework.runtime import (
    DomainContext,
    DomainRunner,
    DomainSpec,
    ModuleDescriptor,
    RuntimeModule,
    discover_module_descriptor,
    filter_by_platform,
    instantiate_module,
    sort_by_depends_on,
)


def test_discover_and_filter_never_imports_skipped_module(tmp_path) -> None:
    mod_dir = tmp_path / "forbidden_mod"
    mod_dir.mkdir()
    (mod_dir / "module.yaml").write_text(
        "name: forbidden_mod\n"
        "entrypoint: 'forbidden_pkg.boom:BoomModule'\n"
        "platforms: ['maixcam2']\n"
        "hal_requires: ['cameras']\n",
        encoding="utf-8",
    )
    (mod_dir / "__init__.py").write_text("raise RuntimeError('must not import')\n", encoding="utf-8")

    desc = discover_module_descriptor("forbidden_mod", modules_dir=tmp_path)
    assert desc.name == "forbidden_mod"
    assert desc.platforms == ("maixcam2",)
    assert desc.hal_requires == ("cameras",)
    assert filter_by_platform([desc], "linux") == []
    assert filter_by_platform([desc], "maixcam2") == [desc]


def test_discover_inline_entrypoint_and_entry_points_fallback(monkeypatch, tmp_path) -> None:
    inline = discover_module_descriptor(
        "my_lidar",
        entrypoint="my_pkg.lidar:LidarModule",
        modules_dir=tmp_path,
    )
    assert inline.name == "my_lidar"
    assert inline.entrypoint == "my_pkg.lidar:LidarModule"

    fake_ep = importlib.metadata.EntryPoint(
        name="ext_mod",
        value="ext_pkg.mod:ExtModule",
        group="zulu.modules",
    )
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group=None: [fake_ep] if group == "zulu.modules" else [],
    )
    found = discover_module_descriptor("ext_mod", modules_dir=tmp_path)
    assert found.entrypoint == "ext_pkg.mod:ExtModule"


def test_sort_by_depends_on_orders_and_detects_cycles() -> None:
    a = ModuleDescriptor(name="a", entrypoint="x:A", depends_on=("b",))
    b = ModuleDescriptor(name="b", entrypoint="x:B", depends_on=())
    c = ModuleDescriptor(name="c", entrypoint="x:C", depends_on=("a",))
    ordered = sort_by_depends_on([c, a, b])
    assert [d.name for d in ordered] == ["b", "a", "c"]

    cyc1 = ModuleDescriptor(name="m1", entrypoint="x:M1", depends_on=("m2",))
    cyc2 = ModuleDescriptor(name="m2", entrypoint="x:M2", depends_on=("m1",))
    with pytest.raises(ValueError, match="Cyclic depends_on"):
        sort_by_depends_on([cyc1, cyc2])

    missing = ModuleDescriptor(name="m3", entrypoint="x:M3", depends_on=("nope",))
    with pytest.raises(ValueError, match="not in the same domain"):
        sort_by_depends_on([missing])


def test_domain_runner_lifecycle_and_platform_skip() -> None:
    sys.modules.pop("modules.zw_wifi_stream", None)
    sys.modules.pop("modules.zw_wifi_stream.streamer", None)

    bat_desc = discover_module_descriptor("zw_battery_module")
    wifi_desc = discover_module_descriptor("zw_wifi_stream")
    mod = instantiate_module(bat_desc)
    assert isinstance(mod, RuntimeModule)

    spec = DomainSpec(name="core", mode="in_process")
    runner = DomainRunner(spec, [bat_desc, wifi_desc])
    machine = SimpleNamespace(platform="linux", battery=None, close=lambda: None)
    runner.setup(DomainContext(domain_name="core", machine=machine))
    runner.start()

    assert "zw_battery_module" in runner.modules
    assert "zw_wifi_stream" not in runner.modules
    assert "modules.zw_wifi_stream" not in sys.modules

    runner.step_once()
    runner.stop()
    assert runner.modules == {}


def test_domain_runner_rolls_back_on_start_failure() -> None:
    events: list[str] = []

    class _GoodMod:
        def setup(self, ctx: DomainContext) -> None:
            events.append("good.setup")

        def start(self) -> None:
            events.append("good.start")

        def step(self) -> bool:
            return False

        def stop(self) -> None:
            events.append("good.stop")

    class _BadMod:
        def setup(self, ctx: DomainContext) -> None:
            events.append("bad.setup")

        def start(self) -> None:
            events.append("bad.start")
            raise RuntimeError("boom")

        def step(self) -> bool:
            return False

        def stop(self) -> None:
            events.append("bad.stop")

    spec = DomainSpec(name="core", mode="in_process")
    runner = DomainRunner(spec, [])
    runner.modules = {"good": _GoodMod(), "bad": _BadMod()}
    runner._ordered = [runner.modules["good"], runner.modules["bad"]]

    with pytest.raises(RuntimeError, match="boom"):
        runner.start()
    runner.stop()
    assert events == ["good.start", "bad.start", "bad.stop", "good.stop"]


def test_domain_runner_resolves_per_module_channel_registry(monkeypatch) -> None:
    from framework.runtime.channels import ChannelRegistry, InProcessSlotChannel

    raw = InProcessSlotChannel()
    seen: dict[str, ChannelRegistry] = {}

    class _RecorderMod:
        def __init__(self, name: str) -> None:
            self._name = name

        def setup(self, ctx: DomainContext) -> None:
            seen[self._name] = ctx.channels

        def start(self) -> None:
            pass

        def step(self) -> bool:
            return False

        def stop(self) -> None:
            pass

    monkeypatch.setattr(
        "framework.runtime.runner.instantiate_module",
        lambda desc: _RecorderMod(desc.name),
    )

    descs = [
        ModuleDescriptor(name="writer_mod", entrypoint="x:W"),
        ModuleDescriptor(name="reader_mod", entrypoint="x:R"),
    ]
    registries = {
        "writer_mod": ChannelRegistry(slot_writers={"s": raw}),
        "reader_mod": ChannelRegistry(slot_readers={"s": raw}),
    }
    runner = DomainRunner(DomainSpec(name="core", mode="in_process"), descs)
    runner.setup(
        DomainContext(domain_name="core", machine=object()),
        channel_resolver=registries.__getitem__,
    )

    assert "s" in seen["writer_mod"]
    assert "s" in seen["reader_mod"]
    seen["writer_mod"].slot_writer("s").publish({"ok": True})
    snap = seen["reader_mod"].slot_reader("s").read()
    assert snap is not None and snap.value == {"ok": True}
    with pytest.raises(PermissionError):
        seen["writer_mod"].slot_reader("s")
    with pytest.raises(PermissionError):
        seen["reader_mod"].slot_writer("s")
