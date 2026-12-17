"""Tests for metadata-first module discovery, filtering, sorting, and lazy loading."""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from framework.module_manager import ModuleManager
from framework.runtime import (
    DomainContext,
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


def test_instantiate_runtime_module_and_load_via_module_manager() -> None:
    desc = discover_module_descriptor("zw_battery_module")
    mod = instantiate_module(desc)
    assert isinstance(mod, RuntimeModule)

    mgr = ModuleManager(machine=SimpleNamespace(platform="linux", battery=None, close=lambda: None))
    assert mgr.load_runtime_module(desc, DomainContext(domain_name="core", machine=mgr._machine))
    assert "zw_battery_module" in mgr.modules
    mgr.stop_all()


def test_module_manager_skips_platform_via_metadata_without_importing() -> None:
    sys.modules.pop("modules.zw_wifi_stream", None)
    sys.modules.pop("modules.zw_wifi_stream.streamer", None)

    mgr = ModuleManager(machine=SimpleNamespace(platform="linux", close=lambda: None))
    assert mgr.load("zw_wifi_stream") is True
    assert "zw_wifi_stream" not in mgr.modules
    assert "modules.zw_wifi_stream" not in sys.modules
