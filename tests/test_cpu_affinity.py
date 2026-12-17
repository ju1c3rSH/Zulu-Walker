"""Tests for stateless CPU affinity primitives and removal of thread self-binding."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from utils.cpu_affinity import bind_cores, validate_cores

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_validate_cores_normalizes_and_bounds_checks(monkeypatch) -> None:
    assert validate_cores(None) == ()
    assert validate_cores([]) == ()

    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert validate_cores([0, 1]) == (0, 1)
    with pytest.raises(ValueError, match="exceed CPU count"):
        validate_cores([2], label="perception")
    with pytest.raises(ValueError, match="exceed CPU count"):
        validate_cores([-1], label="core")


def test_bind_cores_calls_sched_setaffinity(monkeypatch) -> None:
    calls = []

    def _fake_setaffinity(pid, mask):
        calls.append((pid, set(mask)))

    monkeypatch.setattr(os, "sched_setaffinity", _fake_setaffinity, raising=False)
    bind_cores([], label="empty")
    assert calls == []

    bind_cores([1, 1], label="perception")
    assert calls == [(0, {1})]


def test_bind_cores_ignores_unsupported_os_errors(monkeypatch) -> None:
    def _raise(_pid, _mask):
        raise PermissionError("not allowed")

    monkeypatch.setattr(os, "sched_setaffinity", _raise, raising=False)
    bind_cores([0], label="core")


def test_no_thread_self_binding_remains_in_runtime_code() -> None:
    forbidden = {"bind_current_thread", "CpuAffinityConfig", "configure_cpu_affinity"}
    for folder in ("app", "framework", "modules", "utils"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in forbidden:
                    raise AssertionError(f"{path}: unexpected reference to {node.id}")
                if isinstance(node, ast.alias) and node.name in forbidden:
                    raise AssertionError(f"{path}: unexpected import of {node.name}")
