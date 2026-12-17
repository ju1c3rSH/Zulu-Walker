"""Unit tests for FramePacket and HAL frame_packet_for adaptation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from framework.ai import AIError, E_INVALID_INPUT, FramePacket
from framework.hal.interface.frame import frame_packet_for


def test_as_numpy_is_zero_copy_when_color_and_contiguity_match():
    rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    pkt = FramePacket(data=rgb, color="rgb")

    out = pkt.as_numpy("rgb", contiguous=True)
    assert out is rgb


def test_as_numpy_converts_and_caches_per_packet():
    rgb = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    pkt = FramePacket(data=rgb, color="rgb")

    bgr1 = pkt.as_numpy("bgr")
    bgr2 = pkt.as_numpy("bgr")

    assert bgr1 is bgr2
    assert bgr1.flags["C_CONTIGUOUS"]
    assert np.array_equal(bgr1[0, 0], np.array([30, 20, 10], dtype=np.uint8))


def test_as_numpy_makes_strided_view_contiguous():
    base = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    strided_bgr = base[:, :, ::-1]
    assert not strided_bgr.flags["C_CONTIGUOUS"]

    pkt = FramePacket(data=strided_bgr, color="bgr")
    out = pkt.as_numpy("bgr", contiguous=True)

    assert out.flags["C_CONTIGUOUS"]
    assert np.array_equal(out, strided_bgr)


def test_gray_conversions_work_both_ways():
    rgb = np.full((4, 4, 3), 120, dtype=np.uint8)
    pkt = FramePacket(data=rgb, color="rgb")
    gray = pkt.as_numpy("gray")
    assert gray.shape == (4, 4)

    pkt2 = FramePacket(data=gray, color="gray")
    bgr = pkt2.as_numpy("bgr")
    assert bgr.shape == (4, 4, 3)


def test_invalid_inputs_raise_e_invalid_input():
    with pytest.raises(AIError) as exc1:
        FramePacket(data=None, native=None)
    assert exc1.value.code == E_INVALID_INPUT

    with pytest.raises(AIError) as exc2:
        FramePacket.coerce("not-an-image")
    assert exc2.value.code == E_INVALID_INPUT

    pkt = FramePacket(data=np.zeros((2, 2, 2), dtype=np.uint8), color="rgb")
    with pytest.raises(AIError) as exc3:
        pkt.as_numpy("bgr")
    assert exc3.value.code == E_INVALID_INPUT


def test_size_falls_back_to_native_dimensions():
    native = SimpleNamespace(width=lambda: 320, height=lambda: 240)
    pkt = FramePacket(data=None, color="rgb", native=native)
    assert pkt.size == (320, 240)


def test_frame_packet_for_prefers_zero_copy_last_rgb_over_flipped_bgr():
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    bgr_flipped = rgb[:, :, ::-1]
    raw = object()
    cam = SimpleNamespace(last_raw=raw, last_rgb=rgb, frame_serial=7)

    pkt = frame_packet_for(cam, bgr_flipped)
    assert pkt.data is rgb
    assert pkt.color == "rgb"
    assert pkt.native is raw
    assert pkt.frame_id == 7
