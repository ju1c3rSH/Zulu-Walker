from __future__ import annotations

import json
from typing import Any, Protocol, TypeVar, runtime_checkable

T = TypeVar("T")


@runtime_checkable
class SlotCodec(Protocol[T]):
    """Binary serializer/deserializer writing directly into shared memory."""

    def encode(self, value: T, dst: memoryview) -> int: ...

    def decode(self, src: memoryview) -> T: ...


class JsonSlotCodec:
    """UTF-8 JSON codec for small structured slot payloads."""

    def encode(self, value: Any, dst: memoryview) -> int:
        raw = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(raw) > len(dst):
            raise BufferError(f"JSON payload ({len(raw)} B) exceeds slot capacity ({len(dst)} B)")
        dst[: len(raw)] = raw
        return len(raw)

    def decode(self, src: memoryview) -> Any:
        if not src:
            return None
        return json.loads(bytes(src).decode("utf-8"))


class BytesSlotCodec:
    """Zero-overhead raw bytes codec."""

    def encode(self, value: bytes | bytearray | memoryview, dst: memoryview) -> int:
        view = memoryview(value).cast("B")
        n = len(view)
        if n > len(dst):
            raise BufferError(f"Bytes payload ({n} B) exceeds slot capacity ({len(dst)} B)")
        dst[:n] = view
        return n

    def decode(self, src: memoryview) -> bytes:
        return bytes(src)


def resolve_slot_codec(codec: str | SlotCodec[Any] | None) -> SlotCodec[Any]:
    """Resolve a codec name or instance into a ``SlotCodec``."""
    if codec is None or codec in ("auto", "json"):
        return JsonSlotCodec()
    if codec == "bytes":
        return BytesSlotCodec()
    if isinstance(codec, SlotCodec):
        return codec
    raise ValueError(f"Unknown slot codec {codec!r}")
