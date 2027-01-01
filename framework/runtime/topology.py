from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from framework.runtime.spec import ChannelSpec, RuntimePlan

EndpointRole = Literal["write", "read"]


class TopologyError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class TopologyPlan:
    channel_specs: dict[str, ChannelSpec]
    channel_owner_domain: dict[str, str]
    writers_by_channel: dict[str, tuple[str, ...]]
    readers_by_channel: dict[str, tuple[str, ...]]
    endpoint_roles: dict[str, dict[str, EndpointRole]]


def validate_topology(plan: RuntimePlan) -> TopologyPlan:
    channel_specs: dict[str, ChannelSpec] = {}
    channel_owner_domain: dict[str, str] = {}
    for domain_name, domain_spec in plan.domains.items():
        for ch_name, ch_spec in domain_spec.channels.items():
            if ch_name in channel_specs:
                raise TopologyError(
                    f"Duplicate channel '{ch_name}' declared in domains "
                    f"'{channel_owner_domain[ch_name]}' and '{domain_name}'"
                )
            channel_specs[ch_name] = ch_spec
            channel_owner_domain[ch_name] = domain_name

    known_endpoints: set[str] = {"core"}
    for descs in plan.modules_by_domain.values():
        for desc in descs:
            known_endpoints.add(desc.name)

    writers_acc: dict[str, list[str]] = {}
    readers_acc: dict[str, list[str]] = {}
    endpoint_roles: dict[str, dict[str, EndpointRole]] = {}

    for link in plan.links:
        if link.channel not in channel_specs:
            raise TopologyError(f"Link references unknown channel '{link.channel}'")
        w_list = writers_acc.setdefault(link.channel, [])
        r_list = readers_acc.setdefault(link.channel, [])

        for w in link.writers:
            if w not in known_endpoints:
                raise TopologyError(
                    f"Link for channel '{link.channel}' references unknown writer '{w}'"
                )
            if w in w_list:
                raise TopologyError(
                    f"Duplicate writer '{w}' on channel '{link.channel}'"
                )
            w_list.append(w)

        for r in link.readers:
            if r not in known_endpoints:
                raise TopologyError(
                    f"Link for channel '{link.channel}' references unknown reader '{r}'"
                )
            if r in r_list:
                raise TopologyError(
                    f"Duplicate reader '{r}' on channel '{link.channel}'"
                )
            r_list.append(r)

    writers_by_channel: dict[str, tuple[str, ...]] = {}
    readers_by_channel: dict[str, tuple[str, ...]] = {}

    linked_channels = set(writers_acc) | set(readers_acc)
    for ch_name in linked_channels:
        spec = channel_specs[ch_name]
        writers = writers_acc.get(ch_name, [])
        readers = readers_acc.get(ch_name, [])
        overlap = set(writers) & set(readers)
        if overlap:
            raise TopologyError(
                f"Endpoint(s) {sorted(overlap)} cannot both read and write channel '{ch_name}'"
            )

        if spec.kind in ("slot", "frame_slot"):
            if len(writers) != 1:
                raise TopologyError(
                    f"Channel '{ch_name}' ({spec.kind}) requires exactly 1 writer, got {len(writers)}"
                )
        elif spec.kind == "cmd_queue":
            if len(writers) < 1:
                raise TopologyError(
                    f"Channel '{ch_name}' (cmd_queue) requires at least 1 writer"
                )
            if len(readers) != 1:
                raise TopologyError(
                    f"Channel '{ch_name}' (cmd_queue) requires exactly 1 reader, got {len(readers)}"
                )
        elif spec.kind == "event_bridge":
            if len(writers) < 1:
                raise TopologyError(
                    f"Channel '{ch_name}' (event_bridge) requires at least 1 writer"
                )
            if readers:
                raise TopologyError(
                    f"Channel '{ch_name}' (event_bridge) does not accept readers; subscribe on EventBus"
                )

        writers_by_channel[ch_name] = tuple(writers)
        readers_by_channel[ch_name] = tuple(readers)

        for w in writers:
            endpoint_roles.setdefault(w, {})[ch_name] = "write"
        for r in readers:
            endpoint_roles.setdefault(r, {})[ch_name] = "read"

    for ch_name, spec in channel_specs.items():
        if ch_name not in linked_channels:
            raise TopologyError(f"Orphan channel '{ch_name}' has no link declared")
        if spec.kind == "slot" and spec.codec not in ("json", "bytes"):
            from framework.runtime.channels import _load_codec

            try:
                codec = _load_codec(spec.codec)
            except Exception as exc:
                raise TopologyError(
                    f"Channel '{ch_name}' has invalid codec {spec.codec!r}: {exc}"
                ) from exc
            if not (callable(getattr(codec, "encode", None)) and callable(getattr(codec, "decode", None))):
                raise TopologyError(
                    f"Channel '{ch_name}' codec {spec.codec!r} must implement encode() and decode()"
                )

    return TopologyPlan(
        channel_specs=channel_specs,
        channel_owner_domain=channel_owner_domain,
        writers_by_channel=writers_by_channel,
        readers_by_channel=readers_by_channel,
        endpoint_roles=endpoint_roles,
    )
