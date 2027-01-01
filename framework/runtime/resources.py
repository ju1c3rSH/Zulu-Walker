from __future__ import annotations

from typing import Any, Iterable, Mapping

from framework.runtime.descriptor import ModuleDescriptor

EXCLUSIVE_RESOURCES = frozenset({
    "cameras",
    "display",
    "canvas",
    "uart",
    "battery",
    "ai",
    "watchdog",
})

SHARED_RESOURCES = frozenset({
    "sysinfo",
    "exit_check",
})

ALL_RESOURCES = EXCLUSIVE_RESOURCES | SHARED_RESOURCES


class ResourceConflictError(ValueError):
    pass


def parse_custom_resources(raw: Any) -> tuple[frozenset[str], frozenset[str]]:
    if raw is None:
        return frozenset(), frozenset()
    if not isinstance(raw, Mapping):
        raise ValueError("Invalid 'custom_resources' section: expected mapping")
    raw_exc = raw.get("exclusive") or ()
    raw_shd = raw.get("shared") or ()
    if isinstance(raw_exc, str) or not isinstance(raw_exc, Iterable):
        raise ValueError("custom_resources.exclusive must be a list of names")
    if isinstance(raw_shd, str) or not isinstance(raw_shd, Iterable):
        raise ValueError("custom_resources.shared must be a list of names")
    exc = frozenset(str(x).strip() for x in raw_exc if str(x).strip())
    shd = frozenset(str(x).strip() for x in raw_shd if str(x).strip())
    overlap = exc & shd
    if overlap:
        raise ValueError(f"Custom resources cannot be both exclusive and shared: {sorted(overlap)}")
    if exc & SHARED_RESOURCES:
        raise ValueError(f"Cannot reclassify built-in shared resource as exclusive: {sorted(exc & SHARED_RESOURCES)}")
    if shd & EXCLUSIVE_RESOURCES:
        raise ValueError(f"Cannot reclassify built-in exclusive resource as shared: {sorted(shd & EXCLUSIVE_RESOURCES)}")
    return exc, shd


def validate_resource_names(
    resources: Iterable[str],
    *,
    owner: str = "domain",
    extra_exclusive: Iterable[str] = (),
    extra_shared: Iterable[str] = (),
) -> tuple[str, ...]:
    allowed = ALL_RESOURCES | set(extra_exclusive) | set(extra_shared)
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in resources:
        name = str(raw).strip()
        if not name:
            continue
        if name not in allowed:
            raise ValueError(
                f"Unknown HAL resource {name!r} in {owner}; expected one of {sorted(allowed)}"
            )
        if name not in seen_set:
            seen.append(name)
            seen_set.add(name)
    return tuple(seen)


def validate_domain_resources(
    domain_resources: Mapping[str, Iterable[str]],
    *,
    extra_exclusive: Iterable[str] = (),
    extra_shared: Iterable[str] = (),
) -> None:
    exclusive = EXCLUSIVE_RESOURCES | set(extra_exclusive)
    owners: dict[str, str] = {}
    for domain_name, resources in domain_resources.items():
        validated = validate_resource_names(
            resources,
            owner=f"domain '{domain_name}'",
            extra_exclusive=extra_exclusive,
            extra_shared=extra_shared,
        )
        for res in validated:
            if res not in exclusive:
                continue
            prev = owners.get(res)
            if prev is not None and prev != domain_name:
                raise ResourceConflictError(
                    f"Exclusive HAL resource '{res}' claimed by multiple domains: "
                    f"'{prev}' and '{domain_name}'"
                )
            owners[res] = domain_name


def validate_module_resources(
    descriptor: ModuleDescriptor,
    domain_name: str,
    domain_resources: Iterable[str],
    *,
    extra_exclusive: Iterable[str] = (),
    extra_shared: Iterable[str] = (),
) -> None:
    owned = set(
        validate_resource_names(
            domain_resources,
            owner=f"domain '{domain_name}'",
            extra_exclusive=extra_exclusive,
            extra_shared=extra_shared,
        )
    )
    missing = [req for req in descriptor.hal_requires if req not in owned]
    if missing:
        raise ResourceConflictError(
            f"Module '{descriptor.name}' requires HAL resource(s) {missing}, "
            f"not owned by domain '{domain_name}' (owned={sorted(owned)})"
        )
