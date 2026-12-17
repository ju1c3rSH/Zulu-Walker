from __future__ import annotations

from typing import Iterable, Mapping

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
    """Raised when HAL resources conflict across domains or fail module requirements."""


def validate_resource_names(
    resources: Iterable[str],
    *,
    owner: str = "domain",
) -> tuple[str, ...]:
    """Validate resource names against the canonical HAL vocabulary."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in resources:
        name = str(raw).strip()
        if not name:
            continue
        if name not in ALL_RESOURCES:
            raise ValueError(
                f"Unknown HAL resource {name!r} in {owner}; expected one of {sorted(ALL_RESOURCES)}"
            )
        if name not in seen_set:
            seen.append(name)
            seen_set.add(name)
    return tuple(seen)


def validate_domain_resources(domain_resources: Mapping[str, Iterable[str]]) -> None:
    """Ensure every exclusive HAL resource belongs to at most one domain."""
    owners: dict[str, str] = {}
    for domain_name, resources in domain_resources.items():
        validated = validate_resource_names(resources, owner=f"domain '{domain_name}'")
        for res in validated:
            if res not in EXCLUSIVE_RESOURCES:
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
) -> None:
    """Ensure every required HAL resource of ``descriptor`` is owned by its domain."""
    owned = set(validate_resource_names(domain_resources, owner=f"domain '{domain_name}'"))
    missing = [req for req in descriptor.hal_requires if req not in owned]
    if missing:
        raise ResourceConflictError(
            f"Module '{descriptor.name}' requires HAL resource(s) {missing}, "
            f"not owned by domain '{domain_name}' (owned={sorted(owned)})"
        )
