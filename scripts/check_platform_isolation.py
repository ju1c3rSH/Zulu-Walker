#!/usr/bin/env python
from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Iterator, NamedTuple, Optional

ROOT = Path(__file__).resolve().parent.parent
SCAN_DIR = ROOT / "framework"

PLATFORM_ROOTS = frozenset({"maix", "serial"})
ENGINE_ROOTS = frozenset(
    {"ncnn", "onnxruntime", "rknn_lite", "rknn", "torch", "espdl", "llama_cpp"}
)
CV2_ROOTS = frozenset({"cv2"})
UPSTREAM_ROOTS = frozenset({"modules", "app", "apps"})

PLATFORM_EXEMPT_DIRS = ("hal/platforms", "inference/engines", "ai/backends")
ENGINE_EXEMPT_DIRS = ("hal/platforms", "inference/engines", "ai/backends")
CV2_EXEMPT_DIRS = ("hal/platforms", "inference/engines", "ai/backends")
CV2_EXEMPT_FILES = ("inference/ops.py", "ai/types.py")


class Rule(NamedTuple):
    label: str
    roots: frozenset
    exempt_dirs: tuple[str, ...]
    exempt_files: tuple[str, ...]
    hint: str


RULES = (
    Rule(
        "platform library",
        PLATFORM_ROOTS,
        PLATFORM_EXEMPT_DIRS,
        (),
        "Platform modules belong under framework/hal/platforms/<name>/, "
        "behind HAL protocols or probed capability hooks. The engine "
        "adapters are the one other place a platform binding may appear.",
    ),
    Rule(
        "engine library",
        ENGINE_ROOTS,
        ENGINE_EXEMPT_DIRS,
        (),
        "Engine libraries belong under framework/inference/engines/, "
        "behind the inference kernel contract.",
    ),
    Rule(
        "cv2",
        CV2_ROOTS,
        CV2_EXEMPT_DIRS,
        CV2_EXEMPT_FILES,
        "cv2 carries no platform knowledge. It belongs in "
        "framework/inference/ops.py, in framework/inference/engines/ and "
        "under framework/hal/platforms/.",
    ),
    Rule(
        "upstream layer",
        UPSTREAM_ROOTS,
        (),
        (),
        "framework/ must not import from modules/, app/, or apps/.",
    ),
)


class ScanError(Exception):
    pass


class UnreadableFile(ScanError):
    def __init__(self, path: Path, cause: Exception) -> None:
        super().__init__(f"cannot read {path}: {cause}")
        self.path = path
        self.cause = cause


class UnparsableFile(ScanError):
    def __init__(self, path: Path, cause: Exception) -> None:
        super().__init__(f"cannot parse {path}: {cause}")
        self.path = path
        self.cause = cause


def _root_package(name: str) -> str:
    return name.split(".", 1)[0]


def _string_argument(node: ast.Call) -> Optional[str]:
    if not node.args:
        return None
    first = node.args[0]
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return first.value
    return None


def _dynamic_import_root(node: ast.Call) -> Optional[str]:
    func = node.func
    if isinstance(func, ast.Name):
        if func.id != "__import__":
            return None
    elif isinstance(func, ast.Attribute):
        if func.attr != "import_module":
            return None
        if not isinstance(func.value, ast.Name) or func.value.id != "importlib":
            return None
    else:
        return None
    literal = _string_argument(node)
    if literal is None:
        return None
    return _root_package(literal)


def _import_roots(tree: ast.AST) -> Iterator[tuple[int, int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, node.col_offset, _root_package(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            yield node.lineno, node.col_offset, _root_package(node.module)
        elif isinstance(node, ast.Call):
            root = _dynamic_import_root(node)
            if root is not None:
                yield node.lineno, node.col_offset, root


def _is_exempt(path: Path, framework_dir: Path, rule: Rule) -> bool:
    for rel_dir in rule.exempt_dirs:
        exempt_dir = (framework_dir / rel_dir).resolve()
        if path == exempt_dir or exempt_dir in path.parents:
            return True
    for rel_file in rule.exempt_files:
        if path == (framework_dir / rel_file).resolve():
            return True
    return False


def scan(framework_dir: Path) -> list[str]:
    framework_dir = framework_dir.resolve()
    violations: list[str] = []
    for py in sorted(framework_dir.rglob("*.py")):
        path = py.resolve()
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise UnreadableFile(path, exc) from exc
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            raise UnparsableFile(path, exc) from exc
        rel = path.relative_to(framework_dir.parent).as_posix()
        lines = text.splitlines()
        hits = sorted(_import_roots(tree))
        reported: set[tuple[int, str]] = set()
        for lineno, _col, root in hits:
            for rule in RULES:
                if root not in rule.roots:
                    continue
                if _is_exempt(path, framework_dir, rule):
                    continue
                if (lineno, rule.label) in reported:
                    continue
                reported.add((lineno, rule.label))
                source = lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""
                violations.append(f"{rel}:{lineno}: {source}")
    return violations


def main() -> int:
    if not SCAN_DIR.is_dir():
        print(f"check_platform_isolation: {SCAN_DIR} missing", file=sys.stderr)
        return 1

    try:
        violations = scan(SCAN_DIR)
    except UnreadableFile as exc:
        print(
            f"check_platform_isolation: cannot read {exc.path}: {exc.cause}",
            file=sys.stderr,
        )
        return 1
    except UnparsableFile as exc:
        print(
            f"check_platform_isolation: cannot parse {exc.path}: {exc.cause}",
            file=sys.stderr,
        )
        return 1

    if violations:
        print("isolation rule violations found under framework/:")
        for v in violations:
            print(f"  {v}")
        print("")
        for rule in RULES:
            print(f"- {rule.label}: {rule.hint}")
        return 1

    print("check_platform_isolation: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
