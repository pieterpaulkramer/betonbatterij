"""Architectural boundary, DAG purity, actuator safety, parity, and PII guards."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from homeassistant.helpers.restore_state import RestoreEntity

from custom_components.betonbatterij import const, house_config
from custom_components.betonbatterij import switch as switch_mod
from custom_components.betonbatterij.domain import control_contracts

_PKG_DIR = Path(__file__).resolve().parents[1] / "custom_components" / "betonbatterij"
_DOMAIN_DIR = _PKG_DIR / "domain"


@dataclass(frozen=True)
class _ParsedSourceCache:
    trees: dict[Path, ast.Module]
    texts: dict[Path, str]
    walked: dict[Path, tuple[ast.AST, ...]]

    def text(self, path: Path) -> str:
        resolved = path.resolve()
        cached = self.texts.get(resolved)
        if cached is not None:
            return cached
        src = resolved.read_text(encoding="utf-8")
        self.texts[resolved] = src
        return src

    def tree(self, path: Path) -> ast.Module:
        resolved = path.resolve()
        cached = self.trees.get(resolved)
        if cached is not None:
            return cached
        parsed = ast.parse(self.text(resolved), filename=str(resolved))
        self.trees[resolved] = parsed
        return parsed

    def nodes(self, path: Path) -> tuple[ast.AST, ...]:
        resolved = path.resolve()
        cached = self.walked.get(resolved)
        if cached is not None:
            return cached
        flat = tuple(ast.walk(self.tree(resolved)))
        self.walked[resolved] = flat
        return flat


@pytest.fixture(scope="module")
def parsed_sources() -> _ParsedSourceCache:
    """Cache parsed ASTs and source texts across all boundary tests."""
    cache = _ParsedSourceCache(trees={}, texts={}, walked={})
    for py_file in sorted(_PKG_DIR.rglob("*.py")):
        if "__pycache__" not in py_file.parts:
            cache.nodes(py_file)
    return cache


_DOMAIN_LEAF_ALLOWED_DEPS: Mapping[str, frozenset[str]] = {
    "primitives": frozenset(),
    "time_utils": frozenset(),
    "zones": frozenset(),
    "contracts": frozenset({"primitives"}),
    "control_contracts": frozenset({"contracts", "primitives", "time_utils", "zones"}),
    "state_codec": frozenset({"control_contracts", "primitives", "zones"}),
}
_PLANNING_PIPELINE_ALLOWED_CONTROL: frozenset[str] = frozenset(
    {"control.mode_controller", "control.zone_arbiter", "control.hybrid_office"}
)
_ROOT_ALLOWED_RUNTIME_MODULES: frozenset[str] = frozenset(
    {"coordinator", "snapshot", "status_formatting"}
)
_ALL_HA_PLATFORM_FILES: tuple[str, ...] = (
    "climate.py",
    "sensor.py",
    "select.py",
    "number.py",
    "datetime.py",
    "binary_sensor.py",
    "switch.py",
    "button.py",
)

# Salted SHA-256 digests so ZERO personal names or real hardware IDs ever
# appear in plaintext inside tracked repository files.
_FORBIDDEN_PII_TOKEN_DIGESTS: frozenset[str] = frozenset(
    {
        "a49ff32f0e48f9cf200fed2327a414e02669c49aab76d26547e60372fa64890d",
        "4b856551f7229324fd931396527b36ee9696601cc8cc82ebae1f596c117919a5",
        "fc6114d8f24d19c710ff3f896192c294929b953330f9be767361873c330fd900",
    }
)
_FORBIDDEN_HW_TOKEN_DIGESTS: frozenset[str] = frozenset(
    {
        "7dba37dde05151eb65f88297102e5b4cc44f651b79a0e7f84eff328d217b1fbd",
        "acdb1ad4874499ca9faafd6b838cbeb450d93311d28ef665f9fc00dd379e1c99",
        "83cb51b1ef0898f15a8e03ff5cf9806af71cd00947889fb86febecd9e5e18d2e",
        "4e43d79667b3f0e7784941df0975e4010ceeb6b2ecdea7394bf34e5d285e1456",
        "396a2ac85e930c51ca83a012b7eb9d08e8bc83b5ec4dd183854df927719a6dc6",
        "052b01d10fbe7b79fe5851ea416112dce678e20ccb400229370a801157721aa5",
        "d4299a57ae32622fcdb54849e25612a1c7f5284eb70d616216b849e352ff9e16",
        "8d7343a6aba5543c746dbe67362208ff2d099040b64a7d60a377657ce5c71808",
    }
)


def _find_forbidden_imports(
    nodes: Iterable[ast.AST], filename: str, forbidden_modules: set[str]
) -> list[str]:
    """Return violation messages for forbidden imports in `nodes`."""
    violations: list[str] = []
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if set(alias.name.split(".")) & forbidden_modules:
                    violations.append(
                        f"{filename}:{node.lineno} imports {alias.name!r}"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod_parts = set(node.module.split(".")) if node.module else set()
            if mod_parts & forbidden_modules:
                violations.append(
                    f"{filename}:{node.lineno} imports from {node.module!r}"
                )
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_modules:
                    violations.append(
                        f"{filename}:{node.lineno} imports {alias.name!r} "
                        f"from {node.module!r}"
                    )
    return violations


def _find_import_cycles(graph: Mapping[str, set[str]]) -> list[list[str]]:
    """Detect all directed cycles in `graph` via 3-color DFS."""
    color: dict[str, int] = dict.fromkeys(graph, 0)
    cycles: list[list[str]] = []

    def _dfs(node_name: str, stack: list[str]) -> None:
        color[node_name] = 1
        stack.append(node_name)
        for dep in sorted(graph[node_name]):
            if color[dep] == 1:
                cycles.append([*stack[stack.index(dep) :], dep])
            elif color[dep] == 0:
                _dfs(dep, stack)
        stack.pop()
        color[node_name] = 2

    for name in sorted(graph):
        if color[name] == 0:
            _dfs(name, [])
    return cycles


def _domain_mod_id(py_file: Path) -> str:
    """Return dotted module id relative to `domain/` (e.g. `twin.engine`)."""
    parts = list(py_file.relative_to(_DOMAIN_DIR).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else "__init__"


_DOMAIN_SUBPACKAGES: frozenset[str] = frozenset(
    {"physics", "twin", "calibration", "forecast", "planner", "control"}
)


def _resolve_import_from_base(
    node: ast.ImportFrom, cur_pkg_parts: list[str], domain_pkg: str
) -> str | None:
    if node.level == 0:
        if node.module == domain_pkg:
            return ""
        if node.module and node.module.startswith(f"{domain_pkg}."):
            return node.module[len(domain_pkg) + 1 :]
        return None
    full_cur = [*domain_pkg.split("."), *cur_pkg_parts]
    up = node.level - 1
    if up > len(full_cur):
        return None
    prefix = full_cur[: len(full_cur) - up]
    mod_parts = node.module.split(".") if node.module else []
    resolved_full = ".".join([*prefix, *mod_parts])
    if resolved_full == domain_pkg:
        return ""
    if resolved_full.startswith(f"{domain_pkg}."):
        return resolved_full[len(domain_pkg) + 1 :]
    return None


def _is_type_checking_guard(node: ast.If) -> bool:
    t = node.test
    return (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
        isinstance(t, ast.Attribute)
        and t.attr == "TYPE_CHECKING"
        and isinstance(t.value, ast.Name)
        and t.value.id == "typing"
    )


def _extract_intra_domain_deps(
    tree: ast.Module,
    current_mod_id: str,
    known_mod_ids: set[str],
    domain_pkg: str,
    *,
    include_type_checking: bool = False,
) -> set[str]:
    """Extract qualified intra-domain module dependencies (abs + relative)."""
    deps: set[str] = set()
    cur_pkg_parts = (
        [] if current_mod_id == "__init__" else current_mod_id.split(".")[:-1]
    )

    def _record(candidate: str) -> None:
        parts = candidate.split(".")
        while parts:
            key = ".".join(parts)
            if key in known_mod_ids:
                deps.add(key)
                return
            parts.pop()

    def _visit(node: ast.AST) -> None:
        if (
            not include_type_checking
            and isinstance(node, ast.If)
            and _is_type_checking_guard(node)
        ):
            for stmt in node.orelse:
                _visit(stmt)
            return
        if isinstance(node, ast.ImportFrom):
            base_rel = _resolve_import_from_base(node, cur_pkg_parts, domain_pkg)
            if base_rel is not None:
                for alias in node.names:
                    _record(f"{base_rel}.{alias.name}" if base_rel else alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(f"{domain_pkg}."):
                    _record(alias.name[len(domain_pkg) + 1 :])
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return deps


def _in_subpkg(dep: str, prefixes: tuple[str, ...]) -> bool:
    """Return True if `dep` is one of `prefixes` or a submodule inside one."""
    return any(dep == p or dep.startswith(f"{p}.") for p in prefixes)


def _check_subpackage_direction(
    mod_id: str, rel_label: str, all_deps: set[str]
) -> list[str]:
    """Enforce DAG across `domain/{leafs,physics,twin,calibration,forecast,planner}`."""
    if mod_id in _DOMAIN_LEAF_ALLOWED_DEPS:
        extra = all_deps - _DOMAIN_LEAF_ALLOWED_DEPS[mod_id]
        return (
            [f"Leaf {rel_label} imports unexpected: {sorted(extra)}"] if extra else []
        )

    violations: list[str] = []
    if mod_id == "physics.solar_geometry":
        if all_deps:
            violations.append(
                f"Physics leaf {rel_label} imports unexpected: {sorted(all_deps)}"
            )
    elif mod_id.startswith("physics."):
        bad = {
            d
            for d in all_deps
            if _in_subpkg(d, ("twin", "calibration", "forecast", "planner", "control"))
        }
        if bad:
            violations.append(
                f"Physics {rel_label} imports twin/calibration/forecast/planner/"
                f"control: {sorted(bad)}"
            )
    elif mod_id.startswith("twin."):
        bad = {
            d
            for d in all_deps
            if _in_subpkg(d, ("calibration", "forecast", "planner", "control"))
        }
        if bad:
            violations.append(
                f"Twin {rel_label} imports calibration/forecast/planner/control: "
                f"{sorted(bad)}"
            )
    elif mod_id.startswith("calibration."):
        bad = {d for d in all_deps if _in_subpkg(d, ("forecast", "planner", "control"))}
        if bad:
            violations.append(
                f"Calibration {rel_label} imports forecast/planner/control: "
                f"{sorted(bad)}"
            )
    elif mod_id.startswith("control."):
        bad = {
            d
            for d in all_deps
            if _in_subpkg(d, ("twin", "calibration", "forecast", "planner"))
        }
        if bad:
            violations.append(f"Control {rel_label} imports forbidden: {sorted(bad)}")
    elif mod_id.startswith("forecast."):
        bad = {
            d
            for d in all_deps
            if _in_subpkg(d, ("twin", "calibration", "planner", "control"))
            or (_in_subpkg(d, ("physics",)) and d != "physics.solar_geometry")
            or (mod_id != "forecast.horizon" and _in_subpkg(d, ("forecast",)))
        }
        if bad:
            violations.append(f"Forecast {rel_label} imports forbidden: {sorted(bad)}")
    elif mod_id.startswith("planner."):
        allowed_ctrl = (
            _PLANNING_PIPELINE_ALLOWED_CONTROL
            if mod_id == "planner.planning_pipeline"
            else frozenset()
        )
        bad = {
            d
            for d in all_deps
            if _in_subpkg(d, ("twin", "calibration"))
            or (_in_subpkg(d, ("control",)) and d not in allowed_ctrl)
        }
        if bad:
            violations.append(f"Planner {rel_label} imports forbidden: {sorted(bad)}")
    return violations


def test_domain_purity_acyclic_dag_and_layer_direction(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """AST guards: domain purity, zero barrel imports, acyclic DAG & house_config."""
    all_py = sorted(
        p for p in _DOMAIN_DIR.rglob("*.py") if "__pycache__" not in p.parts
    )
    assert all_py
    forbidden_modules = {
        "homeassistant",
        "runtime",
        "telemetry",
        "house_config",
        "numpy",
        "scipy",
        "aiohttp",
        "requests",
        "urllib",
        "socket",
        "subprocess",
        "pathlib",
        "os",
        "csv",
        "gzip",
        "sqlite3",
        "asyncio",
        "threading",
        "concurrent",
        "multiprocessing",
    }

    init_files = [p for p in all_py if p.name == "__init__.py"]
    py_files = [p for p in all_py if p.name != "__init__.py"]
    known_mod_ids = {_domain_mod_id(p) for p in py_files}

    barrel_violations = [
        f"{f.relative_to(_PKG_DIR).as_posix()}:{n.lineno} has forbidden barrel import"
        for f in init_files
        for n in parsed_sources.nodes(f)
        if isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    assert barrel_violations == []

    actual_leafs = {m for m in known_mod_ids if "." not in m}
    assert actual_leafs == set(_DOMAIN_LEAF_ALLOWED_DEPS)
    assert all(
        m.split(".")[0] in _DOMAIN_SUBPACKAGES for m in known_mod_ids if "." in m
    )

    domain_pkg = "custom_components.betonbatterij.domain"
    direction_known_ids = known_mod_ids | _DOMAIN_SUBPACKAGES
    graph: dict[str, set[str]] = {}
    purity_violations: list[str] = []
    direction_violations: list[str] = []

    for py_file in py_files:
        mod_id = _domain_mod_id(py_file)
        rel_label = py_file.relative_to(_PKG_DIR).as_posix()
        tree = parsed_sources.tree(py_file)
        nodes = parsed_sources.nodes(py_file)
        purity_violations.extend(
            _find_forbidden_imports(nodes, rel_label, forbidden_modules)
        )
        for node in nodes:
            ident: str | None = None
            if isinstance(node, ast.Name):
                ident = node.id
            elif isinstance(node, ast.Attribute):
                ident = node.attr
            elif isinstance(node, ast.arg):
                ident = node.arg
            elif isinstance(node, ast.alias):
                ident = node.name
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                ident = node.value
            if ident is not None and (
                "api_key" in ident.lower()
                or ident in (const.CONF_JEROEN_API_KEY, "CONF_JEROEN_API_KEY")
            ):
                purity_violations.append(
                    f"{rel_label}:{getattr(node, 'lineno', 0)} references "
                    f"forbidden secret/API-key token {ident!r}"
                )
        runtime_deps = _extract_intra_domain_deps(
            tree, mod_id, known_mod_ids, domain_pkg, include_type_checking=False
        )
        runtime_deps.discard(mod_id)
        graph[mod_id] = runtime_deps

        all_deps = _extract_intra_domain_deps(
            tree, mod_id, direction_known_ids, domain_pkg, include_type_checking=True
        )
        all_deps.discard(mod_id)
        direction_violations.extend(
            _check_subpackage_direction(mod_id, rel_label, all_deps)
        )

    assert purity_violations == []
    assert direction_violations == []
    assert _find_import_cycles(graph) == []

    hc_nodes = parsed_sources.nodes(_PKG_DIR / "house_config.py")
    assert _find_forbidden_imports(hc_nodes, "house_config.py", {"domain"}) == []


def _extract_root_runtime_submodules(
    nodes: Iterable[ast.AST], runtime_pkg: str
) -> list[tuple[int, str]]:
    """Return `(lineno, submodule)` pairs imported from `runtime` by a root file."""
    parent_pkg, pkg_name = runtime_pkg.rsplit(".", 1)
    imported: list[tuple[int, str]] = []
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == runtime_pkg:
                    imported.append((node.lineno, "<package>"))
                elif alias.name.startswith(f"{runtime_pkg}."):
                    submod = alias.name[len(runtime_pkg) + 1 :].split(".")[0]
                    imported.append((node.lineno, submod))
        elif isinstance(node, ast.ImportFrom) and node.level in (0, 1):
            full_mod = (
                f"{parent_pkg}.{node.module}"
                if node.level == 1 and node.module
                else parent_pkg
                if node.level == 1
                else (node.module or "")
            )
            if full_mod == runtime_pkg:
                imported.extend(
                    (node.lineno, alias.name.split(".")[0]) for alias in node.names
                )
            elif full_mod.startswith(f"{runtime_pkg}."):
                submod = full_mod[len(runtime_pkg) + 1 :].split(".")[0]
                imported.append((node.lineno, submod))
            elif full_mod == parent_pkg:
                imported.extend(
                    (node.lineno, "<package>")
                    for alias in node.names
                    if alias.name == pkg_name
                )
    return imported


def test_telemetry_and_runtime_layer_boundaries(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """AST guards: telemetry/ & runtime/ DAG, zero barrels, allowlists & sqlite3."""
    telemetry_dir = _PKG_DIR / "telemetry"
    runtime_dir = _PKG_DIR / "runtime"

    # 1. Zero barrel imports in telemetry/__init__.py and runtime/__init__.py.
    barrel_violations: list[str] = []
    for init_path in (telemetry_dir / "__init__.py", runtime_dir / "__init__.py"):
        assert init_path.is_file()
        for node in parsed_sources.nodes(init_path):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                rel = init_path.relative_to(_PKG_DIR).as_posix()
                barrel_violations.append(f"{rel}:{node.lineno} has barrel import")
    assert barrel_violations == []

    # 2. One-way telemetry/ layer (zero runtime imports) + acyclic intra-package DAG.
    telemetry_py = sorted(
        p
        for p in telemetry_dir.rglob("*.py")
        if "__pycache__" not in p.parts and p.name != "__init__.py"
    )
    assert telemetry_py
    known_telemetry_ids = {
        ".".join(p.relative_to(telemetry_dir).with_suffix("").parts)
        for p in telemetry_py
    }
    telemetry_pkg = "custom_components.betonbatterij.telemetry"
    telemetry_graph: dict[str, set[str]] = {}
    direction_violations: list[str] = []

    for py_file in telemetry_py:
        mod_id = ".".join(py_file.relative_to(telemetry_dir).with_suffix("").parts)
        rel_label = py_file.relative_to(_PKG_DIR).as_posix()
        tree = parsed_sources.tree(py_file)
        direction_violations.extend(
            _find_forbidden_imports(
                parsed_sources.nodes(py_file), rel_label, {"runtime"}
            )
        )
        runtime_deps = _extract_intra_domain_deps(
            tree,
            mod_id,
            known_telemetry_ids,
            telemetry_pkg,
            include_type_checking=False,
        )
        runtime_deps.discard(mod_id)
        telemetry_graph[mod_id] = runtime_deps

    assert direction_violations == []
    assert _find_import_cycles(telemetry_graph) == []

    # 3. Acyclic runtime/ DAG (including TYPE_CHECKING imports) + pure leaf
    # runtime/ha_reader.py and coordinator/runner isolation invariants.
    runtime_py = sorted(
        p
        for p in runtime_dir.rglob("*.py")
        if "__pycache__" not in p.parts and p.name != "__init__.py"
    )
    assert runtime_py
    known_runtime_ids = {
        ".".join(p.relative_to(runtime_dir).with_suffix("").parts) for p in runtime_py
    }
    runtime_pkg = "custom_components.betonbatterij.runtime"
    runtime_graph: dict[str, set[str]] = {}

    for py_file in runtime_py:
        mod_id = ".".join(py_file.relative_to(runtime_dir).with_suffix("").parts)
        tree = parsed_sources.tree(py_file)
        intra_runtime_deps = _extract_intra_domain_deps(
            tree,
            mod_id,
            known_runtime_ids,
            runtime_pkg,
            include_type_checking=True,
        )
        intra_runtime_deps.discard(mod_id)
        runtime_graph[mod_id] = intra_runtime_deps

    assert _find_import_cycles(runtime_graph) == []
    assert runtime_graph["ha_reader"] == set()
    assert "coordinator" not in runtime_graph["maintenance"]
    assert runtime_graph["twin_runtime"].isdisjoint(
        {"coordinator", "maintenance", "planning_runner", "execution_runner"}
    )

    # 4. Top-level integration/platform modules: zero telemetry/twin/calibration imports
    # and strict runtime/ allowlist ({coordinator, snapshot, status_formatting}).
    root_layer_violations: list[str] = []
    root_runtime_violations: list[str] = []
    for py_file in sorted(_PKG_DIR.glob("*.py")):
        nodes = parsed_sources.nodes(py_file)
        root_layer_violations.extend(
            _find_forbidden_imports(
                nodes, py_file.name, {"telemetry", "twin", "calibration"}
            )
        )
        for lineno, submod in _extract_root_runtime_submodules(nodes, runtime_pkg):
            if submod not in _ROOT_ALLOWED_RUNTIME_MODULES:
                root_runtime_violations.append(
                    f"{py_file.name}:{lineno} imports disallowed runtime.{submod}"
                )
    assert root_layer_violations == []
    assert root_runtime_violations == []

    # 5. Single-point sqlite3 exclusivity & package-wide zero numpy/scipy ban.
    sqlite_violations: list[str] = []
    numpy_scipy_violations: list[str] = []
    telemetry_db_imports_sqlite = False
    for py_file in sorted(_PKG_DIR.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(_PKG_DIR).as_posix()
        nodes = parsed_sources.nodes(py_file)
        sqlite_hits = _find_forbidden_imports(nodes, rel, {"sqlite3"})
        if rel == "telemetry/telemetry_db.py":
            telemetry_db_imports_sqlite = bool(sqlite_hits)
        else:
            sqlite_violations.extend(sqlite_hits)
        numpy_scipy_violations.extend(
            _find_forbidden_imports(nodes, rel, {"numpy", "scipy"})
        )

    assert telemetry_db_imports_sqlite is True
    assert sqlite_violations == []
    assert numpy_scipy_violations == []

    # 6. Pure-domain closed-loop simulator: zero runtime/telemetry/HA imports.
    tests_dir = Path(__file__).resolve().parent
    sim_violations: list[str] = []
    for sim_name in ("sim_harness.py", "test_closed_loop_sim.py"):
        sim_path = tests_dir / sim_name
        assert sim_path.is_file()
        sim_violations.extend(
            _find_forbidden_imports(
                parsed_sources.nodes(sim_path),
                f"tests/{sim_name}",
                {"runtime", "telemetry", "calibration", "homeassistant"},
            )
        )
    assert sim_violations == []


def _extract_calibration_import_targets(
    tree: ast.Module, py_file: Path
) -> list[tuple[int, str]]:
    """Return `(lineno, subtarget)` pairs importing `domain.calibration`."""
    pkg_root = "custom_components.betonbatterij"
    cal_pkg = f"{pkg_root}.domain.calibration"
    cur_pkg_parts = list(py_file.relative_to(_PKG_DIR).parts[:-1])
    hits: list[tuple[int, str]] = []

    def _classify(resolved: str) -> str | None:
        if resolved == cal_pkg:
            return "<package>"
        if resolved.startswith(f"{cal_pkg}."):
            return resolved[len(cal_pkg) + 1 :]
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                sub = _classify(alias.name)
                if sub is not None:
                    hits.append((node.lineno, sub))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                full_mod = node.module or ""
            else:
                full_cur = [*pkg_root.split("."), *cur_pkg_parts]
                up = node.level - 1
                if up > len(full_cur):
                    continue
                prefix = full_cur[: len(full_cur) - up]
                mod_parts = node.module.split(".") if node.module else []
                full_mod = ".".join([*prefix, *mod_parts])
            for alias in node.names:
                resolved = f"{full_mod}.{alias.name}" if full_mod else alias.name
                sub = _classify(resolved)
                if sub is not None:
                    hits.append((node.lineno, sub))
                elif (base_sub := _classify(full_mod)) is not None:
                    hits.append((node.lineno, base_sub))
    return hits


def test_single_point_calibration_isolation(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """Enforce calibration package allowlist and zero episode_bank refs in twin/boot."""
    cal_dir = _DOMAIN_DIR / "calibration"
    allowlist = {"runtime/maintenance.py", "telemetry/telemetry_export.py"}
    seen_allowlisted: set[str] = set()
    violations: list[str] = []

    for py_file in sorted(_PKG_DIR.rglob("*.py")):
        if "__pycache__" in py_file.parts or cal_dir in py_file.parents:
            continue
        rel = py_file.relative_to(_PKG_DIR).as_posix()
        targets = _extract_calibration_import_targets(
            parsed_sources.tree(py_file), py_file
        )
        if not targets:
            continue
        if rel not in allowlist:
            violations.extend(
                f"{rel}:{lineno} forbidden calibration import ({sub})"
                for lineno, sub in targets
            )
            continue
        seen_allowlisted.add(rel)
        if rel == "telemetry/telemetry_export.py":
            for lineno, sub in targets:
                if sub != "preprocessing" and not sub.startswith("preprocessing."):
                    violations.append(
                        f"{rel}:{lineno} may only import calibration.preprocessing, "
                        f"got {sub!r}"
                    )

    assert seen_allowlisted == allowlist
    assert violations == []

    ep_token_re = re.compile(r"episode_bank|SeasonalEpisodeBank")
    ep_targets = [
        *sorted(
            p
            for p in (_DOMAIN_DIR / "twin").rglob("*.py")
            if "__pycache__" not in p.parts
        ),
        _PKG_DIR / "runtime" / "bootstrap.py",
    ]
    ep_violations: list[str] = []
    for target in ep_targets:
        rel = target.relative_to(_PKG_DIR).as_posix()
        for line_no, line in enumerate(
            parsed_sources.text(target).splitlines(), start=1
        ):
            if match := ep_token_re.search(line):
                ep_violations.append(
                    f"{rel}:{line_no} references forbidden token {match.group(0)!r}"
                )
    assert ep_violations == []


def _ast_const_str(node: ast.AST | None) -> str | None:
    return (
        node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        else None
    )


def _check_non_actuator_async_call(node: ast.Call, rel: str) -> str | None:
    kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
    dom_val = _ast_const_str(
        node.args[0] if len(node.args) >= 1 else kw_map.get("domain")
    )
    svc_val = _ast_const_str(
        node.args[1] if len(node.args) >= 2 else kw_map.get("service")
    )
    if rel == "runtime/coordinator.py" and dom_val in ("input_boolean", "logbook"):
        return None
    if rel == "runtime/forecast_fetcher.py":
        ret_resp = kw_map.get("return_response")
        if isinstance(ret_resp, ast.Constant) and ret_resp.value is True:
            return None
        return (
            f"{rel}:{node.lineno} async_call must be read-only (return_response=True)"
        )
    return (
        f"{rel}:{node.lineno} forbidden services.async_call ({dom_val!r}, {svc_val!r})"
    )


def _check_non_actuator_file(nodes: Iterable[ast.AST], rel: str) -> list[str]:
    violations: list[str] = []
    for node in nodes:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "async_call"
            and (err := _check_non_actuator_async_call(node, rel)) is not None
        ):
            violations.append(err)
        if isinstance(node, ast.Tuple) and len(node.elts) >= 2:
            d_str = _ast_const_str(node.elts[0])
            s_str = _ast_const_str(node.elts[1])
            if (
                d_str is not None
                and s_str is not None
                and (
                    (d_str in ("climate", "water_heater") and s_str.startswith("set_"))
                    or (
                        d_str in ("switch", "water_heater")
                        and s_str.startswith("turn_")
                    )
                    or (d_str == "select" and s_str == "select_option")
                )
            ):
                violations.append(
                    f"{rel}:{node.lineno} forbidden tuple ({d_str!r}, {s_str!r})"
                )
    return violations


def test_single_point_actuator_exclusivity(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """Only `runtime/ha_actuator.py` writes heating/DHW/valve/AC actuators."""
    violations: list[str] = []
    actuators_has_async_call = False
    for py_file in sorted(_PKG_DIR.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(_PKG_DIR).as_posix()
        nodes = parsed_sources.nodes(py_file)
        if rel == "runtime/ha_actuator.py":
            actuators_has_async_call = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "async_call"
                for n in nodes
            )
            continue
        violations.extend(_check_non_actuator_file(nodes, rel))

    assert actuators_has_async_call is True
    assert violations == []


def test_single_point_states_reader_exclusivity(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """Only `runtime/ha_reader.py` and `telemetry/` historians access `.states`."""
    allowed_files = {
        "runtime/ha_reader.py",
        "telemetry/accumulator.py",
        "telemetry/backfill.py",
    }
    violations: list[str] = []
    ha_reader_uses_states = False
    for py_file in sorted(_PKG_DIR.rglob("*.py")):
        if "__pycache__" in py_file.parts or _DOMAIN_DIR in py_file.parents:
            continue
        rel = py_file.relative_to(_PKG_DIR).as_posix()
        state_nodes = [
            node
            for node in parsed_sources.nodes(py_file)
            if isinstance(node, ast.Attribute) and node.attr == "states"
        ]
        if rel == "runtime/ha_reader.py":
            ha_reader_uses_states = bool(state_nodes)
        elif rel not in allowed_files:
            violations.extend(
                f"{rel}:{node.lineno} forbidden '.states' ({ast.unparse(node)})"
                for node in state_nodes
            )

    assert ha_reader_uses_states is True
    assert violations == []


def test_direct_heishamon_control_and_active_control_failsafe(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """Direct 2-register HeishaMon control (no Z1/WH on/off) & failsafe switch."""
    assert not issubclass(switch_mod.BetonBatterijControlSwitch, RestoreEntity)
    assert control_contracts.RuntimePersistenceState().active_control is False
    active_desc = next(
        d for d in switch_mod.L2_SWITCH_DESCRIPTIONS if d.key == "actieve_sturing"
    )
    active_sw = switch_mod.BetonBatterijControlSwitch(
        SimpleNamespace(data=None),  # type: ignore[arg-type]
        "guard_entry",
        active_desc,
    )
    assert active_sw.is_on is False
    assert (
        house_config.HOUSE_ENTITIES.wp_heatpump_state_switch
        == "switch.panasonic_heat_pump_main_heatpump_state"
    )

    def _str_literals(expr: ast.AST | None) -> set[str]:
        if expr is None:
            return set()
        return {
            n.value
            for n in ast.walk(expr)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }

    tree = parsed_sources.tree(_PKG_DIR / "runtime" / "ha_actuator.py")
    service_specs: list[tuple[int, ast.AST | None, ast.AST | None, ast.AST | None]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Tuple) and len(node.elts) >= 2:
            payload = node.elts[2] if len(node.elts) >= 3 else None
            service_specs.append((node.lineno, node.elts[0], node.elts[1], payload))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("async_call", "_async_call")
        ):
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            dom_arg = node.args[0] if len(node.args) >= 1 else kw.get("domain")
            svc_arg = node.args[1] if len(node.args) >= 2 else kw.get("service")
            pay_arg = (
                node.args[2]
                if len(node.args) >= 3
                else kw.get("service_data") or kw.get("payload")
            )
            service_specs.append((node.lineno, dom_arg, svc_arg, pay_arg))

    violations: list[str] = []
    for lineno, dom_node, svc_node, payload_node in service_specs:
        dom_lits = _str_literals(dom_node)
        svc_lits = _str_literals(svc_node)
        if "water_heater" in dom_lits and svc_lits != {"set_temperature"}:
            violations.append(
                f"runtime/ha_actuator.py:{lineno} forbidden water_heater "
                f"service {sorted(svc_lits)}"
            )
        if "climate" in dom_lits and "set_hvac_mode" in svc_lits:
            payload_src = ast.unparse(payload_node) if payload_node is not None else ""
            if (
                "ac_kantoor_climate" not in payload_src
                and "ac_entity_id" not in payload_src
            ):
                violations.append(
                    f"runtime/ha_actuator.py:{lineno} forbidden non-AC "
                    "climate.set_hvac_mode"
                )

    assert violations == []


_PRIVACY_GENERIC_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "1wire_rom_hex",
        "28",
        re.compile(r"(?<![0-9a-f])28[0-9a-f]{14}(?![0-9a-f])"),
    ),
    (
        "esphome_mac_node",
        "esphome_" + "web_",
        re.compile(r"esphome_" + r"web_[0-9a-f]{6}"),
    ),
    (
        "sonoff_device_id",
        "100",
        re.compile(r"(?<![0-9a-f])(?:sonoff_)?100[0-9a-f]{7}(?![0-9a-f])"),
    ),
    (
        "non_neutral_room",
        "studeer" + "kamer",
        re.compile(r"(?<![a-z])" + r"studeer" + r"kamer(?![a-z])"),
    ),
)
_PRIVACY_COORD_RE = re.compile(
    r"(?<!\d)51\.(?!0{3,}\b)\d{3,}(?!\d)(?!\s*(?:°\s*C|deg\s*C|C\b|K\b))"
)
_PRIVACY_LAN_IP_RE = re.compile(
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3})\b"
)
_PII_TOKEN_RE = re.compile(r"[a-z]+")
_HW_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HW_IDENT_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_PII_DIGEST_CACHE: dict[str, bool] = {}
_HW_DIGEST_CACHE: dict[str, bool] = {}


def _is_forbidden_pii_token(token: str) -> bool:
    cached = _PII_DIGEST_CACHE.get(token)
    if cached is not None:
        return cached
    hit = (
        hashlib.sha256(f"bb-pii:{token}".encode()).hexdigest()
        in _FORBIDDEN_PII_TOKEN_DIGESTS
    )
    _PII_DIGEST_CACHE[token] = hit
    return hit


def _is_forbidden_hw_token(token: str) -> bool:
    cached = _HW_DIGEST_CACHE.get(token)
    if cached is not None:
        return cached
    hit = (
        hashlib.sha256(f"bb-hw:{token}".encode()).hexdigest()
        in _FORBIDDEN_HW_TOKEN_DIGESTS
    )
    _HW_DIGEST_CACHE[token] = hit
    return hit


def _scan_text_for_privacy_leaks(
    text: str, *, rel_label: str, check_coords_and_lan_ip: bool = False
) -> list[str]:
    """Scan a single text payload for forbidden PII, hardware IDs, or leaks."""
    lower_text = text.lower()
    active_patterns = [
        (cat, pat, True)
        for cat, needle, pat in _PRIVACY_GENERIC_PATTERNS
        if needle in lower_text and pat.search(lower_text)
    ]
    if check_coords_and_lan_ip:
        if "51." in text and _PRIVACY_COORD_RE.search(text):
            active_patterns.append(("precise_latitude", _PRIVACY_COORD_RE, False))
        if ("192.168." in text or "10." in text) and _PRIVACY_LAN_IP_RE.search(text):
            active_patterns.append(("private_lan_ip", _PRIVACY_LAN_IP_RE, False))

    ident_tokens = set(_HW_IDENT_TOKEN_RE.findall(lower_text))
    bad_hw = {tok for tok in ident_tokens if _is_forbidden_hw_token(tok)}
    alpha_tokens: set[str] = set()
    for tok in ident_tokens:
        if tok.isalpha():
            alpha_tokens.add(tok)
            continue
        for part in tok.split("_"):
            if not part:
                continue
            if _is_forbidden_hw_token(part):
                bad_hw.add(part)
            if part.isalpha():
                alpha_tokens.add(part)
            else:
                alpha_tokens.update(_PII_TOKEN_RE.findall(part))
    bad_pii = {tok for tok in alpha_tokens if _is_forbidden_pii_token(tok)}
    if not active_patterns and not bad_pii and not bad_hw:
        return []

    findings: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        lower = line.lower()
        for category, pattern, use_lower in active_patterns:
            if pattern.search(lower if use_lower else line):
                findings.append(f"{rel_label}:{line_no} matched {category}")
        if bad_pii and (set(_PII_TOKEN_RE.findall(lower)) & bad_pii):
            findings.append(f"{rel_label}:{line_no} matched forbidden_personal_name")
        if bad_hw:
            line_hw = set(_HW_ALNUM_TOKEN_RE.findall(lower)) | set(
                _HW_IDENT_TOKEN_RE.findall(lower)
            )
            if line_hw & bad_hw:
                findings.append(f"{rel_label}:{line_no} matched forbidden_hardware_id")
    return findings


def _collect_privacy_scan_targets(repo_root: Path) -> list[tuple[Path, bool]]:
    """Collect tracked `.py`, `.json`, and `.md` files with coordinate-check flags."""
    targets: list[tuple[Path, bool]] = []
    tree_specs = (
        (_PKG_DIR, True),
        (repo_root / "tests", False),
        (repo_root / "local_ha_test" / "scripts", True),
    )
    for directory, strict_coords in tree_specs:
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if (
                "__pycache__" not in path.parts
                and path.is_file()
                and path.suffix in (".py", ".json", ".md")
            ):
                targets.append((path, strict_coords))
    for md_dir in (repo_root, repo_root / "local_ha_test"):
        if md_dir.is_dir():
            targets.extend(
                (p, True) for p in sorted(md_dir.glob("*.md")) if p.is_file()
            )
    example_cfg = repo_root / "betonbatterij_local.example.json"
    if example_cfg.is_file():
        targets.append((example_cfg, True))
    return targets


def test_tracked_pii_and_hardware_id_scanner(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """Public HACS privacy guard: zero PII, hardware IDs, LAN IPs, or exact coords."""
    repo_root = Path(__file__).resolve().parents[1]
    synthetic_leaks = (
        f"sensor.owfs_28{'0' * 14}_temp\n"
        f"switch.{'esphome_' + 'web_a1b2c3'}_relay\n"
        f"switch.sonoff_100{'f' * 7}\n"
        f"automation.verwarming_{'studeer' + 'kamer'}_uit\n"
        "latitude = 51.4381\n"
    )
    assert (
        len(
            _scan_text_for_privacy_leaks(
                synthetic_leaks, rel_label="<synthetic>", check_coords_and_lan_ip=True
            )
        )
        >= 5
    )
    benign_temps = "dhw = 51.000 °C\nwarm = 51.234 °C\npeak = 51.500°C\nlat = 51.4\n"
    assert (
        _scan_text_for_privacy_leaks(
            benign_temps, rel_label="<benign>", check_coords_and_lan_ip=True
        )
        == []
    )

    targets = _collect_privacy_scan_targets(repo_root)
    assert targets
    findings = [
        hit
        for file_path, strict_coords in targets
        for hit in _scan_text_for_privacy_leaks(
            parsed_sources.text(file_path),
            rel_label=file_path.relative_to(repo_root).as_posix(),
            check_coords_and_lan_ip=strict_coords,
        )
    ]
    assert findings == [], "Privacy/hardware-ID violations:\n" + "\n".join(findings)


def test_ast_typing_and_import_hygiene_guards(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """Zero untyped `getattr(..., 'last_*'|twin)` or `except ImportError` HA stubs."""
    violations: list[str] = []

    # 1. Platforms & diagnostics: zero `getattr(..., 'last_*')`
    for rel in (*_ALL_HA_PLATFORM_FILES, "diagnostics.py"):
        for node in parsed_sources.nodes(_PKG_DIR / rel):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and (arg := _ast_const_str(node.args[1])) is not None
                and arg.startswith("last_")
            ):
                violations.append(f"{rel}:{node.lineno} uses getattr(..., {arg!r})")

    # 2. Domain: zero `getattr(twin, ...)`
    for py_file in sorted(_DOMAIN_DIR.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(_DOMAIN_DIR).as_posix()
        for node in parsed_sources.nodes(py_file):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and node.args
                and (
                    (
                        isinstance(node.args[0], ast.Name)
                        and "twin" in node.args[0].id.lower()
                    )
                    or (
                        isinstance(node.args[0], ast.Attribute)
                        and "twin" in node.args[0].attr.lower()
                    )
                )
            ):
                violations.append(
                    f"domain/{rel}:{node.lineno} uses {ast.unparse(node)}"
                )

    # 3. config_flow.py: zero `except ImportError` HA fallback stubs
    for node in parsed_sources.nodes(_PKG_DIR / "config_flow.py"):
        if isinstance(node, ast.ExceptHandler):
            err_types = (
                [node.type]
                if isinstance(node.type, ast.Name)
                else list(node.type.elts)
                if isinstance(node.type, ast.Tuple)
                else []
            )
            if node.type is None or any(
                isinstance(el, ast.Name)
                and el.id in ("ImportError", "ModuleNotFoundError")
                for el in err_types
            ):
                violations.append(
                    f"config_flow.py:{node.lineno} catches ImportError stub"
                )

    assert violations == []


def test_no_raw_asyncio_task_creation_in_production(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """Production code must spawn background tasks via HA's config entry API."""
    forbidden_calls = {"create_task", "ensure_future"}
    violations: list[str] = []
    for py_file in sorted(_PKG_DIR.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(_PKG_DIR).as_posix()
        for node in parsed_sources.nodes(py_file):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                if node.module == "asyncio" or node.module.startswith("asyncio."):
                    for alias in node.names:
                        if alias.name in forbidden_calls:
                            violations.append(
                                f"{rel}:{node.lineno} imports "
                                f"{node.module}.{alias.name}"
                            )
                continue
            if not isinstance(node, ast.Call):
                continue
            func_name: str | None = None
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id
            if func_name in forbidden_calls:
                violations.append(f"{rel}:{node.lineno} calls {ast.unparse(node.func)}")

    assert violations == []


def test_hassfest_translations_parity_and_no_title_placeholders() -> None:
    """Hassfest title placeholder check + exact strings/en/nl translation parity."""
    strings_bytes = (_PKG_DIR / "strings.json").read_bytes()
    en_bytes = (_PKG_DIR / "translations" / "en.json").read_bytes()
    nl_bytes = (_PKG_DIR / "translations" / "nl.json").read_bytes()
    assert strings_bytes == en_bytes

    en_data = json.loads(en_bytes.decode("utf-8"))
    nl_data = json.loads(nl_bytes.decode("utf-8"))

    def _assert_same_key_tree(
        left: Mapping[str, Any], right: Mapping[str, Any], path: str = ""
    ) -> None:
        assert set(left.keys()) == set(right.keys()), f"Key mismatch at {path or '/'}"
        for key, left_val in left.items():
            right_val = right[key]
            sub = f"{path}.{key}" if path else key
            if isinstance(left_val, Mapping) and isinstance(right_val, Mapping):
                _assert_same_key_tree(left_val, right_val, sub)
            else:
                assert isinstance(left_val, str), sub
                assert isinstance(right_val, str), sub

    _assert_same_key_tree(en_data, nl_data)

    placeholder_re = re.compile(r"\{[^{}]+\}")
    for label, payload in (("en.json", en_data), ("nl.json", nl_data)):
        for section in ("config", "options"):
            for step_id, step_body in payload.get(section, {}).get("step", {}).items():
                title = str(step_body.get("title", ""))
                assert not placeholder_re.search(title), (
                    f"{label} {section}.step.{step_id}.title={title!r}"
                )


def test_vulture_exemptions_are_strictly_scoped(
    parsed_sources: _ParsedSourceCache,
) -> None:
    """Enforce exact Vulture exemption files, no domain leaks, and no stale names."""
    tests_dir = Path(__file__).resolve().parent
    allowed_files = {
        "vulture_exemptions_ha_apis.py",
        "vulture_exemptions_pytest.py",
        "vulture_exemptions_serialized_fields.py",
    }
    found_files = {
        p.relative_to(tests_dir).as_posix()
        for p in tests_dir.rglob("*vulture*")
        if "__pycache__" not in p.parts
    }
    assert found_files == allowed_files

    exempted_by_file: dict[str, list[str]] = {}
    all_exempted: list[str] = []
    for filename in sorted(allowed_files):
        nodes = parsed_sources.nodes(tests_dir / filename)
        wildcards = [
            alias.name
            for node in nodes
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if alias.name == "*"
        ]
        assert wildcards == [], f"{filename} has wildcard import"
        names = [
            node.attr
            for node in nodes
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
        ]
        assert names, f"{filename} is empty"
        assert len(names) == len(set(names)), f"{filename} has duplicate entries"
        exempted_by_file[filename] = names
        all_exempted.extend(names)

    assert len(all_exempted) == len(set(all_exempted)), (
        "Duplicate entries across Vulture exemption files"
    )

    domain_defs: set[str] = set()
    domain_class_fields: set[str] = set()
    for py_file in sorted(_DOMAIN_DIR.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        for node in parsed_sources.nodes(py_file):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                domain_defs.add(node.name)
            elif isinstance(node, ast.Assign):
                domain_defs.update(
                    t.id for t in node.targets if isinstance(t, ast.Name)
                )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                domain_defs.add(node.target.id)
        for node in parsed_sources.nodes(py_file):
            if isinstance(node, ast.ClassDef):
                domain_class_fields.update(
                    stmt.target.id
                    for stmt in node.body
                    if isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                )

    non_domain_exemptions = set(
        exempted_by_file["vulture_exemptions_ha_apis.py"]
    ) | set(exempted_by_file["vulture_exemptions_pytest.py"])
    assert non_domain_exemptions.isdisjoint(domain_defs), (
        "HA/pytest Vulture exemptions leaked into domain/: "
        f"{sorted(non_domain_exemptions & domain_defs)}"
    )

    defined_everywhere = set(domain_defs)
    exemption_paths = {tests_dir / name for name in allowed_files}
    scan_files = [
        p
        for root in (_PKG_DIR, tests_dir)
        for p in sorted(root.rglob("*.py"))
        if "__pycache__" not in p.parts and p not in exemption_paths
    ]
    for py_file in scan_files:
        for node in parsed_sources.nodes(py_file):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined_everywhere.add(node.name)
            elif isinstance(node, ast.Assign):
                defined_everywhere.update(
                    t.id for t in node.targets if isinstance(t, ast.Name)
                )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined_everywhere.add(node.target.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                defined_everywhere.add(node.attr)
            elif isinstance(node, ast.arg):
                defined_everywhere.add(node.arg)

    stale = sorted(set(all_exempted) - defined_everywhere)
    assert stale == [], f"Stale Vulture exemptions not defined anywhere: {stale}"

    serialized_fields = set(exempted_by_file["vulture_exemptions_serialized_fields.py"])
    assert serialized_fields <= domain_class_fields, (
        "Serialized-field exemptions missing from domain/ class fields: "
        f"{sorted(serialized_fields - domain_class_fields)}"
    )
