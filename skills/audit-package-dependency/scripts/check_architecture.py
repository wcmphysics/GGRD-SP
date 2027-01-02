"""Check Python import architecture and return 0 for clean or 1 for findings."""

import argparse
import ast
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analyze_dependencies import Module, discover_modules, forbidden_reason, import_base, read_rules

EXCLUDED_DIRECTORIES = [".venv", ".git", "__pycache__", "output", ".pytest_cache", ".agents", "tests", "skills"]


@dataclass(frozen=True)
class Dependency:
    """A direct import and its source and target locations."""

    source: str
    target: str
    source_line: int
    target_line: int


def _statement_defines_name(statement: ast.stmt, name: str) -> bool:
    """Return True if a top-level AST statement binds name."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return statement.name == name
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return any((alias.asname or alias.name.split(".")[0]) == name for alias in statement.names)
    if isinstance(statement, (ast.Assign, ast.AnnAssign)):
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        return any(isinstance(target, ast.Name) and target.id == name for target in targets)
    return False


def definition_line(module: Module, name: str | None) -> int:
    """Find a top-level imported definition, or use the module entry."""
    if not name:
        return 1
    for statement in module.tree.body:
        if _statement_defines_name(statement, name):
            return statement.lineno
    return 1


def resolve_absolute(name: str, source: Module, modules: dict[str, Module], root: Path) -> str:
    """Resolve the checker's sibling helper when the checker runs directly."""
    if name in modules or (root / source.path).resolve() != Path(__file__).resolve():
        return name
    parent = source.name.rpartition(".")[0]
    candidate = f"{parent}.{name}" if parent else name
    return candidate if candidate in modules else name


def import_targets(
    node: ast.Import | ast.ImportFrom, source: Module, modules: dict[str, Module], root: Path
) -> Iterator[tuple[str, str | None]]:
    """Yield the direct module target and optional imported symbol."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield resolve_absolute(alias.name, source, modules, root), None
        return
    base = import_base(node, source)
    if not node.level:
        base = resolve_absolute(base, source, modules, root)
    for alias in node.names:
        candidate = f"{base}.{alias.name}"
        if candidate in modules:
            yield candidate, None
        else:
            yield base, alias.name if alias.name != "*" else None


def _classify_import_target(
    source: Module,
    node: ast.Import | ast.ImportFrom,
    target_symbol: tuple[str, str | None],
    modules: dict[str, Module],
    roots: set[str],
) -> tuple[Dependency | None, str | None]:
    """Return a resolved Dependency or an unresolved-local-import error message."""
    target, symbol = target_symbol
    if target == source.name:
        return None, None
    if target in modules:
        return Dependency(source.name, target, node.lineno, definition_line(modules[target], symbol)), None
    is_relative = isinstance(node, ast.ImportFrom) and bool(node.level)
    if target.split(".")[0] in roots or is_relative:
        return None, f"{source.path} ({node.lineno}) -> {target} (unresolved local import)"
    return None, None


def _collect_module_dependencies(
    source: Module,
    modules: dict[str, Module],
    roots: set[str],
    root: Path,
) -> tuple[list[Dependency], list[str]]:
    """Collect outgoing local dependencies and unresolved imports for one module."""
    dependencies: list[Dependency] = []
    errors: list[str] = []
    for node in ast.walk(source.tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for target_symbol in import_targets(node, source, modules, root):
            dep, err = _classify_import_target(source, node, target_symbol, modules, roots)
            if dep is not None:
                dependencies.append(dep)
            elif err is not None:
                errors.append(err)
    return dependencies, errors


def collect_dependencies(
    modules: dict[str, Module],
    root: Path,
) -> tuple[list[Dependency], list[str]]:
    """Collect project imports and report unresolved local imports."""
    roots = {name.split(".")[0] for name in modules}
    dependencies: list[Dependency] = []
    errors: list[str] = []
    for source in modules.values():
        mod_deps, mod_errors = _collect_module_dependencies(source, modules, roots, root)
        dependencies.extend(mod_deps)
        errors.extend(mod_errors)
    ordered = sorted(set(dependencies), key=lambda edge: (edge.source, edge.source_line, edge.target, edge.target_line))
    return ordered, sorted(set(errors))


def cycle_paths(adjacency: dict[str, set[str]]) -> list[list[str]]:
    """Find deterministic cycle witnesses using iterative depth-first search."""
    finished: set[str] = set()
    active: dict[str, int] = {}
    path: list[str] = []
    cycles = []
    for root in sorted(adjacency):
        if root in finished:
            continue
        path.append(root)
        active[root] = 0
        stack = [iter(sorted(adjacency.get(root, set())))]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                finished.add(path[-1])
                del active[path.pop()]
                stack.pop()
            elif child in active:
                cycles.append([*path[active[child] :], child])
            elif child not in finished:
                active[child] = len(path)
                path.append(child)
                stack.append(iter(sorted(adjacency.get(child, set()))))
    return cycles


def package(name: str) -> str:
    """Return the top-level package or standalone module name."""
    return name.split(".")[0]


def _check_forbidden_dependencies(
    dependencies: list[Dependency],
    modules: dict[str, Module],
    rules: dict[str, Any],
) -> list[Dependency]:
    """Return dependencies matching any configured forbidden_dependencies rule."""
    return [
        edge
        for edge in dependencies
        if forbidden_reason(modules[edge.source], modules.get(edge.target), rules) is not None
    ]


def _extract_imported_names(node: ast.AST) -> list[str]:
    """Return top-level imported module names from Import or ImportFrom nodes."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module]
    return []


def _check_module_banned_imports(module: Module, banned_roots: set[str]) -> list[str]:
    """Find imports whose top-level package appears in banned_roots."""
    violations: list[str] = []
    for node in ast.walk(module.tree):
        for name in _extract_imported_names(node):
            if name.split(".")[0] in banned_roots:
                violations.append(f"{module.path} ({getattr(node, 'lineno', 1)}): banned import '{name}'")
    return violations


def _check_forbidden_branches(module: Module, fn_name: Any) -> list[str]:
    """Check that the named orchestration function contains no If/IfExp nodes."""
    target_fn = next(
        (n for n in module.tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name),
        None,
    )
    if target_fn is None:
        return [f"{module.path} (1): required orchestration function '{fn_name}' not found"]
    return [
        f"{module.path} ({node.lineno}): {type(node).__name__} branch inside '{fn_name}()'"
        for node in ast.walk(target_fn)
        if isinstance(node, (ast.If, ast.IfExp))
    ]


def _check_single_orchestration_rule(module: Module, rule: dict[str, Any]) -> list[str]:
    """Check one orchestration-only module for compute imports, writes, and branches."""
    violations = _check_module_banned_imports(module, set(rule.get("banned_imports", [])))
    if rule.get("forbid_subscript_writes", False):
        violations.extend(
            f"{module.path} ({node.lineno}): subscript mutation not allowed"
            for node in ast.walk(module.tree)
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del))
        )
    if rule.get("forbid_branches_in_function", False):
        violations.extend(_check_forbidden_branches(module, rule.get("function")))
    return violations


def check_orchestration_purity(modules: dict[str, Module], rules: dict[str, Any]) -> list[str]:
    """Run all configured orchestration_only_modules AST purity rules."""
    violations: list[str] = []
    for rule in rules.get("orchestration_only_modules", []):
        module = modules.get(rule["module"])
        if module is not None:
            violations.extend(_check_single_orchestration_rule(module, rule))
    return violations


def check_architecture(
    modules: dict[str, Module],
    dependencies: list[Dependency],
    rules: dict[str, Any] | None = None,
) -> dict[str, list]:
    """Check tier ordering, schema isolation, forbidden deps, purity, and cycles."""
    findings: dict[str, list] = {
        "Tier violations": [],
        "Module cycles": [],
        "Package cycles": [],
        "Schema violations": [],
        "Unclassified dependencies": [],
        "Forbidden dependencies": [],
        "Orchestration purity violations": [],
    }
    module_graph: dict[str, set[str]] = {}
    package_graph: dict[str, set[str]] = {}
    module_edges: dict[tuple[str, str], Dependency] = {}
    package_edges: dict[tuple[str, str], Dependency] = {}
    for edge in dependencies:
        source, target = modules[edge.source], modules[edge.target]
        source_package, target_package = package(edge.source), package(edge.target)
        module_graph.setdefault(edge.source, set()).add(edge.target)
        module_edges.setdefault((edge.source, edge.target), edge)
        if source_package == target_package:
            continue
        package_graph.setdefault(source_package, set()).add(target_package)
        package_edges.setdefault((source_package, target_package), edge)
        if source_package == "schemas":
            findings["Schema violations"].append(edge)
        if source.tier is None or target.tier is None:
            findings["Unclassified dependencies"].append(edge)
        elif target.tier <= source.tier:
            findings["Tier violations"].append(edge)
    if rules is not None:
        findings["Forbidden dependencies"] = _check_forbidden_dependencies(dependencies, modules, rules)
        findings["Orchestration purity violations"] = check_orchestration_purity(modules, rules)
    findings["Module cycles"] = [
        [module_edges[pair] for pair in zip(cycle, cycle[1:], strict=False)] for cycle in cycle_paths(module_graph)
    ]
    findings["Package cycles"] = [
        [package_edges[pair] for pair in zip(cycle, cycle[1:], strict=False)] for cycle in cycle_paths(package_graph)
    ]
    return findings


def format_edge(edge: Dependency, modules: dict[str, Module]) -> str:
    """Format an import with source and target file locations."""
    source, target = modules[edge.source], modules[edge.target]
    return f"{source.path} ({edge.source_line}) -> {target.path} ({edge.target_line})"


def _print_finding_item(category: str, item: Any, modules: dict[str, Module]) -> None:
    """Print one architecture finding entry with optional missing-tier details."""
    print(f"\n[{category.upper()}]")
    if isinstance(item, str):
        print(item)
        return
    edges = item if isinstance(item, list) else [item]
    for edge in edges:
        print(format_edge(edge, modules))
        if category == "Unclassified dependencies":
            missing = [name for name in (edge.source, edge.target) if modules[name].tier is None]
            print(f"  Missing tier: {', '.join(missing)}")


def print_report(findings: dict[str, list], errors: list[str], modules: dict[str, Module]) -> int:
    """Print findings and return the corresponding process exit code."""
    failed = bool(errors) or any(findings.values())
    print(f"Architecture check {'FAILED' if failed else 'PASSED'}")
    for category, items in findings.items():
        print(f"{category}: {len(items)}")
    print(f"Import errors: {len(errors)}")
    if failed:
        for category, items in findings.items():
            for item in items:
                _print_finding_item(category, item, modules)
        for error in errors:
            print(f"\n[IMPORT ERROR]\n{error}")
    code = int(failed)
    print(f"Exit code: {code}")
    return code


def main() -> int:
    """Run the architecture checker without generating graph artifacts."""
    default_rules = Path(__file__).resolve().parent.parent / "assets" / "ggrd_sp_rules.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Python import root")
    parser.add_argument("--rules", type=Path, default=default_rules, help="Tier rules JSON")
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        if not root.is_dir():
            raise ValueError(f"Invalid root {root}: expected an existing directory")
        rules = read_rules(args.rules)
        rules["exclude_directories"] = sorted(set(EXCLUDED_DIRECTORIES) | set(rules.get("exclude_directories", [])))
        modules = discover_modules(root, rules)
        dependencies, errors = collect_dependencies(modules, root)
        return print_report(check_architecture(modules, dependencies, rules), errors, modules)
    except (OSError, ValueError, SyntaxError, re.error) as error:
        print(f"Architecture check FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
