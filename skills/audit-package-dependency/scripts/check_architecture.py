"""Check Python import architecture and return 0 for clean or 1 for findings."""

import argparse
import ast
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analyze_dependencies import Module, discover_modules, import_base, read_rules

EXCLUDED_DIRECTORIES = [".venv", ".git", "__pycache__", "output", ".pytest_cache", ".agents", "tests", "skills"]


@dataclass(frozen=True)
class Dependency:
    """A direct import and its source and target locations."""

    source: str
    target: str
    source_line: int
    target_line: int


def definition_line(module: Module, name: str | None) -> int:
    """Find a top-level imported definition, or use the module entry."""
    if not name:
        return 1
    for statement in module.tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if statement.name == name:
                return statement.lineno
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            if any((alias.asname or alias.name.split(".")[0]) == name for alias in statement.names):
                return statement.lineno
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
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


def collect_dependencies(
    modules: dict[str, Module],
    root: Path,
) -> tuple[list[Dependency], list[str]]:
    """Collect project imports and report unresolved local imports."""
    roots = {name.split(".")[0] for name in modules}
    dependencies = []
    errors = []
    for source in modules.values():
        for node in ast.walk(source.tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for target, symbol in import_targets(node, source, modules, root):
                if target == source.name:
                    continue
                if target not in modules:
                    if target.split(".")[0] in roots or isinstance(node, ast.ImportFrom) and node.level:
                        errors.append(f"{source.path} ({node.lineno}) -> {target} (unresolved local import)")
                    continue
                dependencies.append(
                    Dependency(source.name, target, node.lineno, definition_line(modules[target], symbol))
                )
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


def _check_forbidden_dependencies(dependencies: list[Dependency], rules: dict[str, Any]) -> list[Dependency]:
    """Return dependencies matching any configured forbidden_dependencies rule."""
    forbidden_rules = rules.get("forbidden_dependencies", [])
    violations: list[Dependency] = []
    for edge in dependencies:
        for rule in forbidden_rules:
            if re.search(rule["source"], edge.source) and re.search(rule["target"], edge.target):
                violations.append(edge)
                break
    return violations


def _check_module_banned_imports(module: Module, banned_roots: set[str]) -> list[str]:
    """Find imports whose top-level package appears in banned_roots."""
    violations: list[str] = []
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned_roots:
                    violations.append(f"{module.path} ({node.lineno}): banned import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in banned_roots:
                violations.append(f"{module.path} ({node.lineno}): banned import '{node.module}'")
    return violations


def _check_single_orchestration_rule(module: Module, rule: dict[str, Any]) -> list[str]:
    """Check one orchestration-only module for compute imports, writes, and branches."""
    violations = _check_module_banned_imports(module, set(rule.get("banned_imports", [])))
    if rule.get("forbid_subscript_writes", False):
        for node in ast.walk(module.tree):
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                violations.append(f"{module.path} ({node.lineno}): subscript mutation not allowed")
    if rule.get("forbid_branches_in_function", False):
        fn_name = rule.get("function")
        target_fn = next(
            (n for n in module.tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name),
            None,
        )
        if target_fn is None:
            violations.append(f"{module.path} (1): required orchestration function '{fn_name}' not found")
        else:
            for node in ast.walk(target_fn):
                if isinstance(node, (ast.If, ast.IfExp)):
                    violations.append(
                        f"{module.path} ({node.lineno}): {type(node).__name__} branch inside '{fn_name}()'"
                    )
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
        findings["Forbidden dependencies"] = _check_forbidden_dependencies(dependencies, rules)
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
                print(f"\n[{category.upper()}]")
                if isinstance(item, str):
                    print(item)
                    continue
                for edge in item if isinstance(item, list) else [item]:
                    print(format_edge(edge, modules))
                    if category == "Unclassified dependencies":
                        missing = [name for name in (edge.source, edge.target) if modules[name].tier is None]
                        print(f"  Missing tier: {', '.join(missing)}")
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
