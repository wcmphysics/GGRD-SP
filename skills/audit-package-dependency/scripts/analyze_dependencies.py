"""Build a static Python dependency graph and an optional standalone HTML view."""

import argparse
import ast
import builtins
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Module:
    """A Python file and its parsed syntax tree."""

    name: str
    path: str
    is_package: bool
    tree: ast.Module
    tier: int | None = None
    label: str = "Unclassified"


@dataclass
class Scope:
    """Lexical bindings for a module, class, or function."""

    parent: "Scope | None"
    kind: str
    name: str
    bindings: dict[str, str | None] = field(default_factory=dict)


def read_rules(path: Path) -> dict[str, Any]:
    """Read and validate ordered tier rules."""
    rules = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rules, dict) or not isinstance(rules.get("tiers"), list) or not rules["tiers"]:
        raise ValueError(f"Invalid rules in {path}: expected a nonempty tiers list")
    for rule in rules["tiers"]:
        validate_tier_rule(rule, path)
    excluded = rules.get("exclude_directories", [])
    if not isinstance(excluded, list) or not all(isinstance(item, str) for item in excluded):
        raise ValueError(f"Invalid exclusions in {path}: expected a list of directory names")
    forbidden = rules.get("forbidden_dependencies", [])
    if not isinstance(forbidden, list):
        raise ValueError(f"Invalid forbidden dependencies in {path}: expected a list")
    for rule in forbidden:
        if not isinstance(rule, dict) or not all(
            isinstance(rule.get(key), str) for key in ("source", "target", "reason")
        ):
            raise ValueError(f"Invalid forbidden dependency {rule} in {path}: expected source, target and reason")
        re.compile(rule["source"])
        re.compile(rule["target"])
    orchestration_rules = rules.get("orchestration_only_modules", [])
    if not isinstance(orchestration_rules, list):
        raise ValueError(f"Invalid orchestration_only_modules in {path}: expected a list")
    for rule in orchestration_rules:
        validate_orchestration_rule(rule, path)
    return rules


def validate_orchestration_rule(rule: Any, path: Path) -> None:
    """Validate one orchestration-only module purity rule."""
    if not isinstance(rule, dict) or not isinstance(rule.get("module"), str):
        raise ValueError(f"Invalid orchestration rule {rule} in {path}: expected object with string module")
    if "function" in rule and not isinstance(rule["function"], str):
        raise ValueError(f"Invalid orchestration rule {rule} in {path}: function must be a string")
    banned = rule.get("banned_imports", [])
    if not isinstance(banned, list) or not all(isinstance(item, str) for item in banned):
        raise ValueError(f"Invalid orchestration rule {rule} in {path}: banned_imports must be a list of strings")
    for flag in ("forbid_subscript_writes", "forbid_branches_in_function"):
        if flag in rule and not isinstance(rule[flag], bool):
            raise ValueError(f"Invalid orchestration rule {rule} in {path}: {flag} must be a boolean")


def validate_tier_rule(rule: Any, path: Path) -> None:
    """Validate one tier mapping and its regular expression."""
    if not isinstance(rule, dict):
        raise ValueError(f"Invalid tier {rule} in {path}: expected an object")
    if not isinstance(rule.get("tier"), int) or isinstance(rule["tier"], bool) or rule["tier"] < 0:
        raise ValueError(f"Invalid tier {rule} in {path}: expected a nonnegative integer")
    if not isinstance(rule.get("label"), str) or not isinstance(rule.get("pattern"), str):
        raise ValueError(f"Invalid rule {rule} in {path}: expected pattern and label strings")
    re.compile(rule["pattern"])


def classify_module(name: str, rules: dict[str, Any]) -> tuple[int | None, str]:
    """Return the first matching tier and label."""
    for rule in rules["tiers"]:
        if re.search(rule["pattern"], name):
            return rule["tier"], rule["label"]
    return None, "Unclassified"


def classify_package(name: str, rules: dict[str, Any]) -> tuple[int | None, str]:
    """Classify a module by its containing top-level package tier."""
    return classify_module(name.split(".")[0], rules)


def module_name(path: Path) -> str:
    """Convert a root-relative Python path into its import name."""
    parts = list(path.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def raise_walk_error(error: OSError) -> None:
    """Stop scanning when a directory cannot be read."""
    raise error


def discover_modules(root: Path, rules: dict[str, Any]) -> dict[str, Module]:
    """Parse project Python files without importing or executing them."""
    modules: dict[str, Module] = {}
    excluded = {".git", ".venv", "__pycache__", *rules.get("exclude_directories", [])}
    for directory, directories, files in os.walk(root, onerror=raise_walk_error):
        directories[:] = sorted(name for name in directories if name not in excluded)
        for filename in sorted(files):
            if not filename.endswith(".py"):
                continue
            path = Path(directory) / filename
            relative = path.relative_to(root)
            name = module_name(relative)
            if not name:
                raise ValueError(f"Cannot name root package file {relative}: choose its parent as the root")
            if name in modules:
                raise ValueError(f"Duplicate module {name}: {relative} and {modules[name].path}")
            try:
                tree = ast.parse(path.read_bytes(), filename=str(relative))
            except SyntaxError as error:
                raise ValueError(f"Cannot parse {relative}:{error.lineno}: {error.msg}") from error
            tier, label = classify_package(name, rules)
            modules[name] = Module(name, relative.as_posix(), filename == "__init__.py", tree, tier, label)
    return modules


def import_base(node: ast.ImportFrom, module: Module) -> str:
    """Resolve the base of an absolute or package-relative import."""
    if not node.level:
        return node.module or ""
    package = module.name if module.is_package else module.name.rpartition(".")[0]
    parts = package.split(".") if package else []
    if node.level > len(parts):
        raise ValueError(f"Invalid relative import in {module.path}:{node.lineno}: level {node.level}")
    prefix = parts[: len(parts) - node.level + 1]
    return ".".join([*prefix, *([node.module] if node.module else [])])


class ScopedVisitor(ast.NodeVisitor):
    """Visit definitions with their bodies in the appropriate lexical scope."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Visit a function definition."""
        self.visit_definition(node, "function")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Visit an asynchronous function definition."""
        self.visit_definition(node, "function")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Visit a class definition."""
        self.visit_definition(node, "class")

    def visit_definition(self, node: Any, kind: str) -> None:
        """Visit expressions in the outer scope and statements in the inner scope."""
        for decorator in node.decorator_list:
            self.visit(decorator)
        if kind == "function":
            self.visit(node.args)
            if node.returns:
                self.visit(node.returns)
        else:
            for expression in [*node.bases, *node.keywords]:
                self.visit(expression)
        self.enter_scope(node, kind)
        for statement in node.body:
            self.visit(statement)
        self.leave_scope()

    def enter_scope(self, node: Any, kind: str) -> None:
        """Enter a definition scope."""
        raise NotImplementedError

    def leave_scope(self) -> None:
        """Return to the enclosing scope."""
        raise NotImplementedError


class BindingCollector(ScopedVisitor):
    """Collect lexical bindings before resolving calls."""

    def __init__(self, module: Module, modules: dict[str, Module]) -> None:
        """Initialize the module scope and definition scopes."""
        self.module = module
        self.modules = modules
        self.root = Scope(None, "module", "")
        self.current = self.root
        self.scopes: dict[ast.AST, Scope] = {}
        self.imports: list[tuple[str, ast.AST, str, str]] = []

    def enter_scope(self, node: Any, kind: str) -> None:
        """Register a definition and its scope."""
        self.current.bindings[node.name] = "@local"
        name = ".".join(filter(None, [self.current.name, node.name]))
        scope = Scope(self.current, kind, name)
        if kind == "function":
            arguments = node.args
            parameters = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
            parameters.extend(arg for arg in (arguments.vararg, arguments.kwarg) if arg is not None)
            scope.bindings.update({arg.arg: None for arg in parameters})
        self.scopes[node] = scope
        self.current = scope

    def leave_scope(self) -> None:
        """Return to the parent scope."""
        if self.current.parent is not None:
            self.current = self.current.parent

    def visit_Name(self, node: ast.Name) -> None:
        """Track assignments that can shadow imported names."""
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.current.bindings[node.id] = None

    def visit_Import(self, node: ast.Import) -> None:
        """Record direct imports and their local names."""
        for alias in node.names:
            binding = alias.asname or alias.name.split(".")[0]
            self.current.bindings[binding] = alias.name if alias.asname else binding
            self.imports.append((alias.name, node, self.current.name, alias.name))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Record from-imports and distinguish imported submodules."""
        base = import_base(node, self.module)
        for alias in node.names:
            candidate = f"{base}.{alias.name}"
            target = candidate if candidate in self.modules else base
            if alias.name != "*":
                self.current.bindings[alias.asname or alias.name] = candidate
            symbol = candidate if alias.name != "*" else f"{base}.*"
            self.imports.append((target, node, self.current.name, symbol))


def lookup_binding(name: str, scope: Scope) -> str | None:
    """Find a binding using Python's function and class scope boundaries."""
    current: Scope | None = scope
    while current is not None:
        if name in current.bindings:
            return current.bindings[name]
        parent = current.parent
        if current.kind == "function" and parent and parent.kind == "class":
            parent = parent.parent
        current = parent
    return None


def dotted_name(node: ast.expr) -> str | None:
    """Return a dotted identifier, or None for dynamic expressions."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else None
    return None


def find_module(reference: str, modules: dict[str, Module]) -> tuple[str | None, str]:
    """Find the longest project module prefix of a dotted reference."""
    parts = reference.split(".")
    for length in range(len(parts), 0, -1):
        prefix = ".".join(parts[:length])
        if prefix in modules:
            return prefix, ".".join(parts[length:])
    return None, reference


def resolve_reference(reference: str, collectors: dict[str, BindingCollector]) -> str | None:
    """Resolve imported re-exports to a project module when possible."""
    seen = set()
    modules = next(iter(collectors.values())).modules if collectors else {}
    while reference not in seen:
        seen.add(reference)
        target, remainder = find_module(reference, modules)
        if target is None:
            return None
        if not remainder:
            return target
        name, _, suffix = remainder.partition(".")
        binding = collectors[target].root.bindings.get(name)
        if not binding or binding == "@local":
            return target
        reference = f"{binding}.{suffix}" if suffix else binding
    return None


def has_path(graph: dict[str, set[str]], start: str, goal: str) -> bool:
    """Return True when goal is reachable from start in a directed graph."""
    visited: set[str] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current == goal:
            return True
        if current in visited:
            continue
        visited.add(current)
        stack.extend(graph.get(current, ()))
    return False


def build_import_graph(collectors: dict[str, BindingCollector], modules: dict[str, Module]) -> dict[str, set[str]]:
    """Build directed graph of direct intra-package module imports."""
    graph: dict[str, set[str]] = {}
    for name, collector in collectors.items():
        source_package = name.split(".")[0]
        for target, _, _, _ in collector.imports:
            if target in modules and target != name and target.split(".")[0] == source_package:
                graph.setdefault(name, set()).add(target)
    return graph


def forbidden_reason(source: Module, target: Module | None, rules: dict[str, Any]) -> str | None:
    """Return explicit forbidden-dependency reason, or None if unmatched."""
    if target is None:
        return None
    for rule in rules.get("forbidden_dependencies", []):
        if re.search(rule["source"], source.name) and re.search(rule["target"], target.name):
            return rule["reason"]
    return None


def edge_status(
    source: Module, target: Module | None, rules: dict[str, Any], in_cycle: bool = False
) -> tuple[str, str]:
    """Classify dependencies using package boundaries, cycles, and tier ordering."""
    reason = forbidden_reason(source, target, rules)
    if reason is not None:
        return "violation", reason
    if target is None:
        return "warning", "Local dependency has an unknown module or tier"
    if source.name == target.name:
        return "allowed", "Within the same module"
    if source.name.split(".")[0] == target.name.split(".")[0]:
        if in_cycle:
            return "violation", "Intra-package import cycle"
        return "allowed", "Within the same package"
    if source.tier is None or target.tier is None:
        return "warning", "Local dependency has an unknown module or tier"
    if target.tier <= source.tier:
        return "violation", f"Tier {source.tier} cannot depend on tier {target.tier}"
    return "allowed", f"Tier {source.tier} may depend on tier {target.tier}"


class CallCollector(ScopedVisitor):
    """Resolve calls through imported names without executing project code."""

    def __init__(self, collector: BindingCollector, collectors: dict[str, BindingCollector]) -> None:
        """Initialize call results and lexical scope tracking."""
        self.collector = collector
        self.collectors = collectors
        self.current = collector.root
        self.local_roots = {name.split(".")[0] for name in collector.modules}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.unresolved: list[dict[str, Any]] = []

    def enter_scope(self, node: Any, kind: str) -> None:
        """Enter a previously collected scope."""
        self.current = self.collector.scopes[node]

    def leave_scope(self) -> None:
        """Return to the enclosing scope."""
        if self.current.parent is not None:
            self.current = self.current.parent

    def resolve_call(self, reference: str) -> str | None:
        """Preserve explicitly imported missing local modules as warning targets."""
        missing = [
            target
            for target, _, _, _ in self.collector.imports
            if target not in self.collector.modules
            and target.split(".")[0] in self.local_roots
            and (reference == target or reference.startswith(target + "."))
        ]
        if missing:
            return max(missing, key=len)
        return resolve_reference(reference, self.collectors)

    def visit_Call(self, node: ast.Call) -> None:
        """Record imported calls and unresolved dynamic calls."""
        name = dotted_name(node.func)
        root, _, suffix = name.partition(".") if name else ("", "", "")
        binding = lookup_binding(root, self.current) if root else None
        location = {
            "file": self.collector.module.path,
            "line": node.lineno,
            "function": self.current.name or "<module>",
            "expression": name or "<dynamic>",
        }
        if binding and binding != "@local":
            reference = f"{binding}.{suffix}" if suffix else binding
            target = self.resolve_call(reference)
            if target and target != self.collector.module.name:
                self.calls.append((target, location))
        elif binding != "@local" and root not in vars(builtins):
            self.unresolved.append(location)
        self.generic_visit(node)


def analyze(root: Path, rules: dict[str, Any]) -> dict[str, Any]:
    """Build classified edges with import and call evidence."""
    # Collect bindings first so calls can resolve imports declared later.
    modules = discover_modules(root, rules)
    collectors = {}
    for name, module in modules.items():
        collector = BindingCollector(module, modules)
        collector.visit(module.tree)
        collectors[name] = collector
    import_graph = build_import_graph(collectors, modules)
    local_roots = {name.split(".")[0] for name in modules}
    edges: dict[tuple[str, str], dict[str, Any]] = {}
    unresolved = []

    def add_evidence(source: str, target: str, kind: str, location: dict[str, Any]) -> None:
        """Group source evidence by directed module pair."""
        key = (source, target)
        if key not in edges:
            in_cycle = target in import_graph.get(source, ()) and has_path(import_graph, target, source)
            status, reason = edge_status(modules[source], modules.get(target), rules, in_cycle=in_cycle)
            edges[key] = {
                "source": source,
                "target": target,
                "status": status,
                "reason": reason,
                "imports": [],
                "calls": [],
            }
        edges[key][kind].append(location)

    # Keep import evidence separate from calls resolved through re-exports.
    for name, collector in collectors.items():
        for target, node, function, symbol in collector.imports:
            if target == name or target.split(".")[0] not in local_roots:
                continue
            add_evidence(
                name,
                target,
                "imports",
                {
                    "file": collector.module.path,
                    "line": int(getattr(node, "lineno", 1)),
                    "function": function or "<module>",
                    "symbol": symbol,
                },
            )
        calls = CallCollector(collector, collectors)
        calls.visit(collector.module.tree)
        for target, location in calls.calls:
            add_evidence(name, target, "calls", location)
        unresolved.extend(calls.unresolved)
    # Serialize a stable, renderer-independent graph.
    nodes = [
        {"id": name, "file": module.path, "tier": module.tier, "label": module.label}
        for name, module in modules.items()
    ]
    return {
        "version": 1,
        "nodes": nodes,
        "edges": [edges[key] for key in sorted(edges)],
        "unresolved_calls": unresolved,
    }


def render_html(template: Path, data: dict[str, Any]) -> str:
    """Embed JSON safely in the standalone HTML template."""
    content = template.read_text(encoding="utf-8")
    marker = "__DEPENDENCY_GRAPH_JSON__"
    if content.count(marker) != 1:
        raise ValueError(f"Invalid template {template}: expected exactly one {marker}")
    serialized = json.dumps(data, ensure_ascii=True)
    serialized = serialized.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return content.replace(marker, serialized)


def is_graph_output(path: Path) -> bool:
    """Recognize previously generated graph files before overwriting them."""
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".html":
        marker = '<script id="graph-data" type="application/json">'
        return marker in content and "__DEPENDENCY_GRAPH_JSON__" not in content
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return False
    return (
        isinstance(data, dict)
        and data.get("version") == 1
        and all(isinstance(data.get(key), list) for key in ("nodes", "edges", "unresolved_calls"))
    )


def main() -> None:
    """Run the command-line scanner."""
    # Validate destinations before reading or writing project artifacts.
    assets = Path(__file__).resolve().parent.parent / "assets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Python import root")
    parser.add_argument("--rules", type=Path, default=assets / "ggrd_sp_rules.json", help="Tier rules JSON")
    parser.add_argument("--json", type=Path, required=True, help="Output graph JSON")
    parser.add_argument("--html", type=Path, help="Optional standalone HTML output")
    parser.add_argument("--template", type=Path, default=assets / "dependency_graph.html", help="HTML template")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing graph output files")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Invalid root {root}: expected an existing directory")
    if args.html and args.html.resolve() == args.json.resolve():
        parser.error("JSON and HTML outputs must have different paths")
    protected = {args.rules.resolve(), args.template.resolve(), Path(__file__).resolve()}
    for path, suffix in ((args.json, ".json"), (args.html, ".html")):
        if path is None:
            continue
        if path.suffix.lower() != suffix or path.resolve() in protected:
            parser.error(f"Invalid output {path}: expected a {suffix} graph file distinct from inputs")
        if path.exists() and (not args.overwrite or not path.is_file()):
            parser.error(f"Output {path} already exists: use --overwrite to replace a graph file")
        if path.exists() and not is_graph_output(path):
            parser.error(f"Output {path} is not a generated graph file and cannot be replaced")
    # Build both outputs before writing either one.
    data = analyze(root, read_rules(args.rules))
    html = render_html(args.template, data) if args.html else None
    for path, content in [(args.json, json.dumps(data, indent=2, ensure_ascii=True) + "\n"), (args.html, html)]:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    counts = {
        status: sum(edge["status"] == status for edge in data["edges"])
        for status in ("allowed", "warning", "violation")
    }
    print(f"Analyzed {len(data['nodes'])} modules: {counts}; {len(data['unresolved_calls'])} unresolved calls")


if __name__ == "__main__":
    main()
