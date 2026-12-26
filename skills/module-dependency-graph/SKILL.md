---
name: module-dependency-graph
description: Analyze Python module dependencies against tier rules and generate an interactive, offline HTML graph with source locations for violations and warnings. Use for architecture reviews and dependency visualization.
---

# Module dependency graph

Read the repository's `AGENTS.md` and confirm that the tier mapping matches
its modularity rules. The bundled rules describe GGRD-SP. For another repository,
provide a rules JSON file with ordered module patterns and tier numbers. Lower
numbers represent higher tiers. Cross-package imports must satisfy
`source_tier <= target_tier`. Same-package imports are allowed. The graph's
explicit forbidden dependencies take precedence over tier ordering.
Optional `forbidden_dependencies` rules match source and target module patterns
before tier ordering. The bundled mapping identifies orchestrators explicitly
and forbids visualization imports of domain compute modules.

For a command-line architecture check, run

```powershell
.\.venv\Scripts\python.exe skills/module-dependency-graph/scripts/check_architecture.py
```

The checker scans all Python files except `.venv`, `.git`, `__pycache__`,
`output`, `.pytest_cache`, `.agents` and `tests`. It checks cross-package
tier ordering, module and package cycles, and imports from `schemas` into
other project packages. Imports within `schemas` and external imports are
allowed. Cross-package dependencies with missing tiers fail the check.

Exit 0 means clean. Exit 1 reports findings with import and target locations.
Target lines use the imported definition when available and line 1 otherwise.
Cycle reports show representative paths. The checker validates these rules
independently of the graph's additional forbidden-dependency rules.
Use `--root PATH` and `--rules PATH` to select another project and tier map.
The checker uses the fixed exclusions above even when the rules file specifies
different graph exclusions.

Run the scanner from the repository root using the project's Python environment.
For GGRD-SP on Windows, for example

```powershell
.\.venv\Scripts\python.exe skills/module-dependency-graph/scripts/analyze_dependencies.py --root . --json output/dependencies.json --html output/dependencies.html
```

Use `--rules PATH` to select another mapping. `--html` is optional. The scanner
embeds the JSON in the bundled HTML template, so the result opens directly in a
browser without a server or network access. Choose output paths appropriate to
the task and avoid overwriting existing artifacts without authorization.
The scanner requires `--overwrite` to replace existing generated graph files.
Other existing files are protected.

Inspect the summary and open the HTML. Click an arrow for import and resolved
call locations, including the enclosing calling function. Green means allowed,
red means a tier violation, and yellow means a local dependency has no known
tier. The graph reports unresolved dynamic calls separately. Static analysis
cannot establish all runtime targets. Imports are checked even if unused.
The graph runs top-down and displays modules only. Function details appear
when an arrow is selected.
Use the Fine/Coarse selector to switch between modules and top-level packages.
Coarse arrows combine cross-package dependencies and use the highest severity
among them. Select an arrow to inspect its underlying module dependencies.
Select a package to inspect internal dependencies, which are omitted from
Coarse arrows.

The scanner does not infer architectural rules from prose or execute project
code. Review its mapping, unresolved calls and findings before drawing conclusions.
For scanner changes, run the bundled tests with the repository's Python using
`-m unittest discover -s skills/module-dependency-graph/tests`.
