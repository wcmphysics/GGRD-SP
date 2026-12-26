---
name: audit-package-dependency
description: Analyze Python module dependencies against tier rules and generate an interactive, offline HTML graph with source locations for violations and warnings. Use for architecture reviews and dependency visualization.
---

# Audit package dependency

Read the repository's `AGENTS.md` and confirm that the tier mapping matches
its modularity rules. The bundled rules describe GGRD-SP. For another repository,
provide a rules JSON file with ordered package patterns and tier numbers.
Tier `0` is the highest (top) tier and larger numbers represent lower tiers
(Tier `1` is lower than Tier `0`, Tier `2` is lower than Tier `1`, etc.).
Tiers apply to packages (and standalone top-level modules).
Intra-package imports are allowed between any modules in the same package as
long as they form no import cycle. Inter-package imports require the target
package's tier to be strictly lower than the source package's tier
(`target_tier > source_tier`, i.e., `source_tier < target_tier`).
Optional `forbidden_dependencies` rules match source and target module patterns
before tier ordering and take precedence when configured.

For a command-line architecture check, run

```powershell
.\.venv\Scripts\python.exe skills/audit-package-dependency/scripts/check_architecture.py
```

The checker scans all Python files except `.venv`, `.git`, `__pycache__`,
`output`, `.pytest_cache`, `.agents` and `tests`. It checks strict
inter-package tier ordering (`target_tier > source_tier`), module and package
cycles (including intra-package cycles), and imports from `schemas` into other
project packages. Acyclic intra-package imports and external imports are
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
.\.venv\Scripts\python.exe skills/audit-package-dependency/scripts/analyze_dependencies.py --root . --json output/dependencies.json --html output/dependencies.html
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
Drag empty graph space with the left mouse button to pan in either view.

The scanner does not infer architectural rules from prose or execute project
code. Review its mapping, unresolved calls and findings before drawing conclusions.
For scanner changes, run the bundled tests with the repository's Python using
`-m unittest discover -s skills/audit-package-dependency/tests`.
