---
name: module-dependency-graph
description: Analyze Python module dependencies against tier rules and generate an interactive, offline HTML graph with source locations for violations and warnings. Use for architecture reviews and dependency visualization.
---

# Module dependency graph

Read the repository's `AGENTS.md` and confirm that the tier mapping matches
its modularity rules. The bundled rules describe GGRD-SP. For another repository,
provide a rules JSON file with ordered module patterns and tier numbers. Lower
numbers represent higher tiers. Equal-tier dependencies within the same
top-level package are allowed. Upward dependencies and equal-tier dependencies
across packages violate the rules. Explicit forbidden dependencies take precedence.
Optional `forbidden_dependencies` rules match source and target module patterns
before tier ordering. The bundled mapping identifies orchestrators explicitly
and forbids visualization imports of domain compute modules.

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

The scanner does not infer architectural rules from prose or execute project
code. Review its mapping, unresolved calls and findings before drawing conclusions.
For scanner changes, run the bundled tests with the repository's Python using
`-m unittest discover -s skills/module-dependency-graph/tests`.
