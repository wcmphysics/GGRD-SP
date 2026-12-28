---
name: visualize-model-architecture
description: Generate an offline, interactive 3D minimalist HTML schematic of all spectral transfer models in the repository with live configuration toggles, hierarchical block expansion, layer parameter inspection, and YAML export. Use when explaining, comparing, or inspecting model architectures and configurations.
---

# Visualize Model Architecture

Generate a self-contained, zero-CDN, offline interactive 3D HTML schematic covering all registered Stage 9 `model_type` architectures in `schemas/model_specs.py` plus the optional Stage 11 2nd-stage residual correction CNN (`models/residual_stage.py`).

## Commands

Run from the repository root using the project Python environment:

```powershell
# Generate the interactive 3D explorer with all models (default: output/model_schematic.html)
.\.venv\Scripts\python.exe skills/visualize-model-architecture/scripts/generate_model_schematic.py --overwrite

# Pre-select a specific model_type on load (all other models remain selectable in the HTML)
.\.venv\Scripts\python.exe skills/visualize-model-architecture/scripts/generate_model_schematic.py --model aspp_with_transformer --overwrite

# Pre-load an experiment YAML file as a selectable preset
.\.venv\Scripts\python.exe skills/visualize-model-architecture/scripts/generate_model_schematic.py --experiment experiments/my_exp.yaml --overwrite

# Emit the resolved JSON catalog alongside the HTML (or use --no-html for JSON only)
.\.venv\Scripts\python.exe skills/visualize-model-architecture/scripts/generate_model_schematic.py --html output/model_schematic.html --json output/model_schematic.json --overwrite
```

Existing output files are protected unless `--overwrite` is explicitly passed.

## Flags

- `--root PATH`: repository root containing `schemas/`, `config/`, and `experiments/` (default: repo root).
- `--template PATH`: HTML template path (default: `assets/model_schematic_template.html`).
- `--html PATH`: output HTML path (default: `output/model_schematic.html`).
- `--no-html`: skip writing the HTML file (useful with `--json`).
- `--json PATH`: optional path to write the resolved model catalog JSON.
- `--model MODEL_TYPE`: initial `model_type` to display on load (fails fast on unknown names).
- `--experiment PATH`: optional experiment YAML preset merged over its model's default config.
- `--overwrite`: allow replacing existing output files.

## Interactive Viewer Features

- **Model & Preset Selector:** Switch between all 15 Stage 9 `model_type` values directly in the HTML, pre-loaded with defaults from `config/config.yaml` and `config/<model>.yaml` (including `extends:` inheritance).
- **Minimalist Orthographic 3D / 2D Stage:** Drag to orbit (3D), Shift+drag or right-drag to pan, scroll to zoom, toggle `3D` / `2D`, click `Fit` to re-frame, and switch `Light` / `Dark` themes.
- **3-Tier In-Place Drill-Down:**
  1. **Macro Conceptual Blocks:** View high-level stages (`Residual Conv Stack`, `Multi-Grid Backbone`, `ASPP Pyramid`, `Encoder`/`Decoder`, `Cross-FOV Transformer`, `Energy Warp`, etc.).
  2. **In-Place 3D Expansion:** Click an expandable macro block to unfold it into a translucent 3D wireframe container holding its constituent sub-blocks while keeping shortcut and FiLM wires attached to exact sub-layers. Click its `− <Block Name>` pill to collapse it again.
  3. **Layer Settings Inspector:** Click any sub-block or leaf node to inspect its ordered PyTorch operators, live hyperparameters (`kernel_size`, `dilation`, channels, `bias`, `use_batch_norm`, `padding_mode`, `dropout`), tensor shapes, and context-halo radius.
- **Constraint Locking & YAML Export:** Unsupported or forbidden toggles (`use_sliding_window`, `use_energy_input_channels`, `use_batch_norm`, `encode_flux`, `encode_relative_intensity`, `film_shortcut`) lock automatically with a reason badge, while invalid `transformer_heads` / `rope_and_macro` or sliding-window kernel/depth ratios show inline warnings and valid choices. Click `Copy YAML` to export the active configuration (including model-specific hyperparameters).

## Running Skill Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s skills/visualize-model-architecture/tests
```
