# GGRD-SP Deferred Milestones

## Deployment: Persisted Canonical Energy Grids & Out-of-Bounds Scan Policy

**Current Behavior (Calibration / Experiment Runs)**
- During Stage 1 (`run_stage1_raw_ingestion` / synthetic generation), canonical binding-energy grids are constructed per `(recipe, region)` directly from the full loaded dataset (intersection of all measured scan bounds with optional `delta_e_ev` or `n_points`).
- This ensures exact overlap across paired and unpaired measurements within a self-contained experiment run without extrapolation.

**Deferred Production Milestone**
When deploying a trained model to score standalone unseen production measurements independently of the original training dataset:
1. **Persist Fitted Canonical Grids:** Serialize the fitted per-`(recipe, region)` canonical energy grids (min eV, max eV, step/point count, and exact grid array) alongside model checkpoints and Stage 5 preprocessing statistics (`DatasetEncodingSpec`, normalization/RMS parameters).
2. **Define Out-of-Bounds Scan Boundary Policy:** Explicitly specify how to handle an unseen measurement whose acquired energy range does not fully cover the persisted canonical grid (e.g., fail fast, edge-clamp with explicit warning flag in `df_meta`, or mask out-of-range bins during evaluation/quantification).
3. **Version Compatibility Check:** Validate incoming `(recipe, region)` grid coverage and point spacing at inference entry before interpolation.
