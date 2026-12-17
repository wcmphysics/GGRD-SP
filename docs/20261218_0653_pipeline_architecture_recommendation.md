# Pipeline Architecture Recommendation

## Conclusion

- Keep GGRD-SP as a **modular monolith** with clear boundaries between workflow coordination and scientific computation.
- Keep `main.py` as a thin CLI and run bootstrap; move experiment orchestration into explicit workflow functions.
- Pass named, typed results between stages and treat resolved configuration as read-only during a run.
- Use small registries for genuinely interchangeable algorithms, and separate workflow variants such as residual correction.
- Migrate one boundary at a time, checking the new path against the current pipeline on the same inputs.

## Why this architecture fits

The pipeline already has distinct areas for models, utilities, denoising, and visualization. Its main change risk comes from the central runner coordinating all stages while also carrying data variants, mutating configuration, handling optional model logic, formatting reports, and preparing plots. See [`main.py`](../main.py#L82), especially the preprocessing/config updates at [line 195](../main.py#L195), residual workflow at [line 329](../main.py#L329), and visualization payload at [line 481](../main.py#L481).

Frequent feature work benefits from keeping each change near its owner. A new architecture should mostly touch the model implementation, its registration, and its config. A new diagnostic should mostly touch its analysis and reporting code. Changes to one should not require threading more variables through the entire runner.
