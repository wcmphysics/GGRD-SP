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

## Workflow shape

```mermaid
flowchart LR
    A[Generate or load data] --> B[Pair and split]
    B --> C[Prepare spectra]
    C --> D[Build datasets and train]
    C --> E[Flux analysis]
    D --> F[Predict]
    F --> G{Residual correction enabled?}
    G -->|Yes| H[Correct predictions]
    G -->|No| I[Evaluate and quantify]
    H --> I
    I --> J[Save reports and plots]
```

The runner should show this dependency flow directly. Keep the standard workflow ordered and explicit. Put optional or alternative flows in their own workflow functions instead of adding more branches to `main.py`.

## Suggested boundaries

```text
main.py                         CLI and process setup
pipeline/
  run_experiment.py             run directory, logging, resolved config
  context.py                    RunContext for run-scoped services
  results.py                    typed stage results
  workflows/
    cross_tool_transfer.py      standard train/predict/evaluate flow
    residual_correction.py      optional correction flow
  reporting.py                  write tables and coordinate plots

models/                         existing model and training implementations
utility/                        existing data, config, and metric operations
denoise/                        existing noise analysis and denoisers
visualization/                  existing plot implementations
```

This adds a small application layer; it does not require moving all existing algorithms. Workflow functions call the existing packages and own sequencing, dependency checks, and stage-level logging.
