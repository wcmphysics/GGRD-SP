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

### Run context and stage results

Use a `RunContext` for run-scoped concerns such as the validated config, output directory, logger, device, seed, and artifact writer. Keep it separate from scientific data.

Represent outputs with named result types instead of a growing set of local variables or unstructured `dict[str, Any]` payloads. For example, a `PreparedSpectra` result can carry both evaluation-scale and model-scale spectra, normalization state, and dataset mappings. The existing [`SpectralDataBundle`](../utility/bundle.py#L8) is a useful base contract for a spectrum plus its metadata.

Have preprocessing return derived dataset metadata explicitly. The current code returns `PreprocessOutput` and also updates config sections, after which `main.py` copies metadata into additional config sections ([`preprocess`](../utility/preprocessing.py#L235), [config updates in `main.py`](../main.py#L195)). An explicit result makes the dependency clear: training receives the dataset mappings it needs, while configuration remains the record of user choices.

### Feature extension points

- **New model architecture:** implement the model and register its name and capabilities in the existing model factory ([`models/factory.py`](../models/factory.py#L17)).
- **New denoising method or metric:** add a registry when implementations share a stable input/output contract and are selected by config.
- **New workflow behavior:** add or extend a workflow function when the feature changes the sequence or adds a separate branch.
- **New visualization:** consume named analysis results through reporting/visualization interfaces, rather than adding more payload assembly to `main.py`.

Registries should be limited to places where users select among interchangeable implementations. The workflow itself should stay easy to read as ordinary Python. A general-purpose plugin loader or arbitrary DAG engine would add indirection before the project needs it.

## Incremental migration

1. Extract run setup from `main.py`; keep argument parsing, config loading, output setup, and logging at the entry point boundary.
2. Move the existing stage sequence into a `cross_tool_transfer` workflow without changing its order or scientific operations.
3. Introduce named results for prepared data, training, prediction, and evaluation. Stop writing derived dataset metadata back into config.
4. Move residual correction into a separate workflow step and make reporting consume workflow results.
5. For each step, compare outputs on the same config and data before switching the normal run to the new path.

The goal is a smaller change surface for future features while preserving the current pipeline's behavior during the transition.

## Minimal example: explicit result vs. config mutation

Good pattern (illustrative pseudocode):

```python
@dataclass
class PreparedSpectra:
    evaluation_data: SpectralDataBundle
    model_data: SpectralDataBundle
    dataset_metadata: DatasetMetadata


prepared = prepare_spectra(split_data, config.preprocessing)
training = train_models(prepared, config.training, context)
prediction = predict_spectra(training, prepared.model_data, config.prediction)
```

Each step receives the inputs and config it needs and returns a named output. No stage has to discover derived values by reading config that another stage changed.

Avoid this pattern:

```python
prepared = preprocess(..., config=config)
config["training"].update(prepared.dataset_metadata.to_dict())
config["prediction"].update(prepared.dataset_metadata.to_dict())
plot_data = {"bundle": bundle, "prediction": prediction, ...}
```

It hides dependencies in mutable config and makes new outputs require edits in central dictionaries and downstream callers.
