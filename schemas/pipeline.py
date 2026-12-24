"""Root pipeline configuration schema and JSON Schema export."""

import json
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from schemas.common import GlobalConfig, strip_required_recursive
from schemas.data import (
    DataGenerationConfig,
    NormalizationConfig,
    PairingConfig,
    SplittingConfig,
    StandardizationConfig,
)
from schemas.denoise import DenoiseConfig, NoiseAnalysisConfig, NoisePlotConfig
from schemas.gp_flux import GPFluxConfig
from schemas.reporting import (
    MetricsReportConfig,
    QuantificationConfig,
    VisualizationConfig,
)
from schemas.training import (
    BayesianOptConfig,
    CostConfig,
    DatasetConfig,
    FiLMConfig,
    PredictionConfig,
    SecondStageConfig,
    TrainingSectionConfig,
)
from schemas.model_specs import (
    CNN_1HOMO_MODEL_TYPES,
    ONE_HOMO_MODEL_TYPES,
    any_region_flag_enabled,
    validate_effective_pipeline_capabilities,
)


def _validate_cnn_1homo_batch_norm(
    model_type: str, training: TrainingSectionConfig
) -> None:
    """Reject BatchNorm in train_config or region_configs on *_1homo CNNs."""
    if training.train_config.use_batch_norm:
        raise ValueError(
            f"use_batch_norm=True is forbidden for model_type={model_type!r}; "
            "expected use_batch_norm=False."
        )
    for reg_name, reg_cfg in training.region_configs.items():
        if isinstance(reg_cfg, dict) and reg_cfg.get("use_batch_norm") is True:
            raise ValueError(
                f"region_configs[{reg_name!r}].use_batch_norm=True is "
                f"forbidden for model_type={model_type!r}; expected False."
            )


def _validate_one_homo_film(
    model_type: str,
    training: TrainingSectionConfig,
    film: FiLMConfig,
    bayesian_opt: BayesianOptConfig,
) -> None:
    """Reject stoichiometry-coupled FiLM features on 1-homogeneous models."""
    bo_uses_film = bayesian_opt.use_bayesian_opt and (
        True in (bayesian_opt.search_space.use_film or [])
    )
    any_film = (
        training.train_config.use_film
        or any_region_flag_enabled(training.region_configs, "use_film")
        or bo_uses_film
    )
    if not any_film:
        return
    forbidden = [
        k
        for k in ("encode_flux", "encode_relative_intensity")
        if getattr(film, k)
    ]
    if forbidden:
        raise ValueError(
            f"model_type={model_type!r} with use_film=True forbids "
            f"intensity-coupled FiLM features {forbidden}; expected False."
        )


class PipelineConfig(BaseModel):
    """Root configuration schema for the GGRD-SP spectral transfer pipeline."""

    global_: GlobalConfig = Field(default_factory=GlobalConfig, alias="global")
    data_generation: DataGenerationConfig = Field(
        default_factory=DataGenerationConfig
    )
    pairing: PairingConfig = Field(default_factory=PairingConfig)
    normalization: NormalizationConfig = Field(
        default_factory=NormalizationConfig
    )
    standardization: StandardizationConfig = Field(
        default_factory=StandardizationConfig
    )
    splitting: SplittingConfig = Field(default_factory=SplittingConfig)
    gp_flux: GPFluxConfig = Field(default_factory=GPFluxConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    cost: CostConfig = Field(default_factory=CostConfig)
    noise_analysis: NoiseAnalysisConfig = Field(
        default_factory=NoiseAnalysisConfig
    )
    denoise: DenoiseConfig = Field(default_factory=DenoiseConfig)
    noise_plot: NoisePlotConfig = Field(default_factory=NoisePlotConfig)
    film: FiLMConfig = Field(default_factory=FiLMConfig)
    bayesian_opt: BayesianOptConfig = Field(default_factory=BayesianOptConfig)
    training: TrainingSectionConfig = Field(
        default_factory=TrainingSectionConfig
    )
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    metrics_report: MetricsReportConfig = Field(
        default_factory=MetricsReportConfig
    )
    quantification: QuantificationConfig
    second_stage: SecondStageConfig = Field(default_factory=SecondStageConfig)
    visualization: VisualizationConfig = Field(
        default_factory=VisualizationConfig
    )
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def merge_model_dedicated_defaults(
        cls, data: Any, info: ValidationInfo
    ) -> Any:
        """Merge dedicated per-model and stage defaults when not pre-merged."""
        if not isinstance(data, dict):
            return data
        cleaned = dict(data)
        already_merged = bool((info.context or {}).get("stage_configs_merged"))
        if not already_merged:
            from utility.config_io import backfill_stage_and_model_defaults

            backfill_stage_and_model_defaults(cleaned)
        return cleaned

    @model_validator(mode="after")
    def validate_model_capabilities_and_1homo(self) -> Self:
        """Enforce architecture capability flags and 1-homogeneity rules."""
        model_type = self.global_.model_type.lower()
        dataset_sec = {
            **(self.dataset.model_extra or {}),
            "region_configs": self.dataset.region_configs,
        }
        training_sec = {
            **(self.training.model_extra or {}),
            "train_config": self.training.train_config.model_dump(),
            "region_configs": self.training.region_configs,
        }
        validate_effective_pipeline_capabilities(
            self.global_.model_type,
            global_use_sliding_window=self.global_.use_sliding_window,
            global_use_energy_input_channels=(
                self.global_.use_energy_input_channels
            ),
            dataset_sec=dataset_sec,
            training_sec=training_sec,
        )
        if model_type in CNN_1HOMO_MODEL_TYPES:
            _validate_cnn_1homo_batch_norm(model_type, self.training)
        if model_type in ONE_HOMO_MODEL_TYPES:
            _validate_one_homo_film(
                model_type, self.training, self.film, self.bayesian_opt
            )
        return self

    @classmethod
    def from_yaml(cls, file_path: str | Path) -> Self:
        """Load and validate pipeline configuration directly from YAML."""
        from utility.config_io import load_layered_raw_config

        raw, _ = load_layered_raw_config(file_path)
        return cls.model_validate(raw, context={"stage_configs_merged": True})

    def to_dict(self) -> dict[str, Any]:
        """Convert validated schema back into a native Python dictionary."""
        return self.model_dump(by_alias=True)

    @classmethod
    def export_json_schema(
        cls, output_path: str | Path = "config/config.schema.json"
    ) -> Path:
        """Export the Pydantic model JSON Schema for editor autocomplete."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        schema_dict = cls.model_json_schema()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(schema_dict, f, indent=2)
        return path

    @classmethod
    def export_experiment_json_schema(
        cls, output_path: str | Path = "config/experiment.schema.json"
    ) -> Path:
        """Export partial-overlay JSON Schema (no required keys) for editor."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        schema_dict = strip_required_recursive(cls.model_json_schema())
        with open(path, "w", encoding="utf-8") as f:
            json.dump(schema_dict, f, indent=2)
        return path
