"""Root pipeline configuration schema and JSON Schema export."""

import json
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas.common import GlobalConfig, strip_required_recursive
from schemas.data import (
    DataGenerationConfig,
    NormalizationConfig,
    PairingConfig,
    SplittingConfig,
    StandardizationConfig,
    SubjectGenerationSpec,
    _validate_configured_profile_peaks_in_windows,
    _validate_identifier_token,
    _validate_subject_recipe_schedule,
)
from schemas.denoise import DenoiseConfig, NoiseAnalysisConfig, NoisePlotConfig
from schemas.gp_flux import GPFluxConfig
from schemas.model_specs import (
    CNN_1HOMO_MODEL_TYPES,
    FIXED_LENGTH_MODEL_TYPES,
    ONE_HOMO_MODEL_TYPES,
    any_region_flag_enabled,
    validate_effective_pipeline_capabilities,
)
from schemas.reporting import (
    MetricsReportConfig,
    QuantificationConfig,
    VisualizationConfig,
)
from schemas.subjects import SubjectInfoSpec
from schemas.training import (
    BayesianOptConfig,
    CostConfig,
    DatasetConfig,
    FiLMConfig,
    PredictionConfig,
    SecondStageConfig,
    TrainingSectionConfig,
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
        for k in (
            "encode_flux",
            "encode_relative_intensity",
            "encode_chemical_composition",
        )
        if getattr(film, k)
    ]
    if forbidden:
        raise ValueError(
            f"model_type={model_type!r} with use_film=True forbids "
            f"intensity-coupled FiLM features {forbidden}; expected False."
        )


def _validate_unseen_region_behavior(
    model_type: str,
    *,
    effective_unified: bool,
    effective_sw: bool,
    prediction: PredictionConfig,
    second_stage: SecondStageConfig,
) -> None:
    """Validate unseen_region_prediction_behavior against model layout."""
    if prediction.unseen_region_prediction_behavior == "just_predict":
        if not effective_unified:
            raise ValueError(
                "prediction.unseen_region_prediction_behavior='just_predict' "
                "requires unified_model=True, got unified_model=False."
            )
        if model_type in FIXED_LENGTH_MODEL_TYPES and not effective_sw:
            raise ValueError(
                "prediction.unseen_region_prediction_behavior='just_predict' "
                f"is incompatible with sequence-length-sensitive "
                f"model_type={model_type!r} when use_sliding_window=False."
            )
    if (
        second_stage.enabled
        and second_stage.prediction.unseen_region_prediction_behavior
        == "just_predict"
    ):
        sec_unified = (
            second_stage.unified_model
            if second_stage.unified_model is not None
            else effective_unified
        )
        if not sec_unified:
            raise ValueError(
                "second_stage.prediction.unseen_region_prediction_behavior="
                "'just_predict' requires second_stage.unified_model=True."
            )


class PipelineConfig(BaseModel):
    """Root configuration schema for the GGRD-SP spectral transfer pipeline."""

    global_: GlobalConfig = Field(default_factory=GlobalConfig, alias="global")
    subjects: dict[str, SubjectInfoSpec] = Field(..., min_length=1)
    data_generation: DataGenerationConfig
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
        effective_unified = (
            self.dataset.unified_model
            if self.dataset.unified_model is not None
            else self.global_.unified_model
        )
        effective_sw = bool(
            self.global_.use_sliding_window
            or dataset_sec.get("use_sliding_window")
            or any_region_flag_enabled(
                self.dataset.region_configs, "use_sliding_window"
            )
            or any_region_flag_enabled(
                self.training.region_configs, "use_sliding_window"
            )
        )
        _validate_unseen_region_behavior(
            model_type,
            effective_unified=bool(effective_unified),
            effective_sw=effective_sw,
            prediction=self.prediction,
            second_stage=self.second_stage,
        )
        for subj_name in self.subjects:
            _validate_identifier_token(subj_name, "Subject")
        active_gen_subjects: dict[str, SubjectGenerationSpec] = {}
        for subj_name in self.data_generation.subject_recipes:
            if subj_name not in self.subjects:
                raise ValueError(
                    f"data_generation.subject_recipes references unknown "
                    f"subject '{subj_name}'. Defined subjects: "
                    f"{sorted(self.subjects.keys())}."
                )
            info = self.subjects[subj_name]
            active_gen_subjects[subj_name] = SubjectGenerationSpec(
                regions=info.regions,
                elements=info.elements,
                relative_strengths=info.relative_strengths,
                region_profiles=info.region_profiles,
                wafer_properties=info.wafer_properties,
            )
        _validate_subject_recipe_schedule(
            active_gen_subjects,
            self.data_generation.recipes,
            self.data_generation.subject_recipes,
        )
        _validate_configured_profile_peaks_in_windows(
            self.data_generation, active_gen_subjects
        )
        if model_type in CNN_1HOMO_MODEL_TYPES:
            _validate_cnn_1homo_batch_norm(model_type, self.training)
        if model_type in ONE_HOMO_MODEL_TYPES:
            _validate_one_homo_film(
                model_type, self.training, self.film, self.bayesian_opt
            )
        return self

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
