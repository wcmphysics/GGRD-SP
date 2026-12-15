"""Neural network models and training pipelines for spectral transfer."""

from models.aspp_transformer import (
    ASPPBranches1D,
    ASPPWithTransformer1D,
    ChannelAttentionGate1D,
    CrossFOVTransformerFusion1D,
    MacroEnergyPositionalEncoding1D,
    PreNormTransformerBlock,
    RotaryPositionEmbedding1D,
    RotarySelfAttention1D,
    SinusoidalPositionalEncoding1D,
)
from models.bayesian_opt import (
    optimize_model_hyperparameters,
    run_ax_search,
)
from models.bo_recorder import BayesianOptTrialRecorder
from models.cost import (
    SpectralLoss,
    format_loss_log10,
)
from models.dataset import (
    SpectrumPairDataset,
    SpectrumPatchDataset,
    create_dataloaders,
    create_regional_datasets,
    create_unified_dataset,
)
from models.aspp import ASPP1D, ASPPModule1D
from models.factory import (
    MODEL_CLASS_MAP,
    MODEL_REGISTRY,
    NO_SLIDING_WINDOW_MODEL_TYPES,
    instantiate_model,
    register_model,
)
from models.film import FiLMGenerator, prepare_film_condition_tensor
from models.fpn import FPN1D, FPNConvBlock1D
from models.homo1d import (
    BiasFreeMicroRefinement1D,
    BiasFreeMicroUNet1D,
    EnergyCalibrationWarp1D,
    EnergyCurveEvaluator1D,
    Homo1D,
    PhysicalResolutionKernel1D,
    TransmissionAndInelasticBlock1D,
)
from models.inception import (
    InceptionModule1D,
    InceptionResidualBlock1D,
    InceptionTime1D,
)
from models.layers import SafeBatchNorm1d, SafeReflectionPad1d
from models.gp_flux import (
    DieFluxExactGPModel,
    SigmoidStepKernel,
    build_composite_kernel,
    build_gp_flux_dataset,
    evaluate_gp_die_flux_models,
    get_default_gp_flux_config,
    predict_gp_die_flux,
    run_gp_flux_pipeline,
    train_gp_die_flux_model,
)
from models.inference import (
    assemble_prediction_metadata,
    format_predicted_measurement_id,
    predict_sliding_window_spectra,
    predict_sliding_window_spectrum,
    predict_sliding_window_tensor,
    predict_spectra,
)
from models.orchestration import (
    perform_model_training_and_bayesian_optimization,
)
from models.residual_stage import (
    ResidualCorrectionWrapper,
    build_second_stage_datasets,
    evaluate_second_stage_comparison,
    predict_second_stage_spectra,
    train_second_stage_models,
)
from models.resnet import ResNet1D
from models.tcn import TCN1D, TCNResidualBlock1D
from models.trainer import (
    evaluate,
    evaluate_sliding_window,
    train_model_region,
    train_one_epoch,
)
from models.unet import UNet1D

__all__ = [
    # Models
    "ResNet1D",
    "UNet1D",
    "ASPP1D",
    "ASPPModule1D",
    "ASPPWithTransformer1D",
    "ASPPBranches1D",
    "ChannelAttentionGate1D",
    "CrossFOVTransformerFusion1D",
    "MacroEnergyPositionalEncoding1D",
    "PreNormTransformerBlock",
    "RotaryPositionEmbedding1D",
    "RotarySelfAttention1D",
    "SinusoidalPositionalEncoding1D",
    "InceptionTime1D",
    "InceptionModule1D",
    "InceptionResidualBlock1D",
    "TCN1D",
    "TCNResidualBlock1D",
    "FPN1D",
    "FPNConvBlock1D",
    "Homo1D",
    "BiasFreeMicroRefinement1D",
    "BiasFreeMicroUNet1D",
    "EnergyCalibrationWarp1D",
    "EnergyCurveEvaluator1D",
    "PhysicalResolutionKernel1D",
    "TransmissionAndInelasticBlock1D",
    "SafeReflectionPad1d",
    "SafeBatchNorm1d",
    "FiLMGenerator",
    "MODEL_CLASS_MAP",
    "MODEL_REGISTRY",
    "register_model",
    "instantiate_model",
    "NO_SLIDING_WINDOW_MODEL_TYPES",
    # Cost
    "SpectralLoss",
    "format_loss_log10",
    # Conditioning & Datasets
    "prepare_film_condition_tensor",
    "SpectrumPairDataset",
    "SpectrumPatchDataset",
    "create_dataloaders",
    "create_regional_datasets",
    "create_unified_dataset",
    # Training & Evaluation
    "train_one_epoch",
    "evaluate",
    "evaluate_sliding_window",
    "train_model_region",
    # Optimization
    "BayesianOptTrialRecorder",
    "run_ax_search",
    "optimize_model_hyperparameters",
    # Inference
    "format_predicted_measurement_id",
    "assemble_prediction_metadata",
    "predict_spectra",
    "predict_sliding_window_spectrum",
    "predict_sliding_window_spectra",
    "predict_sliding_window_tensor",
    # Gaussian Process die flux prediction
    "DieFluxExactGPModel",
    "SigmoidStepKernel",
    "build_composite_kernel",
    "build_gp_flux_dataset",
    "train_gp_die_flux_model",
    "predict_gp_die_flux",
    "evaluate_gp_die_flux_models",
    "get_default_gp_flux_config",
    "run_gp_flux_pipeline",
    # Orchestration pipelines
    "perform_model_training_and_bayesian_optimization",
    # Stage 9B residual modeling
    "ResidualCorrectionWrapper",
    "build_second_stage_datasets",
    "train_second_stage_models",
    "predict_second_stage_spectra",
    "evaluate_second_stage_comparison",
]
