"""Neural network models and training pipelines for spectral transfer."""

from models.aspp import ASPP1D, ASPPModule1D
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
from models.cnn_1homo import ASPP1Homo1D, ResNet1Homo1D, UNet1Homo1D
from models.cost import (
    SpectralLoss,
    format_loss_log10,
)
from models.dataset import (
    SpectrumPairDataset,
    SpectrumPatchDataset,
    build_pair_datasets_for_split_column,
    combine_regional_bundles,
    create_dataloaders,
    create_regional_datasets,
    create_unified_dataset,
)
from models.epoch_runner import (
    build_optimizer_and_scheduler,
    evaluate,
    run_training_loop,
    train_one_epoch,
)
from models.factory import (
    MODEL_REGISTRATIONS,
    MODEL_REGISTRY,
    NO_SLIDING_WINDOW_MODEL_TYPES,
    ModelRegistration,
    get_model_registration,
    instantiate_model,
    register_model,
)
from models.film import FiLMGenerator, prepare_film_condition_tensor
from models.fpn import FPN1D, FPNConvBlock1D
from models.gp_flux import (
    build_gp_flux_dataset,
    get_default_gp_flux_config,
    run_gp_flux_pipeline,
    train_gp_die_flux_model,
)
from models.gp_flux_analysis import (
    compute_gp_die_flux_timeline_data,
    compute_gp_kernel_contributions,
    evaluate_gp_die_flux_models,
    precompute_gp_plot_data,
    predict_gp_die_flux,
)
from models.gp_flux_kernel import (
    DieFluxExactGPModel,
    SigmoidStepKernel,
    build_composite_kernel,
)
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
from models.inference import (
    predict_batched_full_spectrum,
    predict_spectra,
)
from models.layers import SafeBatchNorm1d, SafeReflectionPad1d
from models.orchestration import (
    perform_model_training_and_bayesian_optimization,
    run_stage6_gp_flux,
    run_stage7_datasets,
    run_stage8_loss,
    run_stage9_training,
    run_stage10_prediction,
)
from models.prediction_metadata import (
    assemble_prediction_metadata,
    format_predicted_measurement_id,
)
from models.residual_stage import (
    ResidualCorrectionWrapper,
    build_second_stage_comparison_tables,
    build_second_stage_datasets,
    evaluate_second_stage_comparison,
    predict_second_stage_spectra,
    run_stage11_residual_correction,
    train_second_stage_models,
)
from models.resnet import ResNet1D
from models.sliding_window_inference import (
    predict_sliding_window_spectra,
    predict_sliding_window_spectrum,
    predict_sliding_window_tensor,
)
from models.sw_eval import evaluate_sliding_window
from models.tcn import TCN1D, TCNResidualBlock1D
from models.trainer import train_model_region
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
    "ASPP1Homo1D",
    "ResNet1Homo1D",
    "UNet1Homo1D",
    "SafeReflectionPad1d",
    "SafeBatchNorm1d",
    "FiLMGenerator",
    "ModelRegistration",
    "MODEL_REGISTRATIONS",
    "MODEL_REGISTRY",
    "get_model_registration",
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
    "build_pair_datasets_for_split_column",
    "combine_regional_bundles",
    "create_dataloaders",
    "create_regional_datasets",
    "create_unified_dataset",
    # Training & Evaluation
    "build_optimizer_and_scheduler",
    "run_training_loop",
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
    "predict_batched_full_spectrum",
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
    "compute_gp_die_flux_timeline_data",
    "compute_gp_kernel_contributions",
    "precompute_gp_plot_data",
    "get_default_gp_flux_config",
    "run_gp_flux_pipeline",
    # Orchestration pipelines
    "perform_model_training_and_bayesian_optimization",
    "run_stage6_gp_flux",
    "run_stage7_datasets",
    "run_stage8_loss",
    "run_stage9_training",
    "run_stage10_prediction",
    # Stage 11 residual modeling
    "ResidualCorrectionWrapper",
    "build_second_stage_comparison_tables",
    "build_second_stage_datasets",
    "train_second_stage_models",
    "predict_second_stage_spectra",
    "evaluate_second_stage_comparison",
    "run_stage11_residual_correction",
]
