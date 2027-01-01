"""Contract tests verifying Tier-1/2 implementations match Tier-3 protocols."""

import unittest

import numpy as np
import pandas as pd

from denoise.orchestration import SPECTRAL_FILTER_REGISTRY
from diagnostics.orchestration import DIAGNOSTIC_ANALYZER_REGISTRY
from models.bo_recorder import BayesianOptTrialRecorder
from models.inference import DefaultBatchSpectrumPredictor
from models.resnet import ResNet1D
from models.unet import UNet1D
from schemas.bundle import SpectralDataBundle
from schemas.contracts import BatchPredictionRequest
from schemas.protocols import (
    BatchSpectrumPredictor,
    BundleTransformer,
    DiagnosticAnalyzer,
    InvertibleBundleTransformer,
    SessionSplitter,
    SpectralFilter,
    SpectralMetricSpec,
    SpectralModel1D,
    TrialObserver,
)
from utility.evaluation import METRIC_REGISTRY
from utility.normalization import SpectralNormalizer
from utility.preprocessing import MetadataFeatureTransformer
from utility.splitting import DefaultSessionSplitter
from utility.standardize import IntensityRMSStandardizer


class TestPackageProtocols(unittest.TestCase):
    """Verify concrete Tier-1/2 components satisfy schemas.protocols."""

    def test_utility_protocols(self) -> None:
        """Splitter, Stage-5 transformers, and metrics satisfy Tier-3 protocols."""
        self.assertIsInstance(DefaultSessionSplitter(), SessionSplitter)
        self.assertIsInstance(MetadataFeatureTransformer(), BundleTransformer)
        self.assertIsInstance(SpectralNormalizer(), BundleTransformer)
        self.assertIsInstance(IntensityRMSStandardizer(), InvertibleBundleTransformer)
        for name, spec in METRIC_REGISTRY.items():
            with self.subTest(metric=name):
                self.assertIsInstance(spec, SpectralMetricSpec)

    def test_domain_package_protocols(self) -> None:
        """Filters, diagnostic analyzers, and models satisfy Tier-3 protocols."""
        for name, filt in SPECTRAL_FILTER_REGISTRY.items():
            with self.subTest(filter=name):
                self.assertIsInstance(filt, SpectralFilter)
        for name, analyzer in DIAGNOSTIC_ANALYZER_REGISTRY.items():
            with self.subTest(analyzer=name):
                self.assertIsInstance(analyzer, DiagnosticAnalyzer)
        rn = ResNet1D(
            32,
            {
                "resnet_channel": 8,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": True,
                "use_film": False,
                "film_shortcut": False,
                "padding_mode": "reflect",
                "activation": "relu",
                "shortcut": True,
                "film_internal_layers": False,
            },
        )
        un = UNet1D(
            32,
            {
                "unet_channel": 8,
                "depth": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": True,
                "use_film": False,
                "film_shortcut": False,
                "padding_mode": "reflect",
                "activation": "relu",
                "shortcut": True,
                "film_internal_layers": False,
            },
        )
        self.assertIsInstance(rn, SpectralModel1D)
        self.assertIsInstance(un, SpectralModel1D)
        self.assertIsInstance(BayesianOptTrialRecorder.__new__(BayesianOptTrialRecorder), TrialObserver)
        predictor = DefaultBatchSpectrumPredictor()
        self.assertIsInstance(predictor, BatchSpectrumPredictor)
        ary_e = np.tile(np.linspace(100.0, 115.0, 16, dtype=np.float32), (2, 1))
        ary_i = np.ones((2, 16), dtype=np.float32)
        df_meta = pd.DataFrame(
            [
                {
                    "spectrum_index": idx,
                    "measurement_id": f"M{idx}",
                    "tool": "K4",
                    "target_tool": "J5",
                    "die": 0,
                    "region": "Ti2p",
                    "split": "test",
                }
                for idx in range(2)
            ]
        )
        bundle = SpectralDataBundle(ary_i, ary_e, df_meta).validate()
        req = BatchPredictionRequest(models={"all": rn}, source_tool="K4", target_tool="J5")
        pred = predictor.predict_bundle(bundle, req)
        self.assertEqual(pred.ary_intensity.shape, (2, 16))
        self.assertTrue(np.isfinite(pred.ary_intensity).all())


if __name__ == "__main__":
    unittest.main()
