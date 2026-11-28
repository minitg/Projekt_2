"""XAI preparation: shared input codec, attribution methods and report on tiny random models (no downloads)."""
from argparse import Namespace
from pathlib import Path
import contextlib
import io
import json
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from benchmark.adapters import LSTMAdapter, TTMAdapter, TimestralAdapter
from benchmark.data import TTM_CHANNELS
from benchmark.heads import FeatureHead, fit_probe
from benchmark.xai import (
    ExplainableModel, FeatureCodec, adapter_forward, integrated_gradients, mean_baseline, occlusion,
    permutation_importance, select_cases,
)
from tests.test_benchmark import LENGTH, synthetic_split, tiny_timestral, tiny_ttm

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["TT_TU", "RF_TU", "R1", "SD_SO", "F", "P0", "TT_TU_missing", "RF_TU_missing", "R1_missing", "SD_SO_missing",
           "F_missing", "P0_missing", "TT_TU_carried", "RF_TU_carried", "F_carried", "P0_carried",
           "hour_sin", "hour_cos", "day_sin", "day_cos"]
STATS = {c: {"mean": m, "std": s} for c, m, s in
         [("TT_TU", 10, 8), ("RF_TU", 76, 20), ("R1", 0.08, 0.5), ("SD_SO", 16, 24), ("F", 2.3, 1.3), ("P0", 973, 8)]}


def coded_split(name: str, n: int, seed: int):
    """Synthetic split whose 20 columns follow the real layout (flags 0/1, rain gaps via R1_missing)."""
    split = synthetic_split(name, n, seed)
    rng = np.random.default_rng(seed + 10)
    x = rng.normal(size=(n, 48, 20)).astype(np.float32)
    x[:, :, 6:16] = (rng.random((n, 48, 10)) < 0.05).astype(np.float32)
    x[:, :, 2] = split.y[:, None] + rng.normal(scale=0.3, size=(n, 48))  # rain feature carries the label signal
    split.x = x
    return split


def wrap(adapter, head, codec, split, name: str = "") -> ExplainableModel:
    adapter.set_trainable(False)
    adapter.train_mode(False)
    return ExplainableModel(name or adapter.name, "frozen", adapter.label, 3, True, "cpu",
                            adapter_forward(adapter, head.eval(), codec, split))


def random_head(dim: int, signed_log: bool = True) -> FeatureHead:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(30, dim))
    return FeatureHead.from_probe(fit_probe(z, np.resize([0, 1, 2], 30), z, np.resize([0, 1, 2], 30),
                                            signed_log=signed_log, c_grid=(1.0,)))


class CodecTests(unittest.TestCase):
    def test_rain_gaps_and_inverse_scaling(self):
        codec = FeatureCodec(COLUMNS, STATS)
        x = torch.zeros(1, 4, 20)
        x[0, 1, COLUMNS.index("R1_missing")] = 1
        x[0, :, COLUMNS.index("P0")] = 1.0
        channels = codec.ttm_channels(x)
        self.assertTrue(torch.isnan(channels[0, 1, 0]))
        self.assertAlmostEqual(float(channels[0, 0, 0]), 0.08, places=5)
        self.assertAlmostEqual(float(channels[0, 0, TTM_CHANNELS.index("P0")]), 981.0, places=3)
        self.assertEqual(len(codec.timestral_past), 15)

    @unittest.skipUnless((ROOT / "data/processed/precipitation_classification_v1/manifest.json").exists(),
                         "classification dataset not built")
    def test_codec_reproduces_benchmark_inputs_on_real_data(self):
        from benchmark.data import load_split
        from classification_data import load_classification_bundle
        directory = ROOT / "data/processed/precipitation_classification_v1"
        codec = FeatureCodec.from_dataset(directory)
        split = load_split(load_classification_bundle(directory), 3, "validation", max_cases=200)
        x = torch.as_tensor(split.x)
        channels = codec.ttm_channels(x).numpy()
        np.testing.assert_array_equal(np.isnan(channels), np.isnan(split.channels))
        np.testing.assert_allclose(np.nan_to_num(channels), np.nan_to_num(split.channels), rtol=1e-6, atol=1e-3)
        inputs = codec.timestral_inputs(x, torch.as_tensor(split.known[:, :, x.shape[1]:]))
        self.assertEqual(codec.timestral_past, split.past_names)
        np.testing.assert_allclose(inputs["past"].numpy(), split.past, rtol=1e-6, atol=1e-3)
        np.testing.assert_allclose(np.nan_to_num(inputs["target"][:, 0].numpy()), np.nan_to_num(split.target), atol=1e-4)
        np.testing.assert_array_equal(inputs["known"].numpy(), split.known)


class MethodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = FeatureCodec(COLUMNS, STATS)
        cls.train, cls.evaluation = coded_split("train", 60, 0), coded_split("evaluation", 30, 1)
        cls.baseline = mean_baseline(cls.train)
        cls.idx = select_cases(cls.evaluation, 4)

    def test_case_selection_is_stratified(self):
        self.assertEqual(len(self.idx), 12)
        self.assertEqual(np.bincount(self.evaluation.y[self.idx], minlength=3).tolist(), [4, 4, 4])

    def test_integrated_gradients_are_complete_for_every_differentiable_model(self):
        torch.manual_seed(0)
        models = [
            wrap(LSTMAdapter("cpu", 20), torch.nn.Identity(), self.codec, self.evaluation),
            wrap(TTMAdapter(tiny_ttm(), "cpu"), random_head(18), self.codec, self.evaluation),
            wrap(TTMAdapter(tiny_ttm(20), "cpu", channel_set="all"), random_head(60), self.codec, self.evaluation),
        ]
        x = self.evaluation.x[self.idx]
        for model in models:
            attribution, error = integrated_gradients(model, x, self.idx, self.baseline, "wet", steps=64, batch_size=256)
            self.assertEqual(attribution.shape, (len(self.idx), 48, 20), model.name)
            self.assertTrue(np.isfinite(attribution).all(), model.name)
            difference = np.abs(attribution.sum(axis=(1, 2)) - error)
            # Midpoint-rule IG: the attributions must add up to f(x) - f(baseline) up to discretization error.
            self.assertLess(np.abs(error).mean(), 0.1 * difference.mean() + 1e-3, model.name)

    def test_timestral_is_explained_without_gradients(self):
        from benchmark.xai import gradient_faithful
        adapter = TimestralAdapter(tiny_timestral(), "cpu")
        self.assertFalse(gradient_faithful(adapter))
        model = wrap(adapter, random_head(27), self.codec, self.evaluation)
        model.differentiable = gradient_faithful(adapter)
        with self.assertRaises(ValueError):
            integrated_gradients(model, self.evaluation.x[:2], np.arange(2), self.baseline, "wet")
        occluded = occlusion(model, self.evaluation.x[self.idx[:3]], self.idx[:3], self.baseline, "wet", window=12)
        self.assertEqual(occluded.shape, (3, 4, 20))
        self.assertTrue(np.isfinite(occluded).all())

    def test_tivit_is_explained_without_gradients(self):
        from benchmark.adapters import TiViTAdapter
        from benchmark.xai import gradient_faithful
        from tests.test_benchmark import tiny_clip
        from tivit_classifier import time_images
        # A flat reference channel (no rain) makes the image jump within alpha < 1e-6 of the IG path.
        rain = torch.zeros(1, 48, 1)
        rain[0, 40:44, 0] = torch.tensor([.2, 1., .5, .1])
        means = [float(time_images(alpha * rain).mean()) for alpha in (0.0, 1e-6, 1.0)]
        self.assertGreater(means[1] - means[0], 0.9 * (means[2] - means[0]))
        adapter = TiViTAdapter("cpu", model=tiny_clip(), layer=2)
        self.assertFalse(gradient_faithful(adapter))
        model = wrap(adapter, random_head(20 * 32, signed_log=False), self.codec, self.evaluation)
        model.differentiable = gradient_faithful(adapter)
        occluded = occlusion(model, self.evaluation.x[self.idx[:2]], self.idx[:2], self.baseline, "class2", window=24)
        self.assertEqual(occluded.shape, (2, 2, 20))
        self.assertTrue(np.isfinite(occluded).all())

    def test_completeness_check(self):
        from benchmark.xai import ig_complete
        self.assertTrue(ig_complete(np.array([0.001, -0.002]), np.array([0.2, 0.3])))
        self.assertFalse(ig_complete(np.array([0.2, 0.03]), np.array([0.2, 0.03])))
        self.assertTrue(ig_complete(np.array([1e-4]), np.array([1e-4])))  # negligible output change

    def test_occlusion_and_permutation_find_the_informative_feature(self):
        from sklearn.linear_model import LogisticRegression
        flat = LogisticRegression(max_iter=2000).fit(self.train.x.reshape(60, -1), self.train.y)

        def forward(x, idx):
            return torch.as_tensor(flat.predict_proba(x.detach().cpu().numpy().reshape(len(x), -1)), dtype=torch.float32)

        model = ExplainableModel("hgb", "supervised", "test", 3, False, "cpu", forward)
        occluded = occlusion(model, self.evaluation.x[self.idx], self.idx, self.baseline, "wet", window=6)
        self.assertEqual(occluded.shape, (len(self.idx), 8, 20))
        self.assertEqual(int(np.abs(occluded).mean(axis=(0, 1)).argmax()), COLUMNS.index("R1"))
        table = permutation_importance(model, self.evaluation, np.arange(30), COLUMNS, repeats=2)
        self.assertEqual(len(table), 23)
        features = table[table.kind == "feature"].set_index("group")
        self.assertEqual(features.brier_increase.idxmax(), "R1")
        with self.assertRaises(ValueError):
            integrated_gradients(model, self.evaluation.x[:2], np.arange(2), self.baseline, "wet")


class ShapTests(unittest.TestCase):
    @staticmethod
    def model(score) -> ExplainableModel:
        """P(class 2) = score(x) in [0, 0.5]; the rest split evenly between classes 0 and 1."""
        def forward(x, idx):
            p2 = score(x)
            return torch.stack([(1 - p2) / 2, (1 - p2) / 2, p2], dim=1)
        return ExplainableModel("test", "frozen", "test", 3, False, "cpu", forward)

    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(3, 48, 20)).astype(np.float32)
        self.background = np.zeros((48, 20), dtype=np.float32)
        self.weights = torch.as_tensor(rng.normal(size=20) * 0.01, dtype=torch.float32)

    def test_additive_model_is_recovered_with_sampled_coalitions(self):
        from benchmark.xai import kernel_shap
        model = self.model(lambda x: 0.25 + (x.mean(dim=1) * self.weights).sum(dim=1))
        result = kernel_shap(model, self.x, np.arange(3), self.background, ["class2"], "features", samples=64)["class2"]
        expected = self.x.mean(axis=1) * self.weights.numpy()
        np.testing.assert_allclose(result["values"], expected, atol=1e-5)
        np.testing.assert_allclose(result["values"].sum(axis=1), result["output"] - result["base"], atol=1e-6)

    def test_interaction_is_split_evenly_with_exact_enumeration(self):
        from benchmark.xai import kernel_shap
        # Only the product of the first and the last 6-h block matters: both get half, all other blocks zero.
        model = self.model(lambda x: 0.25 + 0.1 * torch.tanh(x[:, :6, 2].mean(dim=1) * x[:, 42:, 2].mean(dim=1)))
        result = kernel_shap(model, self.x, np.arange(3), self.background, ["class2", "wet"], "events", window=6,
                             samples=256)
        values = result["class2"]["values"]
        self.assertEqual(values.shape, (3, 8))
        np.testing.assert_allclose(values[:, 1:7], 0, atol=1e-6)
        np.testing.assert_allclose(values[:, 0], values[:, 7], atol=1e-6)
        np.testing.assert_allclose(result["wet"]["values"], values / 2, atol=1e-6)  # P(wet) = 0.5 + P(class 2) / 2


class ReportTests(unittest.TestCase):
    def test_xai_report_builds_all_figures_and_tables(self):
        from benchmark.xai_report import build_xai_report
        from run_xai import explain
        codec = FeatureCodec(COLUMNS, STATS)
        splits = {"train": coded_split("train", 60, 0), "evaluation": coded_split("evaluation", 30, 1)}
        models = [wrap(LSTMAdapter("cpu", 20), torch.nn.Identity(), codec, splits["evaluation"]),
                  wrap(TTMAdapter(tiny_ttm(), "cpu"), random_head(18), codec, splits["evaluation"])]
        args = Namespace(cases_per_class=3, targets=["wet", "class2"], methods=["ig", "occlusion", "permutation", "shap"],
                         ig_steps=8, ig_references=2, window=12, shap_samples=32, perm_cases=30, perm_repeats=1,
                         batch_size=128)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model in models:
                out = root / "xai" / "h03" / model.key
                out.mkdir(parents=True)
                explain(model, splits, COLUMNS, args, out)
                record = json.loads((out / "run.json").read_text())
                self.assertIn("ig_wet", record["seconds"])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                build_xai_report(root)
            self.assertNotIn("übersprungen", output.getvalue())
            figures = {p.name for p in (root / "xai" / "abbildungen").glob("*.png")}
            for stem in ("xai_01_merkmale_wet_h03", "xai_02_zeitprofil_wet_h03", "xai_03_heatmaps_wet_h03",
                         "xai_04_permutation_h03", "xai_05_uebereinstimmung_wet_h03", "xai_07_shap_class2_h03"):
                self.assertIn(f"{stem}.png", figures)
            self.assertTrue(any(name.startswith("xai_06_beispiel_wet_h03") for name in figures))
            tables = root / "xai" / "tabellen"
            importance = pd.read_csv(tables / "merkmale_ig_wet_h03.csv", index_col=0)
            np.testing.assert_allclose(importance.sum().to_numpy(), 1.0, atol=1e-6)
            shap_time = pd.read_csv(tables / "shap_zeit_wet_h03.csv", index_col=0)
            self.assertEqual(shap_time.index[0], "-48h bis -36h")
            self.assertEqual(len(shap_time), 4)
            self.assertTrue((tables / "xai_aufwand_und_pruefung.csv").exists())


if __name__ == "__main__":
    unittest.main()
