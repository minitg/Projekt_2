"""Benchmark pipeline checks on tiny random-weight models and synthetic cases (no downloads needed)."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from benchmark.adapters import LSTMAdapter, TiViTAdapter, TimestralAdapter, TTMAdapter, ttm_branch
from benchmark.common import block_bootstrap_ci, class_metrics, paired_difference_ci, per_case_scores
from benchmark.data import SplitData, TTM_CHANNELS
from benchmark.heads import FeatureHead, fit_probe
from benchmark.stages import (load_finetuned, measure_latency, predict_probabilities, run_count_baselines, run_finetune,
                              run_frozen, run_hgb_baseline, run_lstm)

LENGTH = 4


def synthetic_split(name: str, n: int, seed: int, horizon: int = 3) -> SplitData:
    rng = np.random.default_rng(seed)
    y = np.resize([0, 0, 0, 1, 1, 2], n)
    rng.shuffle(y)
    # Rain history informs the class so that training has a real signal.
    rain = rng.gamma(0.3, 1.0, size=(n, 48)).astype(np.float32) * (y[:, None] + 0.2)
    rain[rng.random(rain.shape) < 0.05] = np.nan
    channels = np.concatenate([rain[:, :, None], rng.normal(size=(n, 48, len(TTM_CHANNELS) - 1)).astype(np.float32)], axis=2)
    cases = pd.DataFrame({"case_id": [f"{name}_{i}" for i in range(n)],
                          "issue_time": pd.date_range("2024-01-01", periods=n, freq="97h", tz="UTC")})
    cases["target_end_inclusive"] = cases.issue_time + pd.Timedelta(hours=horizon)
    return SplitData(
        split=name, horizon=horizon, cases=cases, y=y, x=rng.normal(size=(n, 48, 20)).astype(np.float32),
        target=rain, past=rng.normal(size=(n, 15, 48)).astype(np.float32), past_names=[f"p{i}" for i in range(15)],
        known=rng.normal(size=(n, 4, 48 + LENGTH)).astype(np.float32), channels=channels, length=LENGTH,
        target_idx=np.arange(LENGTH - 3, LENGTH), days=cases.issue_time.dt.strftime("%Y-%m-%d").to_numpy(),
    )


def tiny_timestral(device="cpu"):
    from timestral.config import TimestralConfig
    from timestral.forecaster import TimestralForecaster
    from timestral.model import TimestralModel
    config = TimestralConfig(patch_size=8, d_model=32, num_heads=4, mlp_hidden_dim=64,
                             block_schedule=("time_variate", "time_variate"),
                             quantile_knots=(.1, .2, .3, .4, .5, .6, .7, .8, .9), block_size=4, context_length=64)
    torch.manual_seed(0)
    model = TimestralModel(config)
    model.transformer.rope.rebuild_inv_freq()
    return TimestralForecaster(model.to(device).eval())


def tiny_ttm(channels: int = len(TTM_CHANNELS)):
    from tsfm_public.toolkit.get_model import get_random_ttm
    torch.manual_seed(0)
    return get_random_ttm(52, 16, size="small", num_input_channels=channels)


def get_random_ttm_single_channel():
    """Published TTM checkpoints are channel independent; loading must override the channel count."""
    from tsfm_public.toolkit.get_model import get_random_ttm
    torch.manual_seed(0)
    return get_random_ttm(52, 16, size="small", num_input_channels=1)


def tiny_clip():
    from transformers import CLIPVisionConfig, CLIPVisionModel
    torch.manual_seed(0)
    config = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                              image_size=224, patch_size=32, projection_dim=16)
    return CLIPVisionModel(config)


class MetricTests(unittest.TestCase):
    def test_perfect_and_climatology_scores(self):
        y = np.array([0, 1, 2, 0, 0, 1])
        perfect = class_metrics(y, np.eye(3)[y], prior=[.5, .33, .17])
        self.assertAlmostEqual(perfect["brier_multiclass"], 0)
        self.assertAlmostEqual(perfect["rps"], 0)
        self.assertEqual(perfect["macro_f1"], 1.0)
        self.assertAlmostEqual(perfect["brier_skill_vs_climatology"], 1.0)

    def test_bootstrap_interval_contains_estimate_and_pair_difference_is_signed(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 3, 300)
        good = np.eye(3)[y] * .7 + .1
        bad = np.full((300, 3), 1 / 3)
        days = np.repeat(np.arange(30), 10)
        ci = block_bootstrap_ci(y, good, days, n_boot=200)
        point = per_case_scores(y, good)["brier_multiclass"].mean()
        self.assertLessEqual(ci["brier_multiclass"][0], point)
        self.assertGreaterEqual(ci["brier_multiclass"][1], point)
        diff = paired_difference_ci(per_case_scores(y, good)["brier_multiclass"],
                                    per_case_scores(y, bad)["brier_multiclass"], days, n_boot=200)
        self.assertLess(diff["mean"], 0)
        self.assertLess(diff["ci_high"], 0)


    def test_multi_seed_bootstrap_brackets_the_seed_mean(self):
        rng = np.random.default_rng(3)
        y = rng.integers(0, 3, 240)
        seeds = np.stack([np.eye(3)[y] * .6 + .13 + rng.normal(0, .02, (240, 3)) for _ in range(3)])
        seeds = seeds / seeds.sum(axis=2, keepdims=True)
        days = np.repeat(np.arange(24), 10)
        ci = block_bootstrap_ci(y, seeds, days, n_boot=200)
        mean = np.mean([per_case_scores(y, p)["brier_multiclass"].mean() for p in seeds])
        self.assertLessEqual(ci["brier_multiclass"][0], mean)
        self.assertGreaterEqual(ci["brier_multiclass"][1], mean)
        self.assertLessEqual(ci["macro_f1"][0], ci["macro_f1"][1])


class ProbeTests(unittest.TestCase):
    def test_probe_matches_sklearn_and_module(self):
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(1)
        z = rng.normal(size=(400, 6))
        y = (z[:, 0] + .5 * rng.normal(size=400) > 0).astype(int) + (z[:, 1] > 1).astype(int)
        probe = fit_probe(z[:300], y[:300], z[300:], y[300:], signed_log=False, c_grid=(1.0,))
        scaled = (z[:300] - probe.mean) / probe.scale
        reference = LogisticRegression(C=1.0, max_iter=5000, tol=1e-10).fit(scaled, y[:300])
        np.testing.assert_allclose(probe.predict_proba(z[300:]), reference.predict_proba((z[300:] - probe.mean) / probe.scale), atol=2e-3)
        head = FeatureHead.from_probe(probe)
        probabilities = torch.softmax(head(torch.as_tensor(z[300:])), 1).detach().numpy()
        np.testing.assert_allclose(probabilities, probe.predict_proba(z[300:]), atol=1e-4)

    def test_probe_ignores_numerically_constant_features(self):
        rng = np.random.default_rng(4)
        z = np.column_stack([rng.normal(size=120), 0.3 + rng.normal(scale=1e-9, size=120)])
        y = (z[:, 0] > 0).astype(int) + (z[:, 0] > 1).astype(int)
        probe = fit_probe(z, y, z, y, signed_log=False, c_grid=(1.0,))
        self.assertEqual(probe.info["constant_features"], 1)
        self.assertEqual(probe.scale[1], 1.0)
        self.assertTrue(np.all(probe.coefficients[:, 1] == 0))
        shifted = z.copy()
        shifted[:, 1] += 1e-3  # a drift that would be 1e6 standard deviations without the guard
        np.testing.assert_allclose(probe.predict_proba(shifted), probe.predict_proba(z), atol=1e-9)

    def test_head_training_mode_removes_common_feature_drift(self):
        rng = np.random.default_rng(5)
        z = rng.normal(scale=1e-3, size=(64, 10)) + 0.05
        probe = fit_probe(z, np.resize([0, 1, 2], 64), z, np.resize([0, 1, 2], 64), signed_log=False, c_grid=(1.0,))
        head = FeatureHead.from_probe(probe).train()
        batch = torch.as_tensor(z[:32])
        torch.testing.assert_close(head(batch), head(batch + 0.01), atol=1e-4, rtol=1e-4)

    def test_probe_roundtrip(self):
        rng = np.random.default_rng(2)
        z = rng.normal(size=(60, 4))
        y = np.resize([0, 1, 2], 60)
        probe = fit_probe(z, y, z, y, signed_log=True, c_grid=(.1, 1.0))
        with tempfile.TemporaryDirectory() as directory:
            probe.save(Path(directory) / "probe.npz")
            from benchmark.heads import Probe
            loaded = Probe.load(Path(directory) / "probe.npz")
        np.testing.assert_allclose(loaded.predict_proba(z), probe.predict_proba(z))


class AdapterTests(unittest.TestCase):
    def test_ttm_branch_choice(self):
        self.assertEqual(ttm_branch(4), "52-16-ft-r2.1")
        self.assertEqual(ttm_branch(25), "90-30-ft-r2.1")
        with self.assertRaises(ValueError):
            ttm_branch(31)

    def test_timestral_differentiable_forecast_matches_public_api(self):
        forecaster = tiny_timestral()
        adapter = TimestralAdapter(forecaster, "cpu")
        split = synthetic_split("train", 6, 0)
        batch = adapter.make_batch(split, np.arange(6))
        with torch.no_grad():
            ours = adapter.forecast(batch["target"], batch["past"], batch["known"], LENGTH)
        reference = forecaster.forecast(batch["target"], prediction_length=LENGTH, past_covariates=batch["past"],
                                        known_covariates=batch["known"]).quantiles
        torch.testing.assert_close(ours, reference, atol=1e-5, rtol=1e-5)
        adapter.set_trainable(True)
        features = adapter.encode(batch)
        self.assertEqual(features.shape, (6, 27))
        features.sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter.parameters()))

    def test_ttm_features_and_gradients(self):
        adapter = TTMAdapter(tiny_ttm(), "cpu")
        split = synthetic_split("train", 5, 0)
        batch = adapter.make_batch(split, np.arange(5))
        adapter.set_trainable(True)
        features = adapter.encode(batch)
        self.assertEqual(features.shape, (5, 3 * len(TTM_CHANNELS)))
        self.assertTrue(torch.isfinite(features).all())
        features.sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter.parameters()))

    def test_pretrained_loaders_read_local_checkpoints(self):
        from safetensors.torch import save_file
        forecaster = tiny_timestral()
        single_channel = get_random_ttm_single_channel()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "timestral").mkdir()
            forecaster.config.save(root / "timestral" / "config.json")
            save_file({k: v.contiguous() for k, v in forecaster.model.state_dict().items()}, str(root / "timestral" / "model.safetensors"))
            timestral = TimestralAdapter.from_pretrained("cpu", str(root / "timestral"), local_files_only=True)
            single_channel.save_pretrained(root / "ttm")
            ttm = TTMAdapter.from_pretrained("cpu", LENGTH, str(root / "ttm"), local_files_only=True)
        split = synthetic_split("train", 4, 0)
        self.assertEqual(timestral.encode(timestral.make_batch(split, np.arange(4))).shape, (4, 27))
        self.assertEqual(ttm.encode(ttm.make_batch(split, np.arange(4))).shape, (4, 3 * len(TTM_CHANNELS)))

    def test_ttm_frequency_token_checkpoint_runs(self):
        from tsfm_public.toolkit.get_model import get_random_ttm
        torch.manual_seed(0)
        model = get_random_ttm(52, 16, size="small", num_input_channels=len(TTM_CHANNELS),
                               resolution_prefix_tuning=True, frequency_token_vocab_size=10)
        adapter = TTMAdapter(model, "cpu")
        split = synthetic_split("train", 3, 0)
        features = adapter.encode(adapter.make_batch(split, np.arange(3)))
        self.assertTrue(torch.isfinite(features).all())
        self.assertEqual(adapter.metadata["frequency_token"], "hourly")

    def test_tivit_truncation_and_normalization_match_reference(self):
        from transformers import CLIPImageProcessor
        from tivit_classifier import time_images
        model = tiny_clip()
        adapter = TiViTAdapter("cpu", model=model, layer=2)
        split = synthetic_split("train", 2, 0)
        batch = adapter.make_batch(split, np.arange(2))
        features = adapter.encode(batch)
        self.assertEqual(features.shape, (2, 20 * 32))
        self.assertTrue(torch.allclose(features.norm(dim=1), torch.ones(2), atol=1e-5))
        # Reference: untruncated model, layer-2 hidden state, HF image processor.
        full = tiny_clip()
        images = time_images(batch["x"], 7, 1, 224)
        processor = CLIPImageProcessor(do_rescale=False)
        pixels = processor(images=list(images), do_rescale=False, return_tensors="pt")["pixel_values"]
        ours = (images - adapter.mean) / adapter.std
        self.assertLess(float((pixels - ours).abs().max()), 0.05)  # HF quantizes resized PIL images to 8 bit
        with torch.no_grad():
            hidden = full(pixel_values=ours, output_hidden_states=True).hidden_states[2]
        reference = torch.nn.functional.normalize(hidden.mean(1).reshape(2, -1), dim=1)
        torch.testing.assert_close(features, reference, atol=1e-5, rtol=1e-4)


class StageTests(unittest.TestCase):
    def test_frozen_then_finetune_end_to_end_with_tiny_ttm(self):
        splits = {n: synthetic_split(n, size, i) for i, (n, size) in enumerate([("train", 90), ("validation", 45), ("evaluation", 45)])}
        adapter = TTMAdapter(tiny_ttm(), "cpu")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = root / "runs.jsonl"
            frozen = run_frozen(adapter, splits, root / "frozen", batch_size=32, common={"tag": "test"},
                                registry=registry, latency_cases=8, c_grid=(.1, 1.0))
            for name in ("scores.csv", "predictions.parquet", "run.json", "probe.npz"):
                self.assertTrue((root / "frozen" / name).exists(), name)
            record = json.loads((root / "frozen" / "run.json").read_text())
            self.assertIn("encode_train", record["timing_seconds"])
            self.assertIn("batch_1", record["latency"])
            before = {k: v.clone() for k, v in adapter.state_dict().items()}
            result = run_finetune(adapter, splits, frozen["probe"], root / "ft", batch_size=32, epochs=2,
                                  lr_backbone=1e-4, head_ratio=10.0, seed=0, common={"tag": "test"}, registry=registry,
                                  latency_cases=8)
            history = pd.read_csv(root / "ft" / "history.csv")
            self.assertEqual(history.epoch.tolist(), [0, 1, 2])  # epoch 0 = frozen probe
            frozen_scores = pd.read_csv(root / "frozen" / "scores.csv").set_index("split")
            tuned_scores = pd.read_csv(root / "ft" / "scores.csv").set_index("split")
            self.assertLessEqual(tuned_scores.loc["validation", "brier_multiclass"],
                                 frozen_scores.loc["validation", "brier_multiclass"] + 1e-5)
            self.assertTrue((root / "ft" / "checkpoint.safetensors").exists())
            ft = json.loads((root / "ft" / "run.json").read_text())
            self.assertGreater(ft["training"]["fine_tuning_seconds"], 0)
            self.assertGreater(ft["parameters"]["trainable"], 0)
            scores = pd.read_csv(root / "ft" / "scores.csv")
            self.assertEqual(set(scores.split), {"validation", "evaluation"})
            # The adapter is reset so that the next fine-tuning run starts from the pretrained weights.
            for key, value in adapter.state_dict().items():
                torch.testing.assert_close(value, before[key])
            self.assertEqual(len(registry.read_text().splitlines()), 2)
            self.assertEqual(result["record"]["stage"], "finetuned")
            # A restored checkpoint reproduces the stored evaluation probabilities.
            head = load_finetuned(adapter, root / "ft", frozen["probe"])
            restored, _ = predict_probabilities(adapter, head, splits["evaluation"], 32)
            stored = pd.read_parquet(root / "ft" / "predictions.parquet")
            stored = stored[stored.split == "evaluation"][["p_class0", "p_class1", "p_class2"]].to_numpy()
            np.testing.assert_allclose(restored, stored, atol=1e-5)

    def test_latency_reports_single_case_and_batched_inference(self):
        split = synthetic_split("evaluation", 20, 3)
        adapter = TimestralAdapter(tiny_timestral(), "cpu")
        probe = fit_probe(np.random.default_rng(0).normal(size=(30, 27)), np.resize([0, 1, 2], 30),
                          np.random.default_rng(1).normal(size=(30, 27)), np.resize([0, 1, 2], 30),
                          signed_log=True, c_grid=(1.0,))
        result = measure_latency(adapter, FeatureHead.from_probe(probe), split, n_cases=12, batch_sizes=[1, 6],
                                 repeats=1, warmup=1)
        self.assertEqual(result["n_cases"], 12)
        self.assertGreater(result["batch_1"]["p50_ms"], 0)
        self.assertGreater(result["batch_6"]["cases_per_second"], 0)


def build_synthetic_run(root: Path, horizons=(3, 6)) -> None:
    """Tiny TTM variants (frozen + 2 fine-tuning seeds), LSTM (2 seeds), gradient boosting and count baselines."""
    for horizon in horizons:
        splits = {n: synthetic_split(n, size, i, horizon) for i, (n, size) in enumerate(
            [("train", 60), ("validation", 45), ("evaluation", 60)])}
        adapters = [TTMAdapter(tiny_ttm(), "cpu"), TTMAdapter(tiny_ttm(20), "cpu", channel_set="all")]
        for adapter in adapters:
            base = root / f"h{horizon:02d}" / adapter.name
            common = {"tag": "synthetic", "load_seconds": 0.5, "batch_size": 32}
            frozen = run_frozen(adapter, splits, base / "frozen", batch_size=32, common=common, latency_cases=8, c_grid=(.1, 1.0))
            for seed in (0, 1):
                run_finetune(adapter, splits, frozen["probe"], base / "finetuned" / f"lr1e-04_seed{seed}", batch_size=32,
                             epochs=2, lr_backbone=1e-4, head_ratio=10.0, seed=seed, common=common, latency_cases=8,
                             save_checkpoint=False)
        for seed in (0, 1):
            run_lstm(LSTMAdapter("cpu", 20), splits, root / f"h{horizon:02d}" / "lstm" / "supervised" / f"seed{seed}",
                     seed=seed, common={"tag": "synthetic"}, epochs=2, batch_size=32, latency_cases=8)
        run_hgb_baseline(splits, root / f"h{horizon:02d}" / "hgb" / "supervised", common={"tag": "synthetic"})
        run_count_baselines(splits, root / f"h{horizon:02d}", threshold=3.0, common={"tag": "synthetic"})


class AnalysisTests(unittest.TestCase):
    def test_analysis_writes_tables_latex_findings_and_all_figures(self):
        import contextlib
        import io
        from benchmark.report import build_report
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_synthetic_run(root)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                build_report(root, n_boot=60)
            self.assertNotIn("übersprungen", output.getvalue())
            figures = {p.name for p in (root / "analysis" / "abbildungen").glob("*.png")}
            for horizon in ("h03", "h06"):
                for stem in ("01_uebersicht", "02_roc_pr", "03_kalibrierung", "04_konfusion", "05_klassen", "06_jahresgang",
                             "07_finetuning_gewinn", "08_guete_vs_zeit", "09_lernkurven", "10_zeitaufwand"):
                    self.assertIn(f"{stem}_{horizon}.png", figures)
            self.assertIn("11_horizonte.png", figures)
            tables = root / "analysis" / "tabellen"
            for name in ("ergebnisse_h03.csv", "ergebnisse_h03.md", "ergebnisse_h03.tex", "laufzeit_h03.tex", "klassen_h03.csv",
                         "rangfolge_h03.csv", "jahresgang_h03.csv", "finetuning_gewinn.csv"):
                self.assertTrue((tables / name).exists(), name)
            latex = (tables / "ergebnisse_h03.tex").read_text(encoding="utf-8")
            self.assertIn(r"\toprule", latex)
            self.assertIn(r"\textbf{", latex)
            findings = (root / "analysis" / "befunde.md").read_text(encoding="utf-8")
            self.assertIn("Fine-Tuning", findings)
            self.assertIn("Beste Wahrscheinlichkeitsgüte", findings)
            summary = pd.read_csv(root / "report" / "summary_evaluation.csv")
            self.assertIn("climatology", set(summary.model))
            self.assertTrue({"ttm", "ttm_all", "lstm", "hgb", "markov", "saisonal"} <= set(summary.model))
            self.assertTrue(summary.query("stage == 'finetuned'").n_runs.eq(2).all())
            self.assertEqual(int(summary.query("model == 'lstm'").n_runs.iloc[0]), 2)
            pairs = pd.read_csv(root / "report" / "paired_comparisons.csv")
            self.assertTrue(pairs.a.str.contains("climatology").any() or pairs.b.str.contains("climatology").any())
            # Raw metrics recomputed from predictions agree with the per-run scores.
            scores = pd.read_csv(root / "h03" / "hgb" / "supervised" / "scores.csv").set_index("split")
            raw = summary.query("model == 'hgb' and horizon_h == 3").iloc[0]
            self.assertAlmostEqual(raw.brier_multiclass, scores.loc["evaluation", "brier_multiclass"], places=9)
            calibrated = pd.read_csv(root / "report" / "summary_evaluation_kalibriert.csv")
            self.assertTrue(calibrated.query("model != 'climatology'").temperature.gt(0).all())
            self.assertTrue((root / "analysis_kalibriert" / "befunde.md").exists())
            self.assertIn("temperatur-kalibriert", (root / "analysis_kalibriert" / "befunde.md").read_text(encoding="utf-8"))

    def test_results_archive_roundtrip_excludes_weights_and_rejects_unsafe_paths(self):
        import zipfile
        from benchmark.common import pack_results, unpack_results
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs" / "demo"
            (run / "h03" / "ttm" / "frozen").mkdir(parents=True)
            (run / "h03" / "ttm" / "frozen" / "run.json").write_text("{}")
            (run / "h03" / "ttm" / "frozen" / "checkpoint.safetensors").write_bytes(b"x" * 10)
            archive = pack_results(run)
            with zipfile.ZipFile(archive) as zipped:
                names = zipped.namelist()
            self.assertIn("demo/h03/ttm/frozen/run.json", [n.replace("\\", "/") for n in names])
            self.assertFalse(any("checkpoint" in n for n in names))
            extracted = unpack_results(archive, root / "local")
            self.assertTrue((extracted / "h03" / "ttm" / "frozen" / "run.json").exists())
            evil = root / "evil.zip"
            with zipfile.ZipFile(evil, "w") as zipped:
                zipped.writestr("../outside.txt", "x")
            with self.assertRaises(ValueError):
                unpack_results(evil, root / "local2")

    def test_prune_keeps_only_checkpoints_of_the_validation_selected_learning_rate(self):
        from run_benchmark import prune_checkpoints
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "finetuned"
            briers = {"lr1e-05": [0.30, 0.32], "lr3e-05": [0.25, 0.27]}
            for lr, values in briers.items():
                for seed, value in enumerate(values):
                    run = root / f"{lr}_seed{seed}"
                    run.mkdir(parents=True)
                    (run / "run.json").write_text(json.dumps({"status": "complete"}))
                    pd.DataFrame({"split": ["validation", "evaluation"], "brier_multiclass": [value, 0.0]}).to_csv(
                        run / "scores.csv", index=False)
                    (run / "checkpoint.safetensors").write_bytes(b"x")
            prune_checkpoints(root)
            kept = sorted(p.parent.name for p in root.glob("*/checkpoint.safetensors"))
            self.assertEqual(kept, ["lr3e-05_seed0", "lr3e-05_seed1"])

    def test_temperature_fit_recovers_overconfidence(self):
        from benchmark.report import apply_temperature, fit_temperature
        rng = np.random.default_rng(6)
        logits = rng.normal(size=(4000, 3)) * 2
        true_p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y = np.array([rng.choice(3, p=p) for p in true_p])
        overconfident = apply_temperature(true_p, 0.5)  # sharpened by a factor 2
        self.assertAlmostEqual(fit_temperature(overconfident, y), 2.0, delta=0.2)

    def test_latex_marks_the_best_value_and_escapes_text(self):
        from benchmark.analysis import to_latex
        frame = pd.DataFrame({"Modell": ["a_b", "c"], "Stufe": ["x", "y"], "Brier": [0.2, 0.1], "F1": [0.3, 0.4]})
        text = to_latex(frame, "Test 50%", "tab:x", {"Brier": True, "F1": False})
        self.assertIn(r"a\_b", text)
        self.assertIn(r"\textbf{0.100}", text)
        self.assertIn(r"\textbf{0.400}", text)
        self.assertNotIn(r"\textbf{0.200}", text)


if __name__ == "__main__":
    unittest.main()
