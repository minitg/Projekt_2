"""Tables and statistics from a finished benchmark run directory (figures live in benchmark/analysis.py)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.common import (
    block_bootstrap_ci, class_metrics, paired_difference_ci, read_json, seed_mean_terms,
)

HEADLINE_METRICS = ["brier_multiclass", "brier_skill_vs_climatology", "rps", "log_loss", "macro_f1", "balanced_accuracy",
                    "accuracy", "wet_auc", "wet_ap", "heavy_auc", "heavy_ap", "class2_recall", "class2_precision",
                    "class2_f1", "ece_wet", "class0_recall", "class1_recall", "class0_precision", "class1_precision",
                    "class0_f1", "class1_f1"]
TIMING_COLUMNS = ["fine_tuning_seconds", "fine_tuning_wall_seconds", "fit_seconds", "seconds_per_epoch", "epochs_run",
                  "best_epoch", "time_to_best_epoch_seconds", "feature_and_probe_seconds", "latency_batch1_p50_ms",
                  "latency_batch1_p95_ms", "ms_per_case_batched", "cases_per_second_batched", "peak_gpu_memory_gb",
                  "inference_peak_gpu_memory_gb", "params_total", "params_trainable_in_stage", "load_seconds", "device",
                  "precision", "batch_size"]


@dataclass
class Entry:
    """Evaluation predictions of one headline model/stage (all seeds) on the shared case set."""
    horizon: int
    model: str
    stage: str
    label: str
    case_ids: np.ndarray
    y: np.ndarray
    issue_time: pd.DatetimeIndex
    probs: np.ndarray  # (seeds, cases, 3)
    seeds: list = field(default_factory=list)
    run_dirs: list = field(default_factory=list)
    temperatures: list = field(default_factory=list)

    @property
    def key(self) -> tuple:
        return (self.horizon, self.model, self.stage)

    @property
    def days(self) -> np.ndarray:
        return self.issue_time.strftime("%Y-%m-%d").to_numpy()

    @property
    def months(self) -> np.ndarray:
        return self.issue_time.month.to_numpy()


@dataclass
class ReportData:
    run_dir: Path
    runs: list
    table: pd.DataFrame
    headline: pd.DataFrame
    summary: pd.DataFrame
    summary_validation: pd.DataFrame
    pairs: pd.DataFrame
    entries: list
    calibrated: bool = False


def collect_runs(run_dir: Path) -> list[dict]:
    runs = []
    paths = sorted(set(run_dir.glob("h*/*/*/run.json")) | set(run_dir.glob("h*/*/*/*/run.json")))
    for path in paths:
        record = read_json(path)
        if record.get("status") != "complete" or not (path.parent / "scores.csv").exists():
            continue
        record["dir"] = path.parent
        training = record.get("training", {})
        record["seed"] = training.get("seed", 0)
        record["lr"] = training.get("lr_backbone", training.get("lr"))
        runs.append(record)
    return runs


def _timing_row(record: dict) -> dict:
    timing, training, latency = record.get("timing_seconds", {}), record.get("training", {}), record.get("latency", {})
    batch_keys = [k for k in latency if k.startswith("batch_") and k != "batch_1"]
    batch = latency[max(batch_keys, key=lambda k: int(k.split("_")[1]))] if batch_keys else {}
    if not batch and "inference_ms_per_case_evaluation" in timing:  # CPU-only reference models
        batch = {"ms_per_case_mean": timing["inference_ms_per_case_evaluation"],
                 "cases_per_second": 1000 / timing["inference_ms_per_case_evaluation"]}
    frozen_seconds = sum(v for k, v in timing.items() if k.startswith(("encode_", "probe_fit")))
    parameters = record.get("parameters", {})
    return {
        "load_seconds": record.get("load_seconds"),
        "fine_tuning_seconds": training.get("fine_tuning_seconds"),
        "fit_seconds": training.get("fit_seconds"),  # supervised/reference models trained from scratch
        "seconds_per_epoch": training.get("seconds_per_epoch"),
        "epochs_run": training.get("epochs_run"), "best_epoch": training.get("best_epoch"),
        "time_to_best_epoch_seconds": training.get("time_to_best_epoch_seconds"),
        "feature_and_probe_seconds": frozen_seconds if record["stage"] == "frozen" else None,
        "latency_batch1_p50_ms": latency.get("batch_1", {}).get("p50_ms"),
        "latency_batch1_p95_ms": latency.get("batch_1", {}).get("p95_ms"),
        "ms_per_case_batched": batch.get("ms_per_case_mean"), "cases_per_second_batched": batch.get("cases_per_second"),
        # stage peak = feature extraction + probe (frozen) or training (fine-tuned)
        "peak_gpu_memory_gb": record.get("peak_gpu_memory_gb"),
        "inference_peak_gpu_memory_gb": latency.get("peak_gpu_memory_gb"),
        "fine_tuning_wall_seconds": training.get("fine_tuning_wall_seconds"),
        "params_total": parameters.get("total"), "params_trainable_in_stage": parameters.get("trainable"),
        "device": record.get("device"), "precision": record.get("precision"), "batch_size": record.get("batch_size"),
    }


def long_table(runs: list[dict]) -> pd.DataFrame:
    frames = []
    for record in runs:
        scores = pd.read_csv(record["dir"] / "scores.csv")
        scores["run_dir"] = str(record["dir"])
        scores["label"] = record.get("label", record["model"])
        for key, value in _timing_row(record).items():
            scores[key] = value
        frames.append(scores)
    return pd.concat(frames, ignore_index=True)


def select_headline(table: pd.DataFrame) -> pd.DataFrame:
    """Fine-tuned runs: the LR with the best mean *validation* Brier; evaluation never selects."""
    keep = []
    for (_, _), group in table.groupby(["horizon_h", "model"]):
        fine = group[group.stage == "finetuned"]
        if not fine.empty:
            validation = fine[fine.split == "validation"].groupby("lr").brier_multiclass.mean()
            keep.append(fine[np.isclose(fine.lr, validation.idxmin())])
        keep.append(group[group.stage != "finetuned"])
    return pd.concat(keep, ignore_index=True)


def summarize(headline: pd.DataFrame, split: str = "evaluation") -> pd.DataFrame:
    rows = []
    selected = headline[headline.split == split]
    for (horizon, model, stage), group in selected.groupby(["horizon_h", "model", "stage"]):
        row = {"horizon_h": horizon, "model": model, "stage": stage, "label": group.label.iloc[0],
               "n_runs": len(group), "n_cases": int(group.n.iloc[0]),
               "selected_lr": group.lr.iloc[0] if stage == "finetuned" else np.nan}
        for metric in HEADLINE_METRICS:
            if metric in group:
                row[metric] = group[metric].mean()
                row[f"{metric}_std"] = group[metric].std(ddof=0) if len(group) > 1 else np.nan
        for column in TIMING_COLUMNS:
            row[column] = group[column].mean() if group[column].dtype.kind in "fi" else group[column].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def fit_temperature(p_val: np.ndarray, y_val: np.ndarray) -> float:
    """Single temperature minimizing validation log-loss (post-hoc calibration, same for every model)."""
    from scipy.optimize import minimize_scalar
    log_p = np.log(np.clip(p_val, 1e-12, 1.0))
    index = np.arange(len(y_val))

    def nll(log_t: float) -> float:
        z = log_p / np.exp(log_t)
        z -= z.max(axis=1, keepdims=True)
        return float(-(z[index, y_val] - np.log(np.exp(z).sum(axis=1))).mean())

    return float(np.exp(minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded").x))


def apply_temperature(p: np.ndarray, temperature: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1.0)) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_prior(runs: list[dict], horizon: int) -> np.ndarray | None:
    counts = next((np.array(r["data"]["class_counts"]["train"], dtype=float) for r in runs
                   if r["horizon_h"] == horizon and "class_counts" in r.get("data", {})), None)
    return None if counts is None else counts / counts.sum()


def load_entries(headline: pd.DataFrame, runs: list[dict], calibrate: bool = False) -> list[Entry]:
    """Evaluation predictions of every headline model (all seeds) plus the climatology reference.

    calibrate=True rescales each run's probabilities with a temperature fitted on its validation predictions.
    """
    entries = []
    evaluation = headline[headline.split == "evaluation"]
    for (horizon, model, stage), group in evaluation.groupby(["horizon_h", "model", "stage"]):
        group = group.sort_values("seed")
        frames, probs, temperatures = [], [], []
        for directory in group.run_dir:
            frame = pd.read_parquet(Path(directory) / "predictions.parquet")
            evaluation_frame = frame[frame.split == "evaluation"].sort_values("case_id").reset_index(drop=True)
            p = evaluation_frame[["p_class0", "p_class1", "p_class2"]].to_numpy()
            if calibrate:
                validation = frame[frame.split == "validation"]
                temperature = fit_temperature(validation[["p_class0", "p_class1", "p_class2"]].to_numpy(),
                                              validation.target_class.to_numpy(dtype=int))
                p = apply_temperature(p, temperature)
                temperatures.append(temperature)
            frames.append(evaluation_frame)
            probs.append(p)
        if any(not f.case_id.equals(frames[0].case_id) for f in frames):
            raise ValueError(f"seeds of {model}/{stage} disagree on the evaluation cases")
        entries.append(Entry(int(horizon), model, stage, group.label.iloc[0], frames[0].case_id.to_numpy(),
                             frames[0].target_class.to_numpy(), pd.DatetimeIndex(pd.to_datetime(frames[0].issue_time)),
                             np.stack(probs), group.seed.tolist(), group.run_dir.tolist(), temperatures))
    for horizon in sorted({e.horizon for e in entries}):
        reference = next(e for e in entries if e.horizon == horizon)
        prior = train_prior(runs, horizon)
        if prior is None:
            continue
        entries.append(Entry(horizon, "climatology", "reference", "Klimatologie", reference.case_ids, reference.y,
                             reference.issue_time, np.tile(prior, (1, len(reference.y), 1)), [0], []))
    return entries


def entry_metrics(entry: Entry, prior) -> dict:
    """Evaluation metrics as mean (and std) over the entry's seeds."""
    per_seed = [class_metrics(entry.y, p, prior) for p in entry.probs]
    row = {"horizon_h": entry.horizon, "model": entry.model, "stage": entry.stage}
    for metric in HEADLINE_METRICS:
        values = np.array([s[metric] for s in per_seed], dtype=float)
        row[metric] = float(values.mean())
        row[f"{metric}_std"] = float(values.std()) if len(values) > 1 else np.nan
    if entry.temperatures:
        row["temperature"] = float(np.mean(entry.temperatures))
    return row


def climatology_row(entry: Entry) -> dict:
    prior = entry.probs[0, 0]
    metrics = class_metrics(entry.y, entry.probs[0], prior)
    return {"horizon_h": entry.horizon, "model": "climatology", "stage": "reference", "label": entry.label,
            "n_runs": 1, "n_cases": len(entry.y), **{m: metrics[m] for m in HEADLINE_METRICS if m in metrics}}


def intervals_table(entries: list[Entry], n_boot: int) -> pd.DataFrame:
    rows = []
    for e in entries:
        ci = block_bootstrap_ci(e.y, e.probs, e.days, n_boot=n_boot)
        rows.append({"horizon_h": e.horizon, "model": e.model, "stage": e.stage,
                     **{f"{m}_ci_low": v[0] for m, v in ci.items()}, **{f"{m}_ci_high": v[1] for m, v in ci.items()}})
    return pd.DataFrame(rows)


def pairs_table(entries: list[Entry], n_boot: int = 2000) -> pd.DataFrame:
    """All pairwise differences of the seed-averaged per-case scores within a horizon (day-block bootstrap)."""
    rows = []
    for horizon in sorted({e.horizon for e in entries}):
        group = [e for e in entries if e.horizon == horizon]
        terms = {e.key: seed_mean_terms(e.y, e.probs) for e in group}
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if not np.array_equal(a.case_ids, b.case_ids):
                    continue
                for metric in ("brier_multiclass", "rps", "log_loss"):
                    result = paired_difference_ci(terms[a.key][metric], terms[b.key][metric], a.days, n_boot=n_boot)
                    rows.append({"horizon_h": horizon, "a": f"{a.model}/{a.stage}", "b": f"{b.model}/{b.stage}",
                                 "metric": metric, "mean_difference_a_minus_b": result["mean"],
                                 "ci_low": result["ci_low"], "ci_high": result["ci_high"],
                                 "significant_95": bool(result["ci_low"] > 0 or result["ci_high"] < 0),
                                 "better": f"{a.model}/{a.stage}" if result["mean"] < 0 else f"{b.model}/{b.stage}"})
    return pd.DataFrame(rows)


def _markdown(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return "" if not np.isfinite(value) else (f"{value:.{digits}f}" if abs(value) < 1000 else f"{value:,.0f}")
        return "" if value is None else str(value)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(row[c]) for c in columns) + " |" for _, row in frame.iterrows()]
    return "\n".join(lines)


def write_summary(path: Path, summary: pd.DataFrame, pairs: pd.DataFrame, run_dir: Path) -> None:
    environment = read_json(run_dir / "environment.json") if (run_dir / "environment.json").exists() else {}
    gpu = environment.get("gpu", {})
    lines = [f"# Benchmark summary: {run_dir.name}", "",
             f"Hardware: {gpu.get('name', environment.get('platform', 'n/a'))}; torch {environment.get('packages', {}).get('torch', '?')}; "
             f"commit {str(environment.get('git_commit'))[:8]}{' (dirty)' if environment.get('git_dirty') else ''}.", "",
             "Evaluation = retrospective 2024 (explored before, not an untouched test). Fine-tuned rows use the learning "
             "rate with the best mean validation Brier; values are means over seeds. Lower is better for "
             "Brier, RPS and log-loss.", ""]
    for horizon, group in summary.groupby("horizon_h"):
        quality = ["label", "stage", "brier_multiclass", "brier_skill_vs_climatology", "rps", "macro_f1",
                   "balanced_accuracy", "wet_auc", "heavy_ap", "class2_recall", "ece_wet"]
        lines += [f"## Horizon {horizon} h: quality (evaluation)", "", _markdown(group, [c for c in quality if c in group]), ""]
        cost = ["label", "stage", "fine_tuning_seconds", "fine_tuning_wall_seconds", "seconds_per_epoch", "epochs_run",
                "latency_batch1_p50_ms", "ms_per_case_batched", "peak_gpu_memory_gb", "params_total", "device"]
        lines += [f"## Horizon {horizon} h: runtime and resources", "",
                  _markdown(group[group.model != "climatology"], [c for c in cost if c in group]), ""]
        if not pairs.empty:
            sub = pairs[(pairs.horizon_h == horizon) & (pairs.metric == "brier_multiclass")]
            lines += [f"## Horizon {horizon} h: paired Brier differences (day-block bootstrap, 95% CI)", "",
                      _markdown(sub, ["a", "b", "mean_difference_a_minus_b", "ci_low", "ci_high", "significant_95", "better"], 5), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_data(run_dir: Path, n_boot: int = 1000, calibrate: bool = False) -> ReportData | None:
    run_dir = Path(run_dir)
    runs = collect_runs(run_dir)
    if not runs:
        return None
    table = long_table(runs)
    headline = select_headline(table)
    entries = load_entries(headline, runs, calibrate)
    timing = summarize(headline)
    timing = timing.drop(columns=[c for c in timing if any(c == m or c == f"{m}_std" for m in HEADLINE_METRICS)])
    metrics = pd.DataFrame([entry_metrics(e, train_prior(runs, e.horizon)) for e in entries if e.model != "climatology"])
    summary = timing.merge(metrics, on=["horizon_h", "model", "stage"], how="left")
    summary = summary.merge(intervals_table(entries, n_boot), on=["horizon_h", "model", "stage"], how="left")
    reference = [climatology_row(e) for e in entries if e.model == "climatology"]
    summary = pd.concat([summary, pd.DataFrame(reference)], ignore_index=True)
    return ReportData(run_dir, runs, table, headline, summary, summarize(headline, "validation"),
                      pairs_table(entries), entries, calibrate)


def write_tables(data: ReportData, out: Path, suffix: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    data.summary.to_csv(out / f"summary_evaluation{suffix}.csv", index=False)
    data.pairs.to_csv(out / f"paired_comparisons{suffix}.csv", index=False)
    write_summary(out / f"summary{suffix}.md", data.summary, data.pairs, data.run_dir)
    if not suffix:
        data.table.to_csv(out / "results_long.csv", index=False)
        data.summary_validation.to_csv(out / "summary_validation.csv", index=False)
        tuned = data.table[data.table.stage.isin(["finetuned", "supervised"]) & (data.table.split == "evaluation")]
        if not tuned.empty:
            tuned.to_csv(out / "finetune_runs.csv", index=False)  # every LR x seed, with its time


def build_report(run_dir: Path, n_boot: int = 1000, formats: tuple = ("png",), dpi: int = 170,
                 calibration: bool = True) -> Path:
    """Raw probabilities -> report/ + analysis/; temperature-calibrated -> *_kalibriert variants."""
    from benchmark.analysis import build_analysis
    run_dir = Path(run_dir)
    out = run_dir / "report"
    for calibrate in ((False, True) if calibration else (False,)):
        data = build_data(run_dir, n_boot, calibrate)
        if data is None:
            print(f"report: no finished runs in {run_dir}", flush=True)
            return out
        suffix = "_kalibriert" if calibrate else ""
        write_tables(data, out, suffix)
        build_analysis(data, run_dir / f"analysis{suffix}", formats, dpi)
        print(f"report written to {out} and {run_dir / ('analysis' + suffix)}", flush=True)
    return out
