"""Tables, confidence intervals and figures from a finished benchmark run directory."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.common import (
    block_bootstrap_ci, class_metrics, paired_difference_ci, per_case_scores, read_json,
)

HEADLINE_METRICS = ["brier_multiclass", "brier_skill_vs_climatology", "rps", "log_loss", "macro_f1", "balanced_accuracy",
                    "accuracy", "wet_auc", "heavy_ap", "class2_recall", "ece_wet"]
COLORS = {"tivit": "#1f77b4", "timestral": "#d95f02", "ttm": "#1b9e77", "hgb": "#7570b3", "climatology": "#7f7f7f"}
MARKERS = {"frozen": "o", "finetuned": "s", "supervised": "D", "reference": "x"}


def collect_runs(run_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(run_dir.glob("h*/*/*/run.json")) + sorted(run_dir.glob("h*/*/finetuned/*/run.json")):
        record = read_json(path)
        if record.get("status") != "complete" or not (path.parent / "scores.csv").exists():
            continue
        record["dir"] = path.parent
        training = record.get("training", {})
        record["seed"] = training.get("seed", 0)
        record["lr"] = training.get("lr_backbone")
        runs.append(record)
    return runs


def _timing_row(record: dict) -> dict:
    timing, training, latency = record.get("timing_seconds", {}), record.get("training", {}), record.get("latency", {})
    batch_keys = [k for k in latency if k.startswith("batch_") and k != "batch_1"]
    batch = latency[max(batch_keys, key=lambda k: int(k.split("_")[1]))] if batch_keys else {}
    if not batch and "inference_ms_per_case_evaluation" in timing:  # CPU-only reference models
        batch = {"ms_per_case_mean": timing["inference_ms_per_case_evaluation"],
                 "cases_per_second": 1000 / timing["inference_ms_per_case_evaluation"]}
    frozen_seconds = sum(v for k, v in timing.items() if k.startswith(("encode_", "probe_fit", "search_fit", "final_fit"))
                         and not k.startswith("inference"))
    parameters = record.get("parameters", {})
    return {
        "load_seconds": record.get("load_seconds"),
        "fine_tuning_seconds": training.get("fine_tuning_seconds"),
        "seconds_per_epoch": training.get("seconds_per_epoch"),
        "epochs_run": training.get("epochs_run"), "best_epoch": training.get("best_epoch"),
        "time_to_best_epoch_seconds": training.get("time_to_best_epoch_seconds"),
        "feature_and_probe_seconds": frozen_seconds if record["stage"] != "finetuned" else None,
        "latency_batch1_p50_ms": latency.get("batch_1", {}).get("p50_ms"),
        "latency_batch1_p95_ms": latency.get("batch_1", {}).get("p95_ms"),
        "ms_per_case_batched": batch.get("ms_per_case_mean"), "cases_per_second_batched": batch.get("cases_per_second"),
        "peak_gpu_memory_gb": latency.get("peak_gpu_memory_gb") or record.get("peak_gpu_memory_gb"),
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
    for (horizon, model), group in table.groupby(["horizon_h", "model"]):
        fine = group[group.stage == "finetuned"]
        if not fine.empty:
            validation = fine[fine.split == "validation"].groupby("lr").brier_multiclass.mean()
            best = validation.idxmin()
            keep.append(fine[np.isclose(fine.lr, best)])
        keep.append(group[group.stage != "finetuned"])
    return pd.concat(keep, ignore_index=True)


def summarize(headline: pd.DataFrame, split: str = "evaluation") -> pd.DataFrame:
    rows = []
    timing_columns = ["fine_tuning_seconds", "seconds_per_epoch", "epochs_run", "time_to_best_epoch_seconds",
                      "feature_and_probe_seconds", "latency_batch1_p50_ms", "latency_batch1_p95_ms",
                      "ms_per_case_batched", "cases_per_second_batched", "peak_gpu_memory_gb", "params_total",
                      "params_trainable_in_stage", "load_seconds", "device", "precision", "batch_size"]
    selected = headline[headline.split == split]
    for (horizon, model, stage), group in selected.groupby(["horizon_h", "model", "stage"]):
        row = {"horizon_h": horizon, "model": model, "stage": stage, "label": group.label.iloc[0],
               "n_runs": len(group), "n_cases": int(group.n.iloc[0]),
               "selected_lr": group.lr.iloc[0] if stage == "finetuned" else np.nan}
        for metric in HEADLINE_METRICS:
            if metric in group:
                row[metric] = group[metric].mean()
                row[f"{metric}_std"] = group[metric].std(ddof=0) if len(group) > 1 else np.nan
        for column in timing_columns:
            row[column] = group[column].mean() if group[column].dtype.kind in "fi" else group[column].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def _first_predictions(record_dir: str) -> pd.DataFrame:
    frame = pd.read_parquet(Path(record_dir) / "predictions.parquet")
    return frame[frame.split == "evaluation"].sort_values("case_id").reset_index(drop=True)


def add_intervals_and_pairs(summary: pd.DataFrame, headline: pd.DataFrame, n_boot: int = 1000):
    """Day-block bootstrap CIs on evaluation predictions (first seed of each headline run)."""
    reps = (headline[headline.split == "evaluation"].sort_values(["horizon_h", "model", "stage", "seed"])
            .groupby(["horizon_h", "model", "stage"]).head(1))
    intervals, predictions = [], {}
    for row in reps.itertuples():
        frame = _first_predictions(row.run_dir)
        p = frame[["p_class0", "p_class1", "p_class2"]].to_numpy()
        days = pd.to_datetime(frame.issue_time).dt.strftime("%Y-%m-%d").to_numpy()
        ci = block_bootstrap_ci(frame.target_class.to_numpy(), p, days, n_boot=n_boot)
        predictions[(row.horizon_h, row.model, row.stage)] = (frame, p, days)
        intervals.append({"horizon_h": row.horizon_h, "model": row.model, "stage": row.stage,
                          **{f"{m}_ci_low": v[0] for m, v in ci.items()}, **{f"{m}_ci_high": v[1] for m, v in ci.items()}})
    intervals = pd.DataFrame(intervals)
    pairs = []
    keys = list(predictions)
    for horizon in sorted({k[0] for k in keys}):
        horizon_keys = [k for k in keys if k[0] == horizon]
        for i, a in enumerate(horizon_keys):
            for b in horizon_keys[i + 1:]:
                fa, pa, days = predictions[a]
                fb, pb, _ = predictions[b]
                if not fa.case_id.equals(fb.case_id):
                    continue
                y = fa.target_class.to_numpy()
                for metric in ("brier_multiclass", "rps", "log_loss"):
                    result = paired_difference_ci(per_case_scores(y, pa)[metric], per_case_scores(y, pb)[metric], days)
                    pairs.append({"horizon_h": horizon, "a": f"{a[1]}/{a[2]}", "b": f"{b[1]}/{b[2]}", "metric": metric,
                                  "mean_difference_a_minus_b": result["mean"], "ci_low": result["ci_low"],
                                  "ci_high": result["ci_high"],
                                  "significant_95": bool(result["ci_low"] > 0 or result["ci_high"] < 0),
                                  "better": a[1] + "/" + a[2] if result["mean"] < 0 else b[1] + "/" + b[2]})
    merged = summary.merge(intervals, on=["horizon_h", "model", "stage"], how="left")
    return merged, pd.DataFrame(pairs), predictions


def climatology_row(runs: list[dict], horizon: int, predictions: dict) -> dict | None:
    for record in runs:
        if record["horizon_h"] == horizon and "class_counts" in record.get("data", {}):
            counts = np.array(record["data"]["class_counts"]["train"], dtype=float)
            frame = next((v[0] for k, v in predictions.items() if k[0] == horizon), None)
            if frame is None:
                return None
            prior = counts / counts.sum()
            metrics = class_metrics(frame.target_class.to_numpy(), np.tile(prior, (len(frame), 1)), prior)
            metrics.pop("confusion_true_rows_pred_cols")
            return {"horizon_h": horizon, "model": "climatology", "stage": "reference", "label": "Climatology (train frequencies)",
                    "n_runs": 1, "n_cases": len(frame), **{m: metrics[m] for m in HEADLINE_METRICS if m in metrics}}
    return None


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
             "rate with the best mean validation Brier; `+/-` is the standard deviation over seeds. Lower is better for "
             "Brier, RPS and log-loss.", ""]
    for horizon, group in summary.groupby("horizon_h"):
        quality = ["label", "stage", "brier_multiclass", "brier_skill_vs_climatology", "rps", "macro_f1",
                   "balanced_accuracy", "wet_auc", "heavy_ap", "class2_recall", "ece_wet"]
        lines += [f"## Horizon {horizon} h: quality (evaluation)", "", _markdown(group, [c for c in quality if c in group]), ""]
        cost = ["label", "stage", "fine_tuning_seconds", "seconds_per_epoch", "epochs_run", "latency_batch1_p50_ms",
                "ms_per_case_batched", "peak_gpu_memory_gb", "params_total", "device"]
        lines += [f"## Horizon {horizon} h: runtime and resources", "",
                  _markdown(group[group.model != "climatology"], [c for c in cost if c in group]), ""]
        if not pairs.empty:
            sub = pairs[(pairs.horizon_h == horizon) & (pairs.metric == "brier_multiclass")]
            lines += [f"## Horizon {horizon} h: paired Brier differences (day-block bootstrap, 95% CI)", "",
                      _markdown(sub, ["a", "b", "mean_difference_a_minus_b", "ci_low", "ci_high", "significant_95", "better"], 5), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def make_figures(out: Path, summary: pd.DataFrame, headline: pd.DataFrame, runs: list[dict], predictions: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    def style(row):
        return COLORS.get(row["model"], "#444"), MARKERS.get(row["stage"], "o")

    for horizon, group in summary.groupby("horizon_h"):
        suffix = f"h{horizon:02d}"
        shown = group.reset_index(drop=True)
        # 1) quality with bootstrap intervals
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        for ax, metric, title in zip(axes, ["brier_multiclass", "macro_f1", "wet_auc"],
                                     ["Multiclass Brier (lower better)", "Macro-F1 (higher better)", "Wet/dry AUC (higher better)"]):
            for i, row in shown.iterrows():
                color, _ = style(row)
                value = row.get(metric)
                if value is None or not np.isfinite(value):
                    continue
                err = None
                low, high = row.get(f"{metric}_ci_low"), row.get(f"{metric}_ci_high")
                if low is not None and high is not None and np.isfinite(low) and np.isfinite(high):
                    err = [[max(value - low, 0)], [max(high - value, 0)]]
                ax.bar(i, value, color=color, alpha=0.95 if row["stage"] == "finetuned" else 0.55,
                       hatch="//" if row["stage"] == "finetuned" else None, edgecolor="black", yerr=err, capsize=3)
            ax.set_xticks(range(len(shown)))
            ax.set_xticklabels([f"{r['model']}\n{r['stage']}" for _, r in shown.iterrows()], fontsize=8)
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle(f"Evaluation 2024, horizon {horizon} h (hatched = fine-tuned)")
        fig.tight_layout()
        fig.savefig(out / f"quality_{suffix}.png", dpi=160)
        plt.close(fig)

        # 2) quality vs inference time
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for _, row in shown.iterrows():
            x, y = row.get("ms_per_case_batched"), row.get("brier_skill_vs_climatology")
            if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
                continue
            color, marker = style(row)
            ax.scatter(x, y, c=color, marker=marker, s=90, edgecolor="black")
            ax.annotate(f"{row['model']}/{row['stage']}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Inference time per case [ms], batched (log)")
        ax.set_ylabel("Brier skill vs climatology")
        ax.set_title(f"Quality vs. inference time, h={horizon}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"quality_vs_latency_{suffix}.png", dpi=160)
        plt.close(fig)

        # 3) training cost
        cost = shown[shown.stage.isin(["finetuned"]) & shown.fine_tuning_seconds.notna()]
        if not cost.empty:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].bar(cost.model, cost.fine_tuning_seconds / 60, color=[COLORS.get(m, "#444") for m in cost.model])
            axes[0].set_ylabel("Fine-tuning time [min]")
            axes[0].set_title("Total fine-tuning time (selected run)")
            axes[1].bar(cost.model, cost.seconds_per_epoch, color=[COLORS.get(m, "#444") for m in cost.model])
            axes[1].set_ylabel("Seconds per epoch")
            axes[1].set_title("Time per epoch")
            for ax in axes:
                ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(out / f"training_cost_{suffix}.png", dpi=160)
            plt.close(fig)

        # 4) learning curves
        fig, ax = plt.subplots(figsize=(8, 5))
        drawn = False
        for record in runs:
            history = record["dir"] / "history.csv"
            if record["horizon_h"] == horizon and record["stage"] == "finetuned" and history.exists():
                frame = pd.read_csv(history)
                ax.plot(frame.cumulative_train_seconds / 60, frame.val_brier, marker="o", ms=3, alpha=0.8,
                        color=COLORS.get(record["model"], "#444"), label=f"{record['model']} lr={record['lr']:.0e} s{record['seed']}")
                drawn = True
        if drawn:
            ax.set_xlabel("Cumulative training time [min]")
            ax.set_ylabel("Validation Brier")
            ax.set_title(f"Fine-tuning curves, h={horizon}")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out / f"learning_curves_{suffix}.png", dpi=160)
        plt.close(fig)

        # 5) confusion matrices and 6) wet reliability
        keys = [k for k in predictions if k[0] == horizon]
        if keys:
            cols = min(4, len(keys))
            rows_n = int(np.ceil(len(keys) / cols))
            fig, axes = plt.subplots(rows_n, cols, figsize=(3.6 * cols, 3.4 * rows_n), squeeze=False)
            fig2, ax2 = plt.subplots(figsize=(5.5, 5))
            for ax, key in zip(axes.flat, keys):
                frame, p, _ = predictions[key]
                matrix = np.zeros((3, 3))
                np.add.at(matrix, (frame.target_class.to_numpy(), p.argmax(axis=1)), 1)
                normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
                ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
                for i in range(3):
                    for j in range(3):
                        ax.text(j, i, f"{int(matrix[i, j])}\n{normalized[i, j]:.0%}", ha="center", va="center", fontsize=7)
                ax.set(xticks=[0, 1, 2], yticks=[0, 1, 2], xlabel="predicted", ylabel="observed", title=f"{key[1]}/{key[2]}")
                wet = p[:, 1] + p[:, 2]
                observed = (frame.target_class.to_numpy() > 0).astype(float)
                bins = np.quantile(wet, np.linspace(0, 1, 9))
                index = np.clip(np.digitize(wet, np.unique(bins)[1:-1]), 0, None)
                xs = [wet[index == b].mean() for b in np.unique(index)]
                ys = [observed[index == b].mean() for b in np.unique(index)]
                ax2.plot(xs, ys, marker="o", ms=3, color=COLORS.get(key[1], "#444"), linestyle="-" if key[2] == "finetuned" else "--",
                         label=f"{key[1]}/{key[2]}")
            for ax in list(axes.flat)[len(keys):]:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(out / f"confusion_{suffix}.png", dpi=160)
            ax2.plot([0, 1], [0, 1], color="black", lw=0.8)
            ax2.set(xlabel="Predicted P(wet)", ylabel="Observed wet frequency", title=f"Wet-probability reliability, h={horizon}")
            ax2.legend(fontsize=7)
            ax2.grid(alpha=0.3)
            fig2.tight_layout()
            fig2.savefig(out / f"reliability_{suffix}.png", dpi=160)
            plt.close(fig)
            plt.close(fig2)


def build_report(run_dir: Path, n_boot: int = 1000) -> Path:
    run_dir = Path(run_dir)
    out = run_dir / "report"
    out.mkdir(exist_ok=True)
    runs = collect_runs(run_dir)
    if not runs:
        print(f"report: no finished runs in {run_dir}", flush=True)
        return out
    table = long_table(runs)
    table.to_csv(out / "results_long.csv", index=False)
    headline = select_headline(table)
    summary = summarize(headline)
    summary, pairs, predictions = add_intervals_and_pairs(summary, headline, n_boot)
    extra = [r for h in sorted(summary.horizon_h.unique()) if (r := climatology_row(runs, h, predictions))]
    summary = pd.concat([summary, pd.DataFrame(extra)], ignore_index=True)
    summary.to_csv(out / "summary_evaluation.csv", index=False)
    summarize(headline, "validation").to_csv(out / "summary_validation.csv", index=False)
    pairs.to_csv(out / "paired_comparisons.csv", index=False)
    finetune = table[(table.stage == "finetuned") & (table.split == "evaluation")]
    if not finetune.empty:
        finetune.to_csv(out / "finetune_runs.csv", index=False)  # every LR x seed, with its time
    write_summary(out / "summary.md", summary, pairs, run_dir)
    make_figures(out, summary[summary.model != "climatology"], headline, runs, predictions)
    print(f"report written to {out}", flush=True)
    return out
