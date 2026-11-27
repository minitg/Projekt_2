"""Benchmark stages: frozen probe, fine-tuning, latency and a tabular reference baseline."""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from benchmark.common import (
    CLASSES, Timers, append_registry, class_metrics, code_version, peak_gpu_memory_gb, set_seed, utc_now, write_json,
)
from benchmark.data import SPLITS, SplitData
from benchmark.heads import DEFAULT_C_GRID, FeatureHead, Probe, fit_probe
from benchmark_timing import clock

EVAL_SPLITS = ("validation", "evaluation")


def batch_indices(n: int, size: int, order: np.ndarray | None = None):
    order = np.arange(n) if order is None else order
    for start in range(0, n, size):
        yield order[start:start + size]


def _progress(label: str, done: int, total: int, started: float, every: int = 10) -> None:
    if done == total or (done // every) != ((done - 1) // every):
        print(f"  {label}: {done}/{total} cases ({time.monotonic() - started:.0f}s)", flush=True)


@torch.no_grad()
def extract_features(adapter, split: SplitData, batch_size: int, label: str, warmup: bool = True):
    """Frozen forward pass over a split. Returns (features, steady-state seconds)."""
    adapter.train_mode(False)
    n = len(split)
    if warmup:  # CUDA context, cuDNN autotuning and allocator growth are not model cost
        adapter.encode(adapter.make_batch(split, np.arange(min(batch_size, n))))
    chunks, done, started = [], 0, time.monotonic()
    begin = clock()
    for idx in batch_indices(n, batch_size):
        chunks.append(adapter.encode(adapter.make_batch(split, idx)).float().cpu())
        done += len(idx)
        _progress(label, done, n, started, every=max(batch_size * 20, 1))
    seconds = clock() - begin
    z = torch.cat(chunks).numpy()
    if not np.isfinite(z).all():
        raise ValueError(f"{label}: non-finite features; check inputs and model dtype")
    return z, seconds


@torch.no_grad()
def predict_probabilities(adapter, head, split: SplitData, batch_size: int, warmup: bool = False):
    adapter.train_mode(False)
    head.eval()
    n = len(split)
    if warmup:
        adapter.encode(adapter.make_batch(split, np.arange(min(batch_size, n))))
    out = []
    begin = clock()
    for idx in batch_indices(n, batch_size):
        z = adapter.encode(adapter.make_batch(split, idx))
        out.append(torch.softmax(head(z), dim=1).float().cpu())
    seconds = clock() - begin
    return torch.cat(out).numpy().astype(np.float64), seconds


@torch.no_grad()
def measure_latency(adapter, head, split: SplitData, *, n_cases: int = 256, batch_sizes=None,
                    repeats: int = 3, warmup: int = 3) -> dict:
    """End-to-end inference per case: array->device copy, preprocessing, backbone, head, softmax, host copy."""
    adapter.train_mode(False)
    head.eval()
    n = min(n_cases, len(split))
    base = np.arange(n)
    batch_sizes = sorted(set(batch_sizes or [1, adapter.default_batch_size]))
    peak_gpu_memory_gb(adapter.device, reset=True)

    def call(idx):
        begin = clock()
        z = adapter.encode(adapter.make_batch(split, idx))
        torch.softmax(head(z), dim=1).float().cpu()
        return clock() - begin

    result = {"n_cases": n, "repeats": repeats, "definition": "make_batch + encode + head + softmax + host copy; "
              "excludes raw-data preparation and model loading; warm-up excluded"}
    for size in batch_sizes:
        chunks = [base[i:i + size] for i in range(0, n, size)]
        for chunk in chunks[:warmup]:
            call(chunk)
        if size == 1:
            times = np.array([call(chunk) for _ in range(repeats) for chunk in chunks]) * 1000
            result["batch_1"] = {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
                                 "mean_ms": float(times.mean())}
        else:
            per_case = np.array([sum(call(chunk) for chunk in chunks) / n * 1000 for _ in range(repeats)])
            result[f"batch_{size}"] = {"ms_per_case_mean": float(per_case.mean()), "ms_per_case_std": float(per_case.std()),
                                       "cases_per_second": float(1000 / per_case.mean())}
    result["peak_gpu_memory_gb"] = peak_gpu_memory_gb(adapter.device)
    return result


def _split_frame(split: SplitData, p: np.ndarray, meta: dict) -> pd.DataFrame:
    frame = split.cases[["case_id", "issue_time"]].copy()
    frame["split"] = split.split
    frame["target_class"] = split.y
    for k in CLASSES:
        frame[f"p_class{k}"] = p[:, k]
    frame["predicted_class"] = p.argmax(axis=1)
    for key, value in meta.items():
        frame[key] = value
    return frame


def write_predictions_and_scores(out_dir: Path, splits: dict[str, SplitData], probabilities: dict[str, np.ndarray],
                                 prior: np.ndarray, meta: dict) -> list[dict]:
    """meta = model/stage/horizon/seed/lr identifiers written into every row."""
    frames, rows = [], []
    for name, p in probabilities.items():
        split = splits[name]
        metrics = class_metrics(split.y, p, prior)
        matrix = np.asarray(metrics.pop("confusion_true_rows_pred_cols"))
        np.savetxt(out_dir / f"{name}_confusion.csv", matrix, delimiter=",", fmt="%d")
        rows.append({**meta, "split": name, **metrics})
        frames.append(_split_frame(split, p, meta))
    pd.concat(frames, ignore_index=True).to_parquet(out_dir / "predictions.parquet", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "scores.csv", index=False)
    return rows


def _run_record(common: dict, adapter, stage: str, splits, timers: Timers, **extra) -> dict:
    counts = {name: len(s) for name, s in splits.items()}
    return {
        "status": "complete", "model": adapter.name, "label": adapter.label, "stage": stage,
        "horizon_h": splits["train"].horizon, "device": adapter.device, "precision": adapter.precision,
        "adapter": adapter.metadata, "parameters": adapter.parameter_counts(),
        "data": {"cases": counts, "class_counts": {n: s.class_counts() for n, s in splits.items()}},
        "timing_seconds": dict(timers), "code": code_version(), "finished_utc": utc_now(), **common, **extra,
    }


def run_frozen(adapter, splits: dict[str, SplitData], out_dir: Path, *, batch_size: int, common: dict,
               registry: Path | None = None, latency_cases: int = 256, c_grid=DEFAULT_C_GRID) -> dict:
    """Backbone frozen, only the linear probe is fitted (on train; C picked on validation)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    timers = Timers()
    peak_gpu_memory_gb(adapter.device, reset=True)
    adapter.set_trainable(False)
    features = {}
    for name in SPLITS:
        features[name], timers[f"encode_{name}"] = extract_features(adapter, splits[name], batch_size, f"{adapter.name} {name}")
    train = splits["train"]
    with timers.section("probe_fit"):
        probe = fit_probe(features["train"], train.y, features["validation"], splits["validation"].y,
                          signed_log=adapter.signed_log, c_grid=c_grid, device=adapter.device)
    probe.save(out_dir / "probe.npz")
    probabilities = {}
    for name in EVAL_SPLITS:
        begin = clock()
        probabilities[name] = probe.predict_proba(features[name])
        timers[f"probe_predict_{name}"] = clock() - begin
    prior = np.bincount(train.y, minlength=3) / len(train)
    meta = {"model": adapter.name, "stage": "frozen", "horizon_h": train.horizon, "seed": 0, "lr": float("nan")}
    rows = write_predictions_and_scores(out_dir, splits, probabilities, prior, meta)
    stage_peak = peak_gpu_memory_gb(adapter.device)  # read before the latency benchmark resets the counter
    head = FeatureHead.from_probe(probe).to(adapter.device)
    latency = measure_latency(adapter, head, splits["evaluation"], n_cases=latency_cases)
    for name in EVAL_SPLITS:
        n = len(splits[name])
        timers[f"inference_ms_per_case_{name}"] = 1000 * (timers[f"encode_{name}"] + timers[f"probe_predict_{name}"]) / n
    record = _run_record(common, adapter, "frozen", splits, timers, started_utc=started, latency=latency,
                         probe=probe.info, training={"backbone": "frozen", "fine_tuning_seconds": 0.0},
                         parameters={**adapter.parameter_counts(), "head": int(probe.coefficients.size + 3)},
                         peak_gpu_memory_gb=stage_peak,
                         metrics={r["split"]: {k: v for k, v in r.items() if isinstance(v, float)} for r in rows})
    write_json(out_dir / "run.json", record)
    if registry:
        append_registry(registry, {k: record[k] for k in ("model", "stage", "horizon_h", "started_utc", "finished_utc")}
                        | {"dir": str(out_dir), "total_seconds": float(sum(v for k, v in timers.items()
                                                                              if not k.startswith("inference")))})
    if probe.mean.shape[0] <= 1024:  # TiViT features (15k dims x 20k cases) are not worth the disk space
        for name in SPLITS:
            np.savez_compressed(out_dir / f"features_{name}.npz", features=features[name], case_ids=splits[name].case_ids)
    return {"probe": probe, "record": record, "rows": rows}


def _cosine_schedule(optimizer, total_steps: int, warmup_fraction: float = 0.05, floor: float = 0.05):
    warmup = max(1, int(total_steps * warmup_fraction))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _validation_metrics(split: SplitData, p: np.ndarray) -> dict:
    m = class_metrics(split.y, p)
    return {"val_brier": m["brier_multiclass"], "val_log_loss": m["log_loss"], "val_macro_f1": m["macro_f1"],
            "val_balanced_accuracy": m["balanced_accuracy"], "val_rps": m["rps"]}


@torch.no_grad()
def recalibrate_head(adapter, head, split: SplitData, batch_size: int, max_cases: int = 2048) -> None:
    """Exact normalization statistics of the current backbone on training cases (running averages lag behind)."""
    adapter.train_mode(False)
    head.norm.reset_running_stats()
    head.norm.momentum = None  # cumulative average
    head.train()
    for idx in batch_indices(len(split), batch_size, np.linspace(0, len(split) - 1, min(max_cases, len(split))).round().astype(int)):
        if len(idx) > 1:
            head(adapter.encode(adapter.make_batch(split, idx)))
    head.norm.momentum = 0.1
    head.eval()


def run_finetune(adapter, splits: dict[str, SplitData], probe: Probe, out_dir: Path, *, batch_size: int,
                 epochs: int, lr_backbone: float, head_ratio: float, seed: int, common: dict,
                 patience: int = 3, weight_decay: float = 0.01, grad_clip: float = 1.0,
                 registry: Path | None = None, latency_cases: int = 256, save_checkpoint: bool = True) -> dict:
    """LP-FT: start from the fitted probe, then train backbone and head jointly with cross-entropy.

    Early stopping uses validation Brier only; the evaluation split is touched once, after training.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    set_seed(seed)
    timers = Timers()
    device = adapter.device
    train, val = splits["train"], splits["validation"]
    initial_state = adapter.state_dict()
    head = FeatureHead.from_probe(probe).to(device)
    adapter.set_trainable(True)
    parameters = {**adapter.parameter_counts(), "head": int(sum(p.numel() for p in head.parameters()))}
    lr_head = lr_backbone * head_ratio
    backbone = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": lr_backbone}, {"params": head.parameters(), "lr": lr_head}],
                                  weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train) / batch_size)
    scheduler = _cosine_schedule(optimizer, epochs * steps_per_epoch)
    rng = np.random.default_rng(seed)
    labels = torch.as_tensor(train.y, dtype=torch.long)
    peak_gpu_memory_gb(device, reset=True)
    history, stale = [], 0
    wall_start = clock()
    train_seconds_total = 0.0
    # Epoch 0 = the frozen probe; fine-tuning is only kept if it beats it on validation.
    p_val, val_seconds = predict_probabilities(adapter, head, val, batch_size)
    history.append({"epoch": 0, "train_loss": float("nan"), "train_seconds": 0.0, "val_seconds": val_seconds,
                    "cumulative_train_seconds": 0.0, "lr_backbone": 0.0, "peak_gpu_memory_gb": peak_gpu_memory_gb(device),
                    **_validation_metrics(val, p_val)})
    best = {"epoch": 0, "val_brier": history[0]["val_brier"], "seconds": 0.0, "adapter": initial_state,
            "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
    print(f"  [{adapter.name} lr={lr_backbone:g} seed={seed}] epoch 0 (frozen probe): val_brier={best['val_brier']:.5f}", flush=True)
    for epoch in range(1, epochs + 1):
        adapter.train_mode(True)
        head.train()
        order = rng.permutation(len(train))
        losses = []
        begin = clock()
        for idx in batch_indices(len(train), batch_size, order):
            if len(idx) < 2:  # BatchNorm in the head needs two cases
                continue
            z = adapter.encode(adapter.make_batch(train, idx))
            loss = F.cross_entropy(head(z), labels[idx].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in epoch {epoch}; lower the learning rate")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone + list(head.parameters()), grad_clip)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach().item())
        recalibrate_head(adapter, head, train, batch_size)
        train_seconds = clock() - begin
        train_seconds_total += train_seconds
        p_val, val_seconds = predict_probabilities(adapter, head, val, batch_size)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_seconds": train_seconds,
               "val_seconds": val_seconds, "cumulative_train_seconds": train_seconds_total,
               "lr_backbone": optimizer.param_groups[0]["lr"], "peak_gpu_memory_gb": peak_gpu_memory_gb(device),
               **_validation_metrics(val, p_val)}
        history.append(row)
        print(f"  [{adapter.name} lr={lr_backbone:g} seed={seed}] epoch {epoch}/{epochs}: loss={row['train_loss']:.4f} "
              f"val_brier={row['val_brier']:.5f} macro_f1={row['val_macro_f1']:.3f} ({train_seconds:.0f}s)", flush=True)
        if row["val_brier"] < best["val_brier"] - 1e-5:
            best = {"epoch": epoch, "val_brier": row["val_brier"], "seconds": train_seconds_total,
                    "adapter": adapter.state_dict(), "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"  early stop after epoch {epoch} (best epoch {best['epoch']})", flush=True)
                break
    timers["fine_tune_wall"] = clock() - wall_start
    timers["train_epochs_total"] = train_seconds_total
    training_peak = peak_gpu_memory_gb(device)  # read before the latency benchmark resets the counter
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    adapter.load_state_dict(best["adapter"])
    head.load_state_dict(best["head"])
    adapter.set_trainable(False)
    probabilities = {}
    for name in EVAL_SPLITS:
        probabilities[name], seconds = predict_probabilities(adapter, head, splits[name], batch_size, warmup=True)
        timers[f"encode_{name}"] = seconds
        timers[f"inference_ms_per_case_{name}"] = 1000 * seconds / len(splits[name])
    prior = np.bincount(train.y, minlength=3) / len(train)
    meta = {"model": adapter.name, "stage": "finetuned", "horizon_h": train.horizon, "seed": seed, "lr": lr_backbone}
    rows = write_predictions_and_scores(out_dir, splits, probabilities, prior, meta)
    latency = measure_latency(adapter, head, splits["evaluation"], n_cases=latency_cases)
    if save_checkpoint:
        flat = dict(best["adapter"]) | {f"head.{k}": v for k, v in best["head"].items()}
        save_file({k: v.contiguous() for k, v in flat.items()}, str(out_dir / "checkpoint.safetensors"))
    record = _run_record(
        common, adapter, "finetuned", splits, timers, started_utc=started, latency=latency, parameters=parameters,
        peak_gpu_memory_gb=training_peak,
        training={"backbone": "unfrozen", "init": "linear probe from the frozen stage (LP-FT)", "loss": "cross-entropy, natural class frequencies",
                  "optimizer": "AdamW", "lr_backbone": lr_backbone, "lr_head": lr_head, "weight_decay": weight_decay,
                  "scheduler": "5% warm-up, cosine to 5%", "grad_clip": grad_clip, "batch_size": batch_size,
                  "max_epochs": epochs, "epochs_run": len(history) - 1, "best_epoch": best["epoch"], "seed": seed,
                  "early_stopping": f"validation Brier, patience {patience}; epoch 0 = frozen probe is kept if never beaten",
                  "validation_use": "early stopping / selection",
                  "evaluation_use": "reported once after training; never used for selection",
                  "fine_tuning_seconds": train_seconds_total,
                  "seconds_per_epoch": train_seconds_total / max(len(history) - 1, 1),
                  "fine_tuning_wall_seconds": timers["fine_tune_wall"],  # incl. per-epoch validation passes
                  "time_to_best_epoch_seconds": best["seconds"]},
        metrics={r["split"]: {k: v for k, v in r.items() if isinstance(v, float)} for r in rows})
    write_json(out_dir / "run.json", record)
    if registry:
        append_registry(registry, {k: record[k] for k in ("model", "stage", "horizon_h", "started_utc", "finished_utc")}
                        | {"dir": str(out_dir), "seed": seed, "lr": lr_backbone, "fine_tuning_seconds": train_seconds_total})
    adapter.load_state_dict({k: v for k, v in initial_state.items()})  # next run starts from the pretrained weights
    return {"record": record, "rows": rows, "history": history}


def load_finetuned(adapter, run_dir: Path, probe: Probe) -> FeatureHead:
    """Restore a fine-tuned run (e.g. for the later XAI step): backbone weights go into `adapter`, the head is returned."""
    from safetensors.torch import load_file
    state = load_file(str(Path(run_dir) / "checkpoint.safetensors"))
    adapter.load_state_dict({k: v for k, v in state.items() if k.startswith("adapter.")})
    head = FeatureHead.from_probe(probe)
    head.load_state_dict({k[len("head."):]: v for k, v in state.items() if k.startswith("head.")})
    return head.to(adapter.device)


def run_hgb_baseline(splits: dict[str, SplitData], out_dir: Path, *, common: dict, registry: Path | None = None) -> dict:
    """Tabular reference on the same 48 h x 20 features: gradient boosting, iterations chosen on validation."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    out_dir.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    timers = Timers()
    train, val = splits["train"], splits["validation"]
    flat = {name: s.x.reshape(len(s), -1) for name, s in splits.items()}
    settings = dict(learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
    with timers.section("search_fit"):
        search = HistGradientBoostingClassifier(max_iter=300, early_stopping=False, **settings).fit(flat["train"], train.y)
    briers = []
    for stage_p in search.staged_predict_proba(flat["validation"]):
        briers.append(float(np.square(stage_p - np.eye(3)[val.y][:, [int(c) for c in search.classes_]]).sum(1).mean()))
    best_iter = int(np.argmin(briers)) + 1
    with timers.section("final_fit"):
        model = HistGradientBoostingClassifier(max_iter=best_iter, early_stopping=False, **settings).fit(flat["train"], train.y)
    probabilities = {}
    for name in EVAL_SPLITS:
        begin = time.perf_counter()
        raw = model.predict_proba(flat[name])
        timers[f"encode_{name}"] = time.perf_counter() - begin
        timers[f"inference_ms_per_case_{name}"] = 1000 * timers[f"encode_{name}"] / len(splits[name])
        full = np.zeros((len(raw), 3))
        full[:, [int(c) for c in model.classes_]] = raw
        probabilities[name] = full
    prior = np.bincount(train.y, minlength=3) / len(train)
    meta = {"model": "hgb", "stage": "supervised", "horizon_h": train.horizon, "seed": 0, "lr": float("nan")}
    rows = write_predictions_and_scores(out_dir, splits, probabilities, prior, meta)
    single = splits["evaluation"].x[:1].reshape(1, -1)
    latencies = []
    for _ in range(50):
        begin = time.perf_counter()
        model.predict_proba(single)
        latencies.append((time.perf_counter() - begin) * 1000)
    record = {
        "status": "complete", "model": "hgb", "label": "HistGradientBoosting (tabular reference)", "stage": "supervised",
        "horizon_h": train.horizon, "device": "cpu", "precision": "fp64", "started_utc": started, "finished_utc": utc_now(),
        "adapter": {"features": "flattened 48 h x 20 scaled features", "settings": settings, "iterations": best_iter,
                    "iteration_selection": "validation multiclass Brier"},
        "parameters": {"total": None, "trainable": None}, "timing_seconds": dict(timers),
        "training": {"fine_tuning_seconds": None, "fit_seconds": timers["search_fit"] + timers["final_fit"]},
        "latency": {"batch_1": {"p50_ms": float(np.percentile(latencies, 50)), "p95_ms": float(np.percentile(latencies, 95)),
                                "mean_ms": float(np.mean(latencies))}},
        "data": {"cases": {n: len(s) for n, s in splits.items()}}, "code": code_version(), **common,
        "metrics": {r["split"]: {k: v for k, v in r.items() if isinstance(v, float)} for r in rows},
    }
    write_json(out_dir / "run.json", record)
    if registry:
        append_registry(registry, {"model": "hgb", "stage": "supervised", "horizon_h": train.horizon, "dir": str(out_dir),
                                   "finished_utc": record["finished_utc"]})
    return {"record": record, "rows": rows}
