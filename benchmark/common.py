"""Run tracking, environment capture and evaluation metrics shared by every benchmark stage."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import random
import socket
import subprocess
import sys

import numpy as np

from benchmark_timing import clock
from evaluate_precipitation_baselines import probability_metrics

ROOT = Path(__file__).resolve().parents[1]
CLASSES = (0, 1, 2)
TRACKED_PACKAGES = ["torch", "transformers", "numpy", "pandas", "scikit-learn", "safetensors",
                    "huggingface_hub", "timestral", "granite-tsfm", "chronos-forecasting"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, cls=_Encoder, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_registry(path: str | Path, entry: dict) -> None:
    """One JSON line per finished stage run; survives crashes of later runs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, cls=_Encoder, ensure_ascii=False) + "\n")


# Weights and cached features are large and not needed for the analysis.
PACK_EXCLUDE = ("checkpoint.safetensors", "features_")


def pack_results(run_dir: str | Path) -> Path:
    """Zip a run directory for download: predictions, scores, histories, logs, report; no weights."""
    import zipfile
    run_dir = Path(run_dir)
    archive = run_dir.parent / f"{run_dir.name}_ergebnisse.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file() and not path.name.startswith(PACK_EXCLUDE):
                zipped.write(path, Path(run_dir.name) / path.relative_to(run_dir))
    return archive


def unpack_results(archive: str | Path, target_dir: str | Path) -> Path:
    """Extract a results archive; refuses entries that would land outside target_dir."""
    import zipfile
    target = Path(target_dir).resolve()
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        for name in names:
            destination = (target / name).resolve()
            if target != destination and target not in destination.parents:
                raise ValueError(f"unsafe path in archive: {name}")
        zipped.extractall(target)
    roots = {Path(name).parts[0] for name in names if Path(name).parts}
    if len(roots) != 1:
        raise ValueError("archive must contain exactly one run directory")
    return target / roots.pop()


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=15)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def code_version() -> dict:
    return {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no"))}


def environment_info() -> dict:
    import torch
    info = {
        "captured_utc": utc_now(), "hostname": socket.gethostname(), "platform": platform.platform(),
        "python": sys.version.split()[0], "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "tf32_matmul": torch.get_float32_matmul_precision(), **code_version(), "packages": {},
    }
    for package in TRACKED_PACKAGES:
        try:
            info["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    info["all_packages"] = dict(sorted((d.metadata["Name"], d.version) for d in metadata.distributions() if d.metadata["Name"]))
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {"name": props.name, "memory_gb": round(props.total_memory / 1e9, 1),
                       "compute_capability": f"{props.major}.{props.minor}", "count": torch.cuda.device_count()}
        try:
            driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=15)
            if driver.returncode == 0:
                info["gpu"]["driver"] = driver.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def resolve_device(name: str) -> str:
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; check the driver and the installed torch build")
    return name


class Timers(dict):
    """Accumulating wall-clock sections; CUDA work is synchronized at both ends."""

    @contextmanager
    def section(self, name: str):
        start = clock()
        try:
            yield
        finally:
            self[name] = self.get(name, 0.0) + clock() - start


def peak_gpu_memory_gb(device: str, reset: bool = False) -> float | None:
    import torch
    if not str(device).startswith("cuda"):
        return None
    if reset:
        torch.cuda.reset_peak_memory_stats()
        return 0.0
    return torch.cuda.max_memory_allocated() / 1e9


# --- metrics ---------------------------------------------------------------

def per_case_scores(y, p) -> dict[str, np.ndarray]:
    """Additive per-case terms (lower is better), usable for block bootstrap."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    onehot = np.eye(3)[y]
    cumulative = np.cumsum(p, axis=1)[:, :2] - np.cumsum(onehot, axis=1)[:, :2]
    return {
        "brier_multiclass": np.square(p - onehot).sum(axis=1),
        "log_loss": -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0)),
        # Ranked probability score respects the 0 < 1 < 2 ordering of the rain classes.
        "rps": np.square(cumulative).sum(axis=1) / 2,
    }


def expected_calibration_error(target, probability, bins: int = 10) -> float:
    target = np.asarray(target, dtype=float)
    probability = np.asarray(probability, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        selected = index == b
        if selected.any():
            error += selected.mean() * abs(target[selected].mean() - probability[selected].mean())
    return float(error)


def class_metrics(y, p, prior=None) -> dict:
    """Common metric set for every model; `prior` = training class frequencies."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    result = probability_metrics(y, p)
    terms = per_case_scores(y, p)
    result["log_loss"] = float(terms["log_loss"].mean())
    result["rps"] = float(terms["rps"].mean())
    predicted = p.argmax(axis=1)
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (y, predicted), 1)
    for k in CLASSES:
        column = matrix[:, k].sum()
        precision = matrix[k, k] / column if column else 0.0
        recall = result[f"class{k}_recall"]
        result[f"class{k}_precision"] = float(precision)
        result[f"class{k}_f1"] = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    wet = (y > 0).astype(int)
    heavy = (y == 2).astype(int)
    wet_p = p[:, 1] + p[:, 2]
    result["wet_auc"] = float(roc_auc_score(wet, wet_p)) if 0 < wet.sum() < len(y) else float("nan")
    result["wet_ap"] = float(average_precision_score(wet, wet_p)) if wet.any() else float("nan")
    result["heavy_auc"] = float(roc_auc_score(heavy, p[:, 2])) if 0 < heavy.sum() < len(y) else float("nan")
    result["heavy_ap"] = float(average_precision_score(heavy, p[:, 2])) if heavy.any() else float("nan")
    result["ece_wet"] = expected_calibration_error(wet, wet_p)
    if prior is not None:
        reference = per_case_scores(y, np.tile(np.asarray(prior, dtype=float), (len(y), 1)))
        result["brier_skill_vs_climatology"] = float(1 - terms["brier_multiclass"].mean() / reference["brier_multiclass"].mean())
        result["rps_skill_vs_climatology"] = float(1 - terms["rps"].mean() / reference["rps"].mean())
    result["confusion_true_rows_pred_cols"] = matrix.tolist()
    return result


def macro_f1_from_confusion(matrix: np.ndarray) -> float:
    support = matrix.sum(axis=1)
    column = matrix.sum(axis=0)
    diagonal = np.diag(matrix).astype(float)
    recall = np.divide(diagonal, support, out=np.zeros(3), where=support > 0)
    precision = np.divide(diagonal, column, out=np.zeros(3), where=column > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(3), where=(precision + recall) > 0)
    return float(f1.mean())


def _block_weights(blocks, n_boot: int, seed: int):
    _, block_index = np.unique(np.asarray(blocks), return_inverse=True)
    n_blocks = int(block_index.max()) + 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    weights = np.stack([np.bincount(row, minlength=n_blocks) for row in draws]).astype(float)
    return block_index, n_blocks, weights


def seed_mean_terms(y, probabilities) -> dict[str, np.ndarray]:
    """Per-case terms averaged over seeds; `probabilities` is (cases, 3) or (seeds, cases, 3)."""
    p = np.asarray(probabilities, dtype=float)
    p = p[None] if p.ndim == 2 else p
    terms = [per_case_scores(y, seed_p) for seed_p in p]
    return {k: np.mean([t[k] for t in terms], axis=0) for k in terms[0]}


def block_bootstrap_ci(y, probabilities, blocks, *, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile CIs of the seed-averaged metric, resampling whole UTC days (neighbouring cases are dependent)."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    p = p[None] if p.ndim == 2 else p
    block_index, n_blocks, weights = _block_weights(blocks, n_boot, seed)
    counts = np.bincount(block_index, minlength=n_blocks).astype(float)
    total = weights @ counts
    samples = {k: (weights @ np.bincount(block_index, weights=v, minlength=n_blocks)) / total
               for k, v in seed_mean_terms(y, p).items()}
    f1 = np.zeros(n_boot)
    for seed_p in p:
        confusion = np.zeros((n_blocks, 3, 3))
        np.add.at(confusion, (block_index, y, seed_p.argmax(axis=1)), 1)
        f1 += np.array([macro_f1_from_confusion(np.tensordot(w, confusion, axes=1)) for w in weights])
    samples["macro_f1"] = f1 / len(p)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {k: [float(np.percentile(v, lo)), float(np.percentile(v, hi))] for k, v in samples.items()}


def paired_difference_ci(terms_a, terms_b, blocks, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Mean per-case difference a-b (negative = a better for losses) with a day-block bootstrap CI."""
    difference = np.asarray(terms_a, dtype=float) - np.asarray(terms_b, dtype=float)
    block_index, n_blocks, weights = _block_weights(blocks, n_boot, seed)
    counts = np.bincount(block_index, minlength=n_blocks).astype(float)
    sums = np.bincount(block_index, weights=difference, minlength=n_blocks)
    samples = (weights @ sums) / (weights @ counts)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {"mean": float(difference.mean()), "ci_low": float(np.percentile(samples, lo)),
            "ci_high": float(np.percentile(samples, hi)), "p_a_not_better": float((samples >= 0).mean())}