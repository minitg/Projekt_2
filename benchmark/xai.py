"""Explainability on one shared input space.

Every model is wrapped as f(x) -> class probabilities, where x is the 48 h x 20 scaled feature matrix that TiViT,
the LSTM, gradient boosting and TTM-20 read directly. Timestral and TTM (6 channels) get their inputs rebuilt from x
(inverse scaling, rain gaps from the R1_missing flag), so attributions of all models live on the same (hour, feature)
grid and can be compared. Methods: Integrated Gradients (TTM, LSTM; checked for completeness), occlusion and
permutation importance (all models, including TiViT, Timestral and gradient boosting).
"""
from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from benchmark.common import read_json
from benchmark.data import SplitData, TTM_CHANNELS
from classification_data import CALENDAR_COLUMNS
from precipitation_data import WEATHER_COLUMNS

TARGETS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "wet": lambda p: p[:, 1] + p[:, 2],
    "class2": lambda p: p[:, 2],
    "class1": lambda p: p[:, 1],
    "class0": lambda p: p[:, 0],
}
TARGET_LABELS = {"wet": "P(nass)", "class2": "P(Klasse 2)", "class1": "P(Klasse 1)", "class0": "P(trocken)"}


class FeatureCodec:
    """Maps the shared scaled features back to the original-unit inputs of Timestral and TTM."""

    def __init__(self, columns: list[str], statistics: dict):
        self.columns = list(columns)
        self.index = {c: i for i, c in enumerate(self.columns)}
        self.mean = {c: float(statistics[c]["mean"]) for c in WEATHER_COLUMNS}
        self.std = {c: float(statistics[c]["std"]) for c in WEATHER_COLUMNS}
        self.timestral_past = sorted(set(self.columns) - set(CALENDAR_COLUMNS) - {"R1"})

    @classmethod
    def from_dataset(cls, data_dir: str | Path) -> "FeatureCodec":
        state = json.loads((Path(data_dir) / "preprocessing.json").read_text())
        return cls(state["feature_columns"], state["statistics"])

    def column(self, x: torch.Tensor, name: str) -> torch.Tensor:
        """(B, T) values in original units for weather columns, raw values for flags and calendar."""
        values = x[..., self.index[name]]
        return values * self.std[name] + self.mean[name] if name in self.mean else values

    def rain_with_gaps(self, x: torch.Tensor) -> torch.Tensor:
        missing = x[..., self.index["R1_missing"]] > 0.5
        return torch.where(missing, torch.full_like(x[..., 0], float("nan")), self.column(x, "R1"))

    def ttm_channels(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.rain_with_gaps(x)] + [self.column(x, c) for c in TTM_CHANNELS[1:]], dim=-1)

    def timestral_inputs(self, x: torch.Tensor, future_known: torch.Tensor) -> dict:
        past = torch.stack([self.column(x, c) for c in self.timestral_past], dim=1)
        context_known = torch.stack([x[..., self.index[c]] for c in CALENDAR_COLUMNS], dim=1)
        return {"target": self.rain_with_gaps(x)[:, None, :], "past": past,
                "known": torch.cat([context_known, future_known], dim=-1)}


@dataclass
class ExplainableModel:
    name: str
    stage: str
    label: str
    horizon: int
    differentiable: bool
    device: str
    forward: Callable[[torch.Tensor, np.ndarray], torch.Tensor]  # (x on device, case indices) -> probabilities
    source: str = ""

    @property
    def key(self) -> str:
        return f"{self.name}__{self.stage}"

    @torch.no_grad()
    def predict(self, x: np.ndarray, idx: np.ndarray, batch_size: int = 64) -> np.ndarray:
        out = []
        for start in range(0, len(idx), batch_size):
            part = torch.as_tensor(x[start:start + batch_size], dtype=torch.float32, device=self.device)
            out.append(self.forward(part, idx[start:start + batch_size]).float().cpu())
        return torch.cat(out).numpy().astype(np.float64)


def adapter_forward(adapter, head, codec: FeatureCodec, split: SplitData) -> Callable:
    """f(x, idx) for a benchmark adapter: inputs are rebuilt from x; only per-case constants come from the split."""
    device = adapter.device
    target_idx = torch.from_numpy(split.target_idx).to(device)
    context = split.x.shape[1]

    def forward(x: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
        name = adapter.name
        if name in ("tivit", "lstm"):
            batch = {"x": x}
        elif name == "ttm_all":
            batch = {"channels": x, "length": split.length, "target_idx": target_idx}
        elif name == "ttm":
            batch = {"channels": codec.ttm_channels(x), "length": split.length, "target_idx": target_idx}
        elif name.startswith("timestral"):
            future = torch.as_tensor(split.known[idx][:, :, context:], dtype=torch.float32, device=device)
            batch = codec.timestral_inputs(x, future) | {"length": split.length, "target_idx": target_idx}
        else:
            raise ValueError(f"no XAI input mapping for {name}")
        return torch.softmax(head(adapter.encode(batch)), dim=1)

    return forward


def gradient_faithful(adapter) -> bool:
    """Whether input gradients can carry Integrated Gradients for this model.

    Timestral normalizes its inputs with statistics computed under no_grad, so input gradients ignore that the
    normalization moves with the input. TiViT rescales every channel image (median/IQR, then min-max with eps 1e-5):
    along an IG path from a reference with a flat channel (e.g. no rain) the image jumps within alpha < 1e-6, which no
    Riemann sum resolves (measured completeness error ~ |f(x) - f(reference)|). Both are explained with occlusion and
    permutation only."""
    return not adapter.name.startswith(("timestral", "tivit"))


def ig_complete(errors: np.ndarray, differences: np.ndarray, tolerance: float = 0.1) -> bool:
    """IG passes the completeness check if the attributions explain the output change up to `tolerance`."""
    return bool(np.abs(errors).mean() <= tolerance * np.abs(differences).mean() + 1e-3)


def _args_from_config(run_dir: Path, device: str) -> Namespace:
    config = read_json(run_dir / "config.json")
    for key in ("clip_dir", "cache_dir", "data_dir", "out_dir"):
        if config.get(key):
            config[key] = Path(config[key])
    # Paths from the cluster may not exist locally; fall back to this checkout's defaults.
    root = Path(__file__).resolve().parents[1]
    if not Path(config.get("clip_dir", "")).exists():
        config["clip_dir"] = root / "models/clip-vit-base-patch32"
    if not Path(config.get("cache_dir", "")).exists():
        config["cache_dir"] = root / ".cache/foundation_models"
    config["device"] = device
    return Namespace(**config)


def _validation_brier(directory: Path) -> float:
    scores = pd.read_csv(directory / "scores.csv").set_index("split")
    return float(scores.loc["validation", "brier_multiclass"])


def selected_finetuned_dir(base: Path) -> Path | None:
    """The learning rate the report selects (mean validation Brier), lowest seed that still has weights."""
    runs = [d for d in base.glob("finetuned/lr*_seed*") if (d / "scores.csv").exists()]
    if not runs:
        return None
    frame = pd.DataFrame({"dir": runs, "lr": [d.name.split("_seed")[0] for d in runs],
                          "seed": [int(d.name.split("_seed")[1]) for d in runs],
                          "brier": [_validation_brier(d) for d in runs]})
    best = frame.groupby("lr").brier.mean().idxmin()
    for row in frame[frame.lr == best].sort_values("seed").itertuples():
        if (row.dir / "checkpoint.safetensors").exists():
            return row.dir
    return None


def load_explainable(run_dir: Path, model: str, stage: str, splits: dict[str, SplitData], codec: FeatureCodec,
                     device: str) -> ExplainableModel:
    """Rebuild a trained benchmark model from its run directory."""
    from safetensors.torch import load_file

    from benchmark.heads import FeatureHead, Probe
    from benchmark.stages import load_finetuned
    import run_benchmark

    run_dir = Path(run_dir)
    horizon = splits["train"].horizon
    base = run_dir / f"h{horizon:02d}" / model
    split = splits["evaluation"]
    if model == "hgb":
        return _refit_hgb(base / "supervised", splits, horizon)
    args = _args_from_config(run_dir, device)
    adapter = run_benchmark.build_adapter(model, args, device, splits)
    if model == "lstm":
        directory = next((d for d in sorted(base.glob("supervised/seed*")) if (d / "checkpoint.safetensors").exists()), None)
        if directory is None:
            raise FileNotFoundError(f"no LSTM checkpoint under {base}")
        adapter.load_state_dict(load_file(str(directory / "checkpoint.safetensors")))
        head, source = torch.nn.Identity(), str(directory)
    else:
        probe = Probe.load(base / "frozen" / "probe.npz")
        if stage == "frozen":
            head, source = FeatureHead.from_probe(probe).to(device), str(base / "frozen")
        else:
            directory = selected_finetuned_dir(base)
            if directory is None:
                raise FileNotFoundError(f"no fine-tuned checkpoint under {base}/finetuned (weights stay on the cluster)")
            head, source = load_finetuned(adapter, directory, probe), str(directory)
    adapter.set_trainable(False)
    adapter.train_mode(False)
    head.eval()
    return ExplainableModel(model, stage, adapter.label, horizon, gradient_faithful(adapter), device,
                            adapter_forward(adapter, head, codec, split), source)


def _refit_hgb(directory: Path, splits: dict[str, SplitData], horizon: int) -> ExplainableModel:
    """Gradient boosting is refitted deterministically (same settings and iterations) instead of unpickling a model."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    record = read_json(directory / "run.json")
    settings = record["adapter"]["settings"]
    train = splits["train"]
    model = HistGradientBoostingClassifier(max_iter=record["adapter"]["iterations"], early_stopping=False, **settings)
    model.fit(train.x.reshape(len(train), -1), train.y)
    columns = [int(c) for c in model.classes_]

    def forward(x: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
        raw = model.predict_proba(x.detach().cpu().numpy().reshape(len(x), -1))
        full = np.zeros((len(raw), 3))
        full[:, columns] = raw
        return torch.as_tensor(full, dtype=torch.float32)

    return ExplainableModel("hgb", "supervised", record.get("label", "Gradient Boosting"), horizon, False, "cpu", forward,
                            str(directory))


# --- case selection and baseline ------------------------------------------------

def select_cases(split: SplitData, per_class: int) -> np.ndarray:
    """Up to `per_class` cases of every class, evenly spread over the year (deterministic, label-stratified)."""
    chosen = []
    for k in range(3):
        cases = np.flatnonzero(split.y == k)
        if len(cases):
            chosen.append(cases[np.linspace(0, len(cases) - 1, min(per_class, len(cases))).round().astype(int)])
    return np.unique(np.concatenate(chosen))


def mean_baseline(train: SplitData) -> np.ndarray:
    """Average training input (per feature, constant over time): the reference for occlusion."""
    return np.broadcast_to(train.x.mean(axis=(0, 1)), train.x.shape[1:]).astype(np.float32).copy()


def reference_inputs(train: SplitData, count: int) -> np.ndarray:
    """Real training inputs spread over the training period: the references for Integrated Gradients.

    A time-constant baseline is degenerate for TiViT: its images are invariant to affine changes of a channel, so
    every point of the straight path baseline -> x gives the same image and the gradients vanish.
    """
    positions = np.linspace(0, len(train) - 1, min(count, len(train))).round().astype(int)
    return train.x[positions].astype(np.float32)


# --- methods ------------------------------------------------------------------

def integrated_gradients(model: ExplainableModel, x: np.ndarray, idx: np.ndarray, baseline: np.ndarray, target: str,
                         steps: int = 32, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint-rule Integrated Gradients. `baseline` is one input (T, F) or several references (K, T, F); with K
    references the attributions are averaged (expected-gradients style) and explain f(x) - mean_k f(b_k).
    Returns attributions (n, T, F) and completeness errors (n,)."""
    if not model.differentiable:
        raise ValueError(f"{model.key} is not differentiable; use occlusion or permutation importance")
    references = baseline[None] if baseline.ndim == 2 else baseline
    total, errors = None, None
    for reference in references:
        attribution, error = _integrated_gradients(model, x, idx, reference, target, steps, batch_size)
        total = attribution if total is None else total + attribution
        errors = error if errors is None else errors + error
    return total / len(references), errors / len(references)


def _integrated_gradients(model, x, idx, baseline, target, steps, batch_size):
    select = TARGETS[target]
    device = model.device
    base = torch.as_tensor(baseline, dtype=torch.float32, device=device)
    alphas = (torch.arange(steps, dtype=torch.float32, device=device) + 0.5) / steps
    per_chunk = max(1, batch_size // steps)
    attributions, errors = [], []
    for start in range(0, len(idx), per_chunk):
        xs = torch.as_tensor(x[start:start + per_chunk], dtype=torch.float32, device=device)
        ids = idx[start:start + per_chunk]
        n = len(xs)
        path = (base[None, None] + alphas[None, :, None, None] * (xs[:, None] - base[None, None])).reshape(n * steps, *xs.shape[1:])
        path.requires_grad_(True)
        output = select(model.forward(path, np.repeat(ids, steps)))
        gradients = torch.autograd.grad(output.sum(), path)[0].reshape(n, steps, *xs.shape[1:]).mean(dim=1)
        attribution = ((xs - base[None]) * gradients).detach()
        with torch.no_grad():
            ends = select(model.forward(torch.cat([xs, base[None].expand_as(xs)]), np.concatenate([ids, ids])))
        errors.append((attribution.sum(dim=(1, 2)) - (ends[:n] - ends[n:])).cpu().numpy())
        attributions.append(attribution.cpu().numpy())
    return np.concatenate(attributions), np.concatenate(errors)


@torch.no_grad()
def occlusion(model: ExplainableModel, x: np.ndarray, idx: np.ndarray, baseline: np.ndarray, target: str,
              window: int = 6, batch_size: int = 64) -> np.ndarray:
    """Drop in the target probability when one feature in one time window is set to the baseline: (n, T/window, F)."""
    select = TARGETS[target]
    hours, features = x.shape[1:]
    blocks = int(np.ceil(hours / window))
    reference = select(torch.as_tensor(model.predict(x, idx, batch_size)))
    result = np.zeros((len(idx), blocks, features), dtype=np.float32)
    for b in range(blocks):
        span = slice(b * window, min((b + 1) * window, hours))
        for f in range(features):
            occluded = x.copy()
            occluded[:, span, f] = baseline[span, f]
            changed = select(torch.as_tensor(model.predict(occluded, idx, batch_size)))
            result[:, b, f] = (reference - changed).numpy()
    return result


def permutation_groups(columns: list[str], hours: int) -> dict[str, tuple[list[int], slice]]:
    groups = {c: ([i], slice(None)) for i, c in enumerate(columns)}
    every = list(range(len(columns)))
    groups |= {"Stunden 1-6 vor Ausgabe": (every, slice(hours - 6, hours)),
               "Stunden 7-24": (every, slice(hours - 24, hours - 6)),
               "Stunden 25-48": (every, slice(0, hours - 24))}
    return groups


@torch.no_grad()
def permutation_importance(model: ExplainableModel, split: SplitData, idx: np.ndarray, columns: list[str],
                           repeats: int = 3, seed: int = 0, batch_size: int = 64) -> pd.DataFrame:
    """Increase of the multiclass Brier score when a feature (all hours) or a time block is shuffled across cases."""
    x, y = split.x[idx], split.y[idx]
    onehot = np.eye(3)[y]

    def brier(p):
        return float(np.square(p - onehot).sum(axis=1).mean())

    reference = brier(model.predict(x, idx, batch_size))
    rng = np.random.default_rng(seed)
    cases, all_hours = np.arange(len(x)), np.arange(x.shape[1])
    rows = []
    for name, (features, span) in permutation_groups(columns, x.shape[1]).items():
        hours = all_hours[span]
        increases = []
        for _ in range(repeats):
            permuted = x.copy()
            permuted[np.ix_(cases, hours, features)] = x[np.ix_(rng.permutation(len(x)), hours, features)]
            increases.append(brier(model.predict(permuted, idx, batch_size)) - reference)
        rows.append({"group": name, "kind": "feature" if len(features) == 1 else "time",
                     "brier_increase": float(np.mean(increases)), "brier_increase_std": float(np.std(increases)),
                     "reference_brier": reference, "n_cases": len(x), "repeats": repeats})
    return pd.DataFrame(rows)


def shap_players(hours: int, features: int, level: str, window: int = 6) -> np.ndarray:
    """Player masks (M, T, F): one per feature over all hours, or one per time block over all features (TimeSHAP)."""
    if level == "features":
        return np.repeat(np.eye(features, dtype=bool)[:, None, :], hours, axis=1)
    if level == "events":
        blocks = int(np.ceil(hours / window))
        masks = np.zeros((blocks, hours, features), dtype=bool)
        for b in range(blocks):
            masks[b, b * window:(b + 1) * window] = True
        return masks
    raise ValueError(f"unknown SHAP level {level}")


def shap_coalitions(players: int, samples: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Coalitions (n, M) without the empty and full one, with Kernel SHAP weights.

    All 2^M - 2 coalitions if that fits into `samples` (exact Shapley values), otherwise sizes drawn from the Shapley
    kernel with complementary pairs (antithetic sampling); sampled coalitions then carry equal weights.
    """
    from itertools import product
    from math import comb
    m = players
    if 2 ** m - 2 <= samples:
        z = np.array([c for c in product([False, True], repeat=m) if 0 < sum(c) < m], dtype=bool)
        sizes = z.sum(axis=1)
        weights = np.array([(m - 1) / (comb(m, s) * s * (m - s)) for s in sizes])
        return z, weights / weights.sum()
    rng = np.random.default_rng(seed)
    sizes = np.arange(1, m)
    probability = (m - 1) / (sizes * (m - sizes))
    drawn = rng.choice(sizes, size=max(1, samples // 2), p=probability / probability.sum())
    z = np.zeros((2 * len(drawn), m), dtype=bool)
    for i, s in enumerate(drawn):
        z[2 * i, rng.choice(m, size=s, replace=False)] = True
        z[2 * i + 1] = ~z[2 * i]
    return z, np.full(len(z), 1 / len(z))


@torch.no_grad()
def kernel_shap(model: ExplainableModel, x: np.ndarray, idx: np.ndarray, background: np.ndarray, targets: list[str],
                level: str = "features", window: int = 6, samples: int = 256, batch_size: int = 64,
                seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    """Kernel SHAP over feature or time-block players; absent players take the background value.

    Model-agnostic (also TiViT, Timestral, gradient boosting). The values add up exactly to f(x) - f(background).
    Returns per target {"values": (n, M), "base": f(background) (n,), "output": f(x) (n,)}.
    """
    players = shap_players(x.shape[1], x.shape[2], level, window)
    z, weights = shap_coalitions(len(players), samples, seed)
    masks = (z[:, :, None, None] & players[None]).any(axis=1)
    probs = np.zeros((len(x), len(z), 3))
    for i in range(len(x)):
        inputs = np.where(masks, x[i][None], background[None]).astype(np.float32)
        probs[i] = model.predict(inputs, np.repeat(idx[i], len(z)), batch_size)
    ends = model.predict(np.concatenate([x, np.broadcast_to(background, x.shape)]).astype(np.float32),
                         np.concatenate([idx, idx]), batch_size)
    design = (z[:, :-1].astype(float) - z[:, -1:].astype(float))
    gram = design.T @ (weights[:, None] * design) + 1e-9 * np.eye(design.shape[1])
    result = {}
    for target in targets:
        select = TARGETS[target]
        value = select(torch.as_tensor(probs.reshape(-1, 3))).numpy().reshape(len(x), len(z))
        output, base = (select(torch.as_tensor(ends)).numpy().reshape(2, len(x)))
        delta = output - base
        rhs = (value - base[:, None]) - z[None, :, -1] * delta[:, None]
        rest = np.linalg.solve(gram, design.T @ (weights[:, None] * rhs.T)).T
        values = np.concatenate([rest, (delta - rest.sum(axis=1))[:, None]], axis=1)
        result[target] = {"values": values.astype(np.float32), "base": base, "output": output}
    return result
