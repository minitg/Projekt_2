"""Three-class heads on frozen features: GPU-capable linear probe and the matching torch module."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEFAULT_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def signed_log1p(x):
    """Keeps sign information of negative forecasts while compressing heavy rain amounts."""
    return torch.sign(x) * torch.log1p(torch.abs(x)) if isinstance(x, torch.Tensor) else np.sign(x) * np.log1p(np.abs(x))


@dataclass
class Probe:
    """Standardized multinomial logistic regression; serializable without pickle."""
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    signed_log: bool
    info: dict = field(default_factory=dict)

    def transform(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if self.signed_log:
            z = signed_log1p(z)
        return (z - self.mean) / self.scale

    def predict_proba(self, z) -> np.ndarray:
        logits = self.transform(z) @ self.coefficients.T + self.intercept
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)

    def save(self, path: str | Path) -> None:
        import json
        np.savez_compressed(path, mean=self.mean, scale=self.scale, coefficients=self.coefficients,
                            intercept=self.intercept, signed_log=np.array(self.signed_log),
                            info=np.array(json.dumps(self.info)))

    @classmethod
    def load(cls, path: str | Path) -> "Probe":
        import json
        with np.load(path, allow_pickle=False) as saved:
            return cls(saved["mean"], saved["scale"], saved["coefficients"], saved["intercept"],
                       bool(saved["signed_log"]), json.loads(str(saved["info"])))


def _softmax_brier(logits: torch.Tensor, y: torch.Tensor) -> float:
    p = torch.softmax(logits, dim=1)
    return float((p - torch.nn.functional.one_hot(y, 3).to(p.dtype)).pow(2).sum(1).mean())


def _fit_logistic(x: torch.Tensor, y: torch.Tensor, c: float, start, max_iter: int):
    """min_W,b  C * sum CE + 0.5 * ||W||^2  (sklearn's objective; intercept unpenalized)."""
    n, d = x.shape
    w = (start[0] if start else torch.zeros(3, d, dtype=x.dtype, device=x.device)).clone().requires_grad_(True)
    b = (start[1] if start else torch.zeros(3, dtype=x.dtype, device=x.device)).clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-7, tolerance_change=1e-12,
                                  history_size=20, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(x @ w.T + b, y) + w.pow(2).sum() / (2 * c * n)
        loss.backward()
        return loss

    optimizer.step(closure)
    closure()
    grad_norm = float(torch.cat([w.grad.flatten(), b.grad]).norm())
    return w.detach(), b.detach(), grad_norm


def fit_probe(z_train, y_train, z_val, y_val, *, signed_log: bool, c_grid=DEFAULT_C_GRID,
              device: str = "cpu", max_iter: int = 500) -> Probe:
    """Fit on train only; the regularization C is chosen by the validation multiclass Brier score."""
    z_train = np.asarray(z_train, dtype=np.float32 if np.shape(z_train)[1] > 2048 else np.float64)  # TiViT: 15k dims
    if signed_log:
        z_train = signed_log1p(z_train)
    mean = z_train.mean(axis=0, dtype=np.float64)
    scale = z_train.std(axis=0, dtype=np.float64)
    # Constant inputs (e.g. TiViT images of flat channels) only carry float noise; dividing by that noise
    # would turn tiny backbone updates during fine-tuning into huge logits.
    positive = scale[scale > 0]
    constant = scale < max(1e-8, 1e-3 * float(np.median(positive)) if len(positive) else 1e-8)
    scale[constant] = 1.0
    dtype = torch.float32 if str(device).startswith("cuda") else torch.float64
    probe = Probe(mean, scale, np.zeros((3, len(mean))), np.zeros(3), signed_log)
    x_train = torch.as_tensor((z_train - mean) / scale, dtype=dtype, device=device)
    x_val = torch.as_tensor(probe.transform(z_val), dtype=dtype, device=device)
    t_train = torch.as_tensor(y_train, dtype=torch.long, device=device)
    t_val = torch.as_tensor(y_val, dtype=torch.long, device=device)
    best, start, trials = None, None, []
    for c in sorted(c_grid):  # warm starts along an increasing C path
        w, b, grad_norm = _fit_logistic(x_train, t_train, c, start, max_iter)
        start = (w, b)
        brier = _softmax_brier(x_val @ w.T + b, t_val)
        trials.append({"c": c, "validation_brier": brier, "grad_norm": grad_norm})
        if best is None or brier < best[0] - 1e-9:
            best = (brier, c, w.cpu().numpy().astype(np.float64), b.cpu().numpy().astype(np.float64))
    probe.coefficients, probe.intercept = best[2], best[3]
    probe.coefficients[:, constant] = 0.0
    probe.info = {"selected_c": best[1], "selection": "validation multiclass Brier", "trials": trials,
                  "feature_dim": int(len(mean)), "constant_features": int(constant.sum()),
                  "solver": "torch LBFGS (strong Wolfe)", "preprocessing":
                  ("signed log1p, " if signed_log else "") + "train-only standardization"}
    return probe


class FeatureHead(nn.Module):
    """Probe as a torch module: signed log (optional), normalization, trainable linear layer.

    The normalization is a BatchNorm initialized with the probe's train statistics: in eval mode it equals the probe,
    while fine-tuning re-normalizes backbone drift instead of amplifying it (TiViT features vary by ~1e-3).
    """

    def __init__(self, mean: np.ndarray, scale: np.ndarray, signed_log: bool, n_classes: int = 3):
        super().__init__()
        self.signed_log = signed_log
        mean, scale = np.asarray(mean, dtype=np.float64), np.asarray(scale, dtype=np.float64)
        positive = scale[scale > 0]
        # BatchNorm's absolute eps needs inputs of order one.
        prescale = float(np.median(positive)) if len(positive) else 1.0
        self.register_buffer("prescale", torch.tensor(prescale, dtype=torch.float32))
        self.norm = nn.BatchNorm1d(len(mean), affine=False, eps=1e-6, momentum=0.1)
        with torch.no_grad():
            self.norm.running_mean.copy_(torch.as_tensor(mean / prescale, dtype=torch.float32))
            self.norm.running_var.copy_(torch.as_tensor((scale / prescale) ** 2, dtype=torch.float32))
        self.linear = nn.Linear(len(mean), n_classes)

    @classmethod
    def from_probe(cls, probe: Probe) -> "FeatureHead":
        head = cls(probe.mean, probe.scale, probe.signed_log)
        with torch.no_grad():
            head.linear.weight.copy_(torch.as_tensor(probe.coefficients, dtype=torch.float32))
            head.linear.bias.copy_(torch.as_tensor(probe.intercept, dtype=torch.float32))
        return head.eval()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float()
        if self.signed_log:
            z = signed_log1p(z)
        return self.linear(self.norm(z / self.prescale))
