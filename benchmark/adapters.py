"""Model adapters: every model maps a batch of cases to one frozen/trainable feature vector.

Protocol shared by all three families (frozen stage and fine-tuning use the same code path):
    cases -> adapter.encode -> feature z -> head -> three class probabilities
TiViT: z = L2-normalized concatenation of per-channel CLIP embeddings.
Timestral: z = 9 quantiles x 3 target hours of the covariate-conditioned forecast.
TTM: z = point forecasts of the 3 target hours for every physical channel.
"""
from __future__ import annotations

from contextlib import nullcontext
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from benchmark.data import SplitData, TTM_CHANNELS
from classification_data import CALENDAR_COLUMNS
from foundation_classifiers import QUANTILE_LEVELS
from tivit_classifier import time_images

ROOT = Path(__file__).resolve().parents[1]
CLIP_DIR = ROOT / "models" / "clip-vit-base-patch32"
HUB_PATTERNS = ["*.json", "*.safetensors", "LICENSE*"]


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def snapshot(model_id: str, revision: str | None, cache_dir, local_files_only: bool) -> Path:
    """Safetensors/JSON only: no pickled checkpoints are ever downloaded or loaded.

    An existing directory is used as is, e.g. a checkpoint copied from another machine.
    """
    if Path(model_id).is_dir():
        return Path(model_id)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model_id, revision=revision, cache_dir=str(cache_dir) if cache_dir else None,
                                  local_files_only=local_files_only, allow_patterns=HUB_PATTERNS))


def to_device(array: np.ndarray, device: str) -> torch.Tensor:
    return torch.as_tensor(array, dtype=torch.float32).to(device)


class Adapter:
    name = ""
    label = ""
    signed_log = True
    default_batch_size = 64
    # head_ratio: head learning rate = ratio x backbone learning rate during fine-tuning.
    default_ft = {"epochs": 20, "lr_backbone": 1e-4, "head_ratio": 10.0}

    def __init__(self, device: str, precision: str = "fp32"):
        if precision not in {"fp32", "bf16"}:
            raise ValueError("precision must be fp32 or bf16")
        self.device, self.precision = device, precision
        self.metadata: dict = {}

    def modules(self) -> list[nn.Module]:
        raise NotImplementedError

    def make_batch(self, split: SplitData, idx: np.ndarray) -> dict:
        raise NotImplementedError

    def encode(self, batch: dict) -> torch.Tensor:
        raise NotImplementedError

    def autocast(self):
        if self.precision == "bf16" and str(self.device).startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def parameters(self):
        for module in self.modules():
            yield from module.parameters()

    def parameter_counts(self) -> dict:
        params = list(self.parameters())
        return {"total": int(sum(p.numel() for p in params)),
                "trainable": int(sum(p.numel() for p in params if p.requires_grad))}

    def set_trainable(self, flag: bool) -> None:
        for p in self.parameters():
            p.requires_grad_(flag)

    def train_mode(self, flag: bool) -> None:
        for module in self.modules():
            module.train(flag)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {f"adapter.{i}.{k}": v.detach().cpu().clone()
                for i, module in enumerate(self.modules()) for k, v in module.state_dict().items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        for i, module in enumerate(self.modules()):
            prefix = f"adapter.{i}."
            module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})


class TiViTAdapter(Adapter):
    name = "tivit"
    label = "TiViT (CLIP ViT-B/32)"
    signed_log = False
    default_batch_size = 32
    # Adam moves every one of the 15k head weights by ~lr per step; a 10x head rate would swamp the probe.
    default_ft = {"epochs": 8, "lr_backbone": 1e-5, "head_ratio": 1.0}

    def __init__(self, device: str, precision: str = "fp32", model_dir: str | Path | None = None,
                 layer: int = 6, segment: int = 7, stride: int = 1, model=None):
        super().__init__(device, precision)
        model_dir = Path(model_dir or CLIP_DIR)
        if model is None:
            weights = model_dir / "model.safetensors"
            if not weights.exists() or weights.stat().st_size < 10_000_000:
                raise FileNotFoundError(f"{weights} is missing or a Git LFS pointer; run `git lfs pull`")
            from transformers import CLIPVisionModel
            model = CLIPVisionModel.from_pretrained(str(model_dir), local_files_only=True, use_safetensors=True)
        if not 1 <= layer <= model.config.num_hidden_layers:
            raise ValueError("layer outside vision transformer depth")
        # Layers above the read-out layer never influence the embedding; drop them for speed.
        # transformers<5 nests the tower in `vision_model`, newer versions expose it directly.
        encoder = getattr(model, "vision_model", model).encoder
        encoder.layers = encoder.layers[:layer]
        self.model = model.to(device).eval()
        self.model.requires_grad_(False)
        self.layer, self.segment, self.stride = layer, segment, stride
        self.image_size = model.config.image_size
        mean, std = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
        preprocessor = model_dir / "preprocessor_config.json"
        if preprocessor.exists():
            config = json.loads(preprocessor.read_text())
            mean, std = config.get("image_mean", mean), config.get("image_std", std)
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        provenance = model_dir / "provenance.json"
        self.metadata = {
            "model": "openai/clip-vit-base-patch32 (local safetensors)", "layer": layer, "segment": segment,
            "stride_samples": stride, "aggregation": "mean over tokens incl. CLS; channel concatenation; L2 normalization",
            "image_size": self.image_size, "feature": "20 channels x hidden size",
            "provenance": json.loads(provenance.read_text()) if provenance.exists() else None,
            "versions": {"transformers": _version("transformers")},
        }

    def modules(self):
        return [self.model]

    def make_batch(self, split, idx):
        return {"x": to_device(split.x[idx], self.device)}

    def encode(self, batch):
        x = batch["x"]
        cases, _, channels = x.shape
        images = time_images(x, self.segment, self.stride, self.image_size)  # (cases*channels, 3, H, W)
        pixels = (images - self.mean) / self.std  # same CLIP normalization as the HF processor, on the GPU
        with self.autocast():  # encoder output of the last kept layer == hidden_states[layer] of the full model
            hidden = self.model(pixel_values=pixels).last_hidden_state
        embedding = hidden.float().mean(dim=1).reshape(cases, channels * hidden.shape[-1])
        return F.normalize(embedding, dim=1)


class TimestralAdapter(Adapter):
    name = "timestral"
    label = "Timestral"
    signed_log = True
    default_batch_size = 256
    default_ft = {"epochs": 25, "lr_backbone": 5e-5, "head_ratio": 10.0}

    def __init__(self, forecaster, device: str, precision: str = "fp32", metadata: dict | None = None):
        super().__init__(device, "fp32")  # inference of the checkpoint was validated in float32 only
        if precision != "fp32":
            print("Timestral runs in float32; --precision is ignored for this model", flush=True)
        self.forecaster = forecaster
        levels = list(forecaster.quantile_levels)
        try:
            self.level_index = [next(i for i, v in enumerate(levels) if np.isclose(q, v)) for q in QUANTILE_LEVELS]
        except StopIteration as exc:
            raise ValueError("Timestral does not expose the required shared quantile levels") from exc
        self.metadata = {"features": "9 quantiles x 3 target hours", "quantile_levels": list(QUANTILE_LEVELS),
                         "inference": "symmetric averaging + non-negative clipping (native defaults)",
                         "covariates": "past: physical + flags; known: UTC calendar",
                         "versions": {"timestral": _version("timestral")}, **(metadata or {})}

    @classmethod
    def from_pretrained(cls, device: str, model_id: str = "mistralai/Timestral-5M", revision: str | None = None,
                        cache_dir=None, local_files_only: bool = False, precision: str = "fp32",
                        name: str = "timestral", label: str = "Timestral"):
        from timestral import TimestralForecaster
        path = snapshot(model_id, revision, cache_dir, local_files_only)
        forecaster = TimestralForecaster.from_pretrained(str(path), device=device, local_files_only=True)
        adapter = cls(forecaster, device, precision, {"model_id": model_id, "revision": path.name})
        adapter.name, adapter.label = name, label
        return adapter

    def modules(self):
        return [self.forecaster.model]

    def make_batch(self, split, idx):
        return {
            "target": to_device(split.target[idx], self.device)[:, None, :],
            "past": to_device(split.past[idx], self.device),
            "known": to_device(split.known[idx], self.device),
            "length": split.length, "target_idx": torch.from_numpy(split.target_idx).to(self.device),
        }

    def forecast(self, context, past, known, length: int) -> torch.Tensor:
        """Differentiable twin of TimestralForecaster.forecast for numeric covariates."""
        from timestral.forecaster import _negate, nonnegative_context
        f = self.forecaster
        inputs, mask = f._as_context(context, None)
        b, t = inputs.shape[0], inputs.shape[-1]
        past_rows = f._as_covariates(past, b, t, "past_covariates")
        known_rows = f._as_covariates(known, b, t + length, "known_covariates")
        if known_rows is not None and not f.supports_known_covariates:
            raise ValueError("this checkpoint cannot condition on known-future covariates")
        quantiles = f._forecast_raw(inputs, mask, length, past_covariates=past_rows, known_covariates=known_rows)
        mirrored = f._forecast_raw(-inputs, mask, length, past_covariates=_negate(past_rows),
                                   known_covariates=_negate(known_rows))
        quantiles = 0.5 * (quantiles + (-mirrored).flip(-1))
        eligible = nonnegative_context(inputs, mask)
        return torch.where(eligible[..., None, None], quantiles.clamp_min(0), quantiles)

    def encode(self, batch):
        q = self.forecast(batch["target"], batch["past"], batch["known"], batch["length"])  # (B, 1, L, Q)
        q = q[:, 0][:, batch["target_idx"]][..., self.level_index]
        return q.reshape(q.shape[0], -1).float()


# Short-context TTM branches; the 48 h lookback is zero-padded and masked by the model itself.
TTM_BRANCHES = ((16, "52-16-ft-r2.1"), (30, "90-30-ft-r2.1"))


def ttm_branch(length: int) -> str:
    for capacity, revision in TTM_BRANCHES:
        if length <= capacity:
            return revision
    raise ValueError(f"no short-context TTM branch forecasts {length} steps")


class TTMAdapter(Adapter):
    """channel_set 'physical': 6 station variables in original units (rain NaN masked);
    'all': the same 20 scaled features as TiViT, the LSTM and gradient boosting (equal-information variant)."""
    name = "ttm"
    label = "Tiny Time Mixers"
    signed_log = True
    default_batch_size = 512
    default_ft = {"epochs": 25, "lr_backbone": 1e-4, "head_ratio": 10.0}

    def __init__(self, model, device: str, precision: str = "fp32", metadata: dict | None = None,
                 channel_set: str = "physical"):
        super().__init__(device, "fp32")
        if precision != "fp32":
            print("TTM runs in float32; --precision is ignored for this model", flush=True)
        if channel_set not in {"physical", "all"}:
            raise ValueError("channel_set must be 'physical' or 'all'")
        self.channel_set = channel_set
        if channel_set == "all":
            self.name, self.label = "ttm_all", "Tiny Time Mixers (20 Kanäle)"
        self.model = model.to(device).eval()
        self.model.requires_grad_(False)
        channels = TTM_CHANNELS if channel_set == "physical" else "20 scaled shared features"
        self.metadata = {"features": f"point forecasts of 3 target hours x {model.config.num_input_channels} channels",
                         "channels": channels, "context_length": model.config.context_length,
                         "prediction_length": model.config.prediction_length,
                         "frequency_token": "hourly" if model.config.resolution_prefix_tuning else None,
                         "versions": {"granite-tsfm": _version("granite-tsfm")}, **(metadata or {})}

    @classmethod
    def from_pretrained(cls, device: str, length: int, model_id: str = "ibm-granite/granite-timeseries-ttm-r2",
                        revision: str | None = None, cache_dir=None, local_files_only: bool = False,
                        precision: str = "fp32", channel_set: str = "physical", n_channels: int | None = None):
        from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction
        revision = revision or ttm_branch(length)
        path = snapshot(model_id, revision, cache_dir, local_files_only)
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"TTM branch {revision} has no model.safetensors; pickled checkpoints are not loaded")
        n_channels = n_channels or len(TTM_CHANNELS)
        # A checkpoint config may restrict the forecast channels; this adapter needs all of them.
        model = TinyTimeMixerForPrediction.from_pretrained(
            str(path), num_input_channels=n_channels, prediction_channel_indices=None,
            exogenous_channel_indices=None, local_files_only=True, use_safetensors=True)
        return cls(model, device, precision, {"model_id": model_id, "revision": revision, "snapshot": path.name},
                   channel_set=channel_set)

    def modules(self):
        return [self.model]

    def make_batch(self, split, idx):
        values = split.channels[idx] if self.channel_set == "physical" else split.x[idx]
        return {"channels": to_device(values, self.device),
                "length": split.length, "target_idx": torch.from_numpy(split.target_idx).to(self.device)}

    def encode(self, batch):
        channels = batch["channels"]
        observed = torch.isfinite(channels)
        # Unknown rain is masked, not filled: the model's scaler ignores unobserved steps.
        values = torch.nan_to_num(channels, nan=0.0)
        arguments = {"past_values": values, "past_observed_mask": observed, "return_dict": True, "return_loss": False}
        if self.model.config.resolution_prefix_tuning:
            arguments["freq_token"] = torch.full((len(values),), 7, dtype=torch.long, device=values.device)  # hourly
        forecast = self.model(**arguments).prediction_outputs  # (B, P, channels), original units
        if forecast.shape[1] < batch["length"]:
            raise ValueError(f"TTM forecasts {forecast.shape[1]} steps, {batch['length']} required")
        if forecast.shape[2] != channels.shape[2]:
            raise ValueError(f"TTM returned {forecast.shape[2]} channels, {channels.shape[2]} expected")
        selected = forecast[:, batch["target_idx"], :]
        return selected.reshape(len(selected), -1).float()


class SequenceClassifier(nn.Module):
    """Classical deep reference: two-layer LSTM over the 48 h x 20 features, trained from scratch."""

    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class LSTMAdapter(Adapter):
    """encode() returns class logits, so the benchmark uses an identity head for this model."""
    name = "lstm"
    label = "LSTM (von Grund auf trainiert)"
    default_batch_size = 256

    def __init__(self, device: str, n_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__(device, "fp32")
        self.model = SequenceClassifier(n_features, hidden_size, num_layers, dropout).to(device)
        self.metadata = {"architecture": f"LSTM {num_layers}x{hidden_size}, dropout {dropout}, linear head",
                         "input": "48 h x 20 scaled shared features"}

    def modules(self):
        return [self.model]

    def make_batch(self, split, idx):
        return {"x": to_device(split.x[idx], self.device)}

    def encode(self, batch):
        return self.model(batch["x"])
