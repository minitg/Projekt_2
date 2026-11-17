"""Model-neutral in-memory arrays for every split, built once from the audited classification bundle."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from classification_data import CALENDAR_COLUMNS, PrecipitationClassificationBundle
from foundation_classifiers import validate_records

SPLITS = ("train", "validation", "evaluation")
# R1 is the observed rain history (NaN stays unknown); the others are the physical station variables.
TTM_CHANNELS = ["R1", "TT_TU", "RF_TU", "SD_SO", "F", "P0"]


@dataclass
class SplitData:
    split: str
    horizon: int
    cases: pd.DataFrame
    y: np.ndarray
    x: np.ndarray                 # (N, lookback, 20) scaled features; TiViT input and tabular baseline
    target: np.ndarray            # (N, T) observed rain [mm], NaN = unknown
    past: np.ndarray              # (N, Cp, T) past covariates in original units
    past_names: list[str]
    known: np.ndarray             # (N, 4, T + L) calendar covariates over context and forecast period
    channels: np.ndarray          # (N, T, len(TTM_CHANNELS)) multivariate history for TTM
    length: int                   # forecast length including the withheld observation gap
    target_idx: np.ndarray        # the last three forecast hours are the classified block
    days: np.ndarray              # UTC issue day, the bootstrap block

    def __len__(self) -> int:
        return len(self.y)

    @property
    def case_ids(self) -> np.ndarray:
        return self.cases.case_id.to_numpy(dtype=str)

    def class_counts(self) -> list[int]:
        return np.bincount(self.y, minlength=3).tolist()


def evenly_spaced(n: int, max_cases: int | None) -> np.ndarray:
    """Label-independent, chronological subset used by every model for technical runs."""
    if max_cases is None or n <= max_cases:
        return np.arange(n)
    if max_cases < 1:
        raise ValueError("max cases must be positive")
    return np.linspace(0, n - 1, max_cases).round().astype(int)


def load_split(bundle: PrecipitationClassificationBundle, horizon: int, split: str,
               max_cases: int | None = None) -> SplitData:
    cases = bundle.select(horizon, split)
    if cases.empty:
        raise ValueError(f"no eligible cases for horizon={horizon}, split={split}")
    cases = cases.iloc[evenly_spaced(len(cases), max_cases)].reset_index(drop=True)
    subset = replace(bundle, cases=cases)
    x, y, cases = subset.arrays(horizon, split)

    targets, pasts, knowns, channels, ids = [], [], [], [], []
    past_names = None
    batch: list[dict] = []

    def flush():
        nonlocal past_names
        validate_records(batch)
        if past_names is None:
            past_names = sorted(set(batch[0]["past_covariates"]) - set(CALENDAR_COLUMNS))
        for r in batch:
            ids.append(r["case_id"])
            targets.append(r["target"])
            pasts.append([r["past_covariates"][k] for k in past_names])
            knowns.append([np.concatenate([r["past_covariates"][k], r["future_covariates"][k]]) for k in CALENDAR_COLUMNS])
            channels.append(np.stack([r["target"]] + [r["past_covariates"][k] for k in TTM_CHANNELS[1:]], axis=1))
        batch.clear()

    length = None
    target_idx = None
    for record in subset.foundation_records(horizon, split):
        length, target_idx = record["prediction_length"], record["class_target_hour_indices"]
        batch.append(record)
        if len(batch) == 512:
            flush()
    if batch:
        flush()
    if ids != cases.case_id.tolist():
        raise ValueError("forecast records and classification arrays disagree on case order")
    return SplitData(
        split=split, horizon=horizon, cases=cases, y=y, x=x,
        target=np.asarray(targets, dtype=np.float32), past=np.asarray(pasts, dtype=np.float32),
        past_names=past_names, known=np.asarray(knowns, dtype=np.float32),
        channels=np.asarray(channels, dtype=np.float32), length=int(length),
        target_idx=np.asarray(target_idx, dtype=np.int64),
        days=cases.issue_time.dt.strftime("%Y-%m-%d").to_numpy(),
    )


def load_all_splits(bundle, horizon: int, max_cases: int | None = None) -> dict[str, SplitData]:
    return {split: load_split(bundle, horizon, split, max_cases) for split in SPLITS}
