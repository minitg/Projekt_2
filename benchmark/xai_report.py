"""Figures and tables for the explanations computed by run_xai.py (German labels)."""
from __future__ import annotations

from pathlib import Path
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.analysis import COLORS, MODEL_ORDER, STAGE_ORDER, _setup_style, display  # noqa: E402
from benchmark.common import read_json  # noqa: E402
from benchmark.xai import TARGET_LABELS  # noqa: E402

FEATURE_NAMES = {"TT_TU": "Temperatur", "RF_TU": "rel. Feuchte", "R1": "Niederschlag", "SD_SO": "Sonnenschein",
                 "F": "Wind", "P0": "Luftdruck", "hour_sin": "Tageszeit (sin)", "hour_cos": "Tageszeit (cos)",
                 "day_sin": "Jahreszeit (sin)", "day_cos": "Jahreszeit (cos)"}


def feature_label(column: str) -> str:
    for suffix, text in (("_missing", " fehlt"), ("_carried", " fortgeschrieben")):
        if column.endswith(suffix):
            return FEATURE_NAMES.get(column[: -len(suffix)], column[: -len(suffix)]) + text
    return FEATURE_NAMES.get(column, column)


def load_explanations(run_dir: Path) -> list[dict]:
    items = []
    for directory in sorted((Path(run_dir) / "xai").glob("h[0-9][0-9]/*__*")):
        if not (directory / "run.json").exists() or not (directory / "explanations.npz").exists():
            continue
        record = read_json(directory / "run.json")
        with np.load(directory / "explanations.npz", allow_pickle=False) as saved:
            arrays = {k: saved[k] for k in saved.files}
        permutation = pd.read_csv(directory / "permutation.csv") if (directory / "permutation.csv").exists() else None
        items.append({"record": record, "arrays": arrays, "permutation": permutation, "dir": directory,
                      "model": record["model"], "stage": record["stage"], "horizon": record["horizon_h"]})
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    return sorted(items, key=lambda i: (i["horizon"], order.get(i["model"], 99), STAGE_ORDER.index(i["stage"])))


def _ig_usable(item: dict, target: str) -> bool:
    """IG results that failed the completeness check in run_xai are not shown (occlusion is used instead)."""
    return (f"ig_{target}" in item["arrays"]
            and item["record"].get("sanity", {}).get(f"ig_{target}", {}).get("complete", True))


def _attribution(item: dict, target: str) -> tuple[np.ndarray | None, str]:
    """Per-case (hours or windows, features) attributions: IG if available and complete, otherwise occlusion."""
    arrays = item["arrays"]
    if _ig_usable(item, target):
        return arrays[f"ig_{target}"], "ig"
    if f"occlusion_{target}" in arrays:
        return arrays[f"occlusion_{target}"], "occlusion"
    return None, ""


def importance_table(items: list[dict], method: str, target: str) -> pd.DataFrame:
    """Share of mean |attribution| per feature (summed over time), one column per model; columns sum to 1."""
    data = {}
    for item in items:
        values = item["arrays"].get(f"{method}_{target}")
        if values is None or (method == "ig" and not _ig_usable(item, target)):
            continue
        per_feature = np.abs(values).mean(axis=0).sum(axis=0)
        data[display(item["model"], item["stage"])] = per_feature / max(per_feature.sum(), 1e-12)
    if not data:
        return pd.DataFrame()
    columns = [feature_label(c) for c in items[0]["arrays"]["columns"]]
    return pd.DataFrame(data, index=columns)


def _bars(ax, table: pd.DataFrame, items: list[dict], title: str) -> None:
    order = table.mean(axis=1).sort_values().index
    table = table.loc[order]
    width = 0.8 / max(len(table.columns), 1)
    colors = {display(i["model"], i["stage"]): COLORS.get(i["model"], "#444") for i in items}
    for j, column in enumerate(table.columns):
        hatch = "//" if "fine-tuned" in column else None
        ax.barh(np.arange(len(table)) + (j - (len(table.columns) - 1) / 2) * width, table[column], height=width,
                color=colors.get(column, "#444"), hatch=hatch, edgecolor="black", linewidth=0.3, label=column)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table.index, fontsize=8)
    ax.set(title=title, xlabel="Anteil an der Gesamtattribution")


def fig_features(items, horizon, target, out: Path) -> None:
    ig, occ = importance_table(items, "ig", target), importance_table(items, "occlusion", target)
    panels = [(t, n) for t, n in ((ig, "Integrated Gradients"), (occ, "Okklusion (alle Modelle)")) if not t.empty]
    if not panels:
        raise ValueError("no attributions")
    fig, axes = plt.subplots(1, len(panels), figsize=(8 * len(panels), 9), squeeze=False)
    for ax, (table, name) in zip(axes[0], panels):
        _bars(ax, table, items, name)
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Welche Merkmale treiben {TARGET_LABELS[target]}? Horizont {horizon} h (mittlerer Betrag, normiert)")
    fig.tight_layout()
    fig.savefig(out / f"xai_01_merkmale_{target}_h{horizon:02d}.png", dpi=160)
    plt.close(fig)


def fig_time(items, horizon, target, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    drawn = False
    for item in items:
        values, method = _attribution(item, target)
        if values is None:
            continue
        profile = np.abs(values).mean(axis=0).sum(axis=1)
        profile = profile / max(profile.sum(), 1e-12)
        if method == "ig":
            lags = np.arange(-len(profile), 0)
        else:
            window = int(item["arrays"]["window"])
            lags = -len(profile) * window + window * np.arange(len(profile)) + window / 2
            profile = profile / window
        ax.plot(lags, profile, color=COLORS.get(item["model"], "#444"), linestyle="--" if item["stage"] == "frozen" else "-",
                marker="o" if method == "occlusion" else None, ms=3, label=f"{display(item['model'], item['stage'])} ({method})")
        drawn = True
    if not drawn:
        raise ValueError("no attributions")
    ax.set(xlabel="Stunden vor dem letzten Eingabewert", ylabel="Anteil je Stunde",
           title=f"Zeitprofil der Attribution ({TARGET_LABELS[target]}), Horizont {horizon} h")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"xai_02_zeitprofil_{target}_h{horizon:02d}.png", dpi=160)
    plt.close(fig)


def fig_heatmaps(items, horizon, target, out: Path) -> None:
    shown = [(item, *_attribution(item, target)) for item in items]
    shown = [s for s in shown if s[1] is not None]
    if not shown:
        raise ValueError("no attributions")
    columns = [feature_label(c) for c in shown[0][0]["arrays"]["columns"]]
    cols = min(3, len(shown))
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 5.2 * rows), squeeze=False)
    for ax, (item, values, method) in zip(axes.flat, shown):
        mean = np.abs(values).mean(axis=0).T
        image = ax.imshow(mean, aspect="auto", cmap="magma")
        ax.set_yticks(range(len(columns)))
        ax.set_yticklabels(columns, fontsize=6)
        steps = mean.shape[1]
        ax.set_xticks(np.linspace(0, steps - 1, min(steps, 7)).round())
        unit = 1 if method == "ig" else int(item["arrays"]["window"])
        ax.set_xticklabels([f"-{(steps - int(t)) * unit}h" for t in np.linspace(0, steps - 1, min(steps, 7)).round()], fontsize=7)
        ax.set_title(f"{display(item['model'], item['stage'])} ({method})", fontsize=9)
        ax.grid(False)
        fig.colorbar(image, ax=ax, fraction=0.04)
    for ax in list(axes.flat)[len(shown):]:
        ax.axis("off")
    fig.suptitle(f"Mittlere |Attribution| nach Stunde und Merkmal ({TARGET_LABELS[target]}), Horizont {horizon} h")
    fig.tight_layout()
    fig.savefig(out / f"xai_03_heatmaps_{target}_h{horizon:02d}.png", dpi=150)
    plt.close(fig)


def permutation_table(items) -> pd.DataFrame:
    frames = []
    for item in items:
        if item["permutation"] is not None:
            frame = item["permutation"].copy()
            frame["modell"] = display(item["model"], item["stage"])
            frame["model"], frame["stage"] = item["model"], item["stage"]
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fig_permutation(items, horizon, out: Path) -> None:
    table = permutation_table(items)
    if table.empty:
        raise ValueError("no permutation results")
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [3, 1.2]})
    for ax, kind, title in zip(axes, ["feature", "time"], ["je Merkmal (alle Stunden)", "je Zeitblock (alle Merkmale)"]):
        part = table[table.kind == kind].copy()
        part["label"] = [feature_label(g) if kind == "feature" else g for g in part.group]
        pivot = part.pivot_table(index="label", columns="modell", values="brier_increase")
        errors = part.pivot_table(index="label", columns="modell", values="brier_increase_std")
        order = pivot.mean(axis=1).sort_values().index
        pivot, errors = pivot.loc[order], errors.loc[order]
        width = 0.8 / max(len(pivot.columns), 1)
        colors = {display(i["model"], i["stage"]): COLORS.get(i["model"], "#444") for i in items}
        for j, column in enumerate(pivot.columns):
            ax.barh(np.arange(len(pivot)) + (j - (len(pivot.columns) - 1) / 2) * width, pivot[column], xerr=errors[column],
                    height=width, color=colors.get(column, "#444"), hatch="//" if "fine-tuned" in column else None,
                    edgecolor="black", linewidth=0.3, label=column, error_kw={"lw": 0.6})
        ax.set_yticks(range(len(pivot)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=f"Permutation {title}", xlabel="Anstieg des Brier-Scores (größer = wichtiger)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Globale Wichtigkeit (Permutation auf Evaluation), Horizont {horizon} h")
    fig.tight_layout()
    fig.savefig(out / f"xai_04_permutation_h{horizon:02d}.png", dpi=160)
    plt.close(fig)


def agreement_table(items, target: str) -> pd.DataFrame:
    """Spearman rank correlation of the per-feature occlusion importance between models."""
    table = importance_table(items, "occlusion", target)
    return table.rank().corr() if table.shape[1] > 1 else pd.DataFrame()


def fig_agreement(items, horizon, target, out: Path) -> None:
    table = agreement_table(items, target)
    if table.empty:
        raise ValueError("needs two models")
    fig, ax = plt.subplots(figsize=(1.0 * len(table) + 3, 0.9 * len(table) + 2))
    image = ax.imshow(table.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(table)))
    ax.set_xticklabels(table.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table.index, fontsize=8)
    for i in range(len(table)):
        for j in range(len(table)):
            ax.text(j, i, f"{table.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.04)
    ax.set_title(f"Übereinstimmung der Erklärungen (Spearman, Okklusion, {TARGET_LABELS[target]}), {horizon} h", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"xai_05_uebereinstimmung_{target}_h{horizon:02d}.png", dpi=160)
    plt.close(fig)


def example_cases(items) -> list[int]:
    """Shared case positions: the heaviest observed rain case of each class (by the mean predicted probability)."""
    first = items[0]["arrays"]
    common = set(first["case_ids"])
    for item in items[1:]:
        common &= set(item["arrays"]["case_ids"])
    positions = [i for i, c in enumerate(first["case_ids"]) if c in common]
    chosen = []
    for k in (2, 1, 0):
        candidates = [i for i in positions if first["y"][i] == k]
        if candidates:
            chosen.append(max(candidates, key=lambda i: np.nansum(first["rain_mm"][i])))
    return chosen


def fig_examples(items, horizon, target, out: Path) -> None:
    shown = [i for i in items if _attribution(i, target)[0] is not None]
    if not shown:
        raise ValueError("no attributions")
    columns = [feature_label(c) for c in shown[0]["arrays"]["columns"]]
    for position in example_cases(shown):
        case_id = shown[0]["arrays"]["case_ids"][position]
        fig, axes = plt.subplots(len(shown) + 1, 1, figsize=(12, 2.0 + 3.2 * len(shown)), squeeze=False,
                                 gridspec_kw={"height_ratios": [1] + [2.4] * len(shown)})
        rain = shown[0]["arrays"]["rain_mm"][position]
        axes[0][0].bar(np.arange(-len(rain), 0), np.nan_to_num(rain), color="#3182bd")
        axes[0][0].set(ylabel="Regen [mm/h]", title=f"Fall {case_id}: beobachtete Klasse {int(shown[0]['arrays']['y'][position])}")
        for ax, item in zip(axes[1:, 0], shown):
            values, method = _attribution(item, target)
            row = list(item["arrays"]["case_ids"]).index(case_id)
            data = values[row].T
            limit = max(np.abs(data).max(), 1e-9)
            ax.imshow(data, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set_yticks(range(len(columns)))
            ax.set_yticklabels(columns, fontsize=6)
            p = item["arrays"]["probs"][row]
            ax.set_title(f"{display(item['model'], item['stage'])} ({method}): P = [{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]", fontsize=9)
            ax.grid(False)
        fig.suptitle(f"Einzelfall-Erklärung für {TARGET_LABELS[target]} (rot = erhöht, blau = senkt), Horizont {horizon} h")
        fig.tight_layout()
        fig.savefig(out / f"xai_06_beispiel_{target}_h{horizon:02d}_{case_id}.png", dpi=140)
        plt.close(fig)


def shap_tables(items, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of mean |SHAP| per feature and per time block (oldest block first), one column per model."""
    tables = []
    for level in ("features", "events"):
        data = {}
        for item in items:
            values = item["arrays"].get(f"shap_{level}_{target}")
            if values is not None:
                mean = np.abs(values).mean(axis=0)
                data[display(item["model"], item["stage"])] = mean / max(mean.sum(), 1e-12)
        if not data:
            tables.append(pd.DataFrame())
            continue
        if level == "features":
            index = [feature_label(c) for c in items[0]["arrays"]["columns"]]
        else:
            hours, window = len(items[0]["arrays"]["x"][0]), int(items[0]["arrays"]["window"])
            blocks = len(next(iter(data.values())))
            lag = [f"-{h}h" if h else "0h" for h in range(hours, -1, -1)]
            index = [f"{lag[min(hours, b * window)]} bis {lag[min(hours, (b + 1) * window)]}" for b in range(blocks)]
        tables.append(pd.DataFrame(data, index=index))
    return tables[0], tables[1]


def fig_shap(items, horizon, target, out: Path) -> None:
    features, events = shap_tables(items, target)
    if features.empty and events.empty:
        raise ValueError("no SHAP values")
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.4, 1]})
    if not features.empty:
        _bars(axes[0], features, items, "Kernel SHAP je Merkmal (alle Stunden)")
        axes[0].legend(fontsize=7, loc="lower right")
    if not events.empty:
        colors = {display(i["model"], i["stage"]): COLORS.get(i["model"], "#444") for i in items}
        for column in events.columns:
            axes[1].plot(range(len(events)), events[column], marker="o", color=colors.get(column, "#444"),
                         linestyle="-" if "fine-tuned" in column else "--", label=column)
        axes[1].set_xticks(range(len(events)))
        axes[1].set_xticklabels(events.index, rotation=45, ha="right", fontsize=8)
        axes[1].set(title="Kernel SHAP je Zeitblock (alle Merkmale)", ylabel="Anteil an der Gesamtattribution")
    fig.suptitle(f"Shapley-Werte für {TARGET_LABELS[target]}, Horizont {horizon} h (mittlerer Betrag, normiert)")
    fig.tight_layout()
    fig.savefig(out / f"xai_07_shap_{target}_h{horizon:02d}.png", dpi=160)
    plt.close(fig)


def cost_table(items) -> pd.DataFrame:
    rows = []
    for item in items:
        record = item["record"]
        rows.append({"Modell": display(item["model"], item["stage"]), "Horizont": item["horizon"], "Fälle": record["cases"],
                     **{f"Sekunden {k}": v for k, v in record["seconds"].items()},
                     **{f"IG-Vollständigkeitsfehler {k[3:]}": v["mean_abs_completeness_error"] for k, v in record["sanity"].items()},
                     **{f"IG |f(x)-f(Basis)| {k[3:]}": v["mean_abs_output_difference"] for k, v in record["sanity"].items()},
                     **{f"IG vollständig {k[3:]}": v.get("complete") for k, v in record["sanity"].items()}})
    return pd.DataFrame(rows)


def build_xai_report(run_dir: Path) -> Path | None:
    run_dir = Path(run_dir)
    items = load_explanations(run_dir)
    if not items:
        print("xai report: no explanations found", flush=True)
        return None
    out = run_dir / "xai" / "abbildungen"
    tables = run_dir / "xai" / "tabellen"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    _setup_style()
    targets = [t for t in TARGET_LABELS if any(f"{m}_{t}" in i["arrays"] for i in items
                                               for m in ("ig", "occlusion", "shap_features", "shap_events"))]
    for horizon in sorted({i["horizon"] for i in items}):
        group = [i for i in items if i["horizon"] == horizon]
        for target in targets:
            for name, function in [("Merkmale", fig_features), ("Zeitprofil", fig_time), ("Heatmaps", fig_heatmaps),
                                   ("Übereinstimmung", fig_agreement), ("Beispiele", fig_examples), ("SHAP", fig_shap)]:
                try:
                    function(group, horizon, target, out)
                except Exception as error:
                    print(f"xai report: {name} {target} h={horizon} übersprungen ({type(error).__name__}: {error})", flush=True)
                    if __import__("os").environ.get("BENCHMARK_DEBUG"):
                        traceback.print_exc()
            for method in ("ig", "occlusion"):
                table = importance_table(group, method, target)
                if not table.empty:
                    table.to_csv(tables / f"merkmale_{method}_{target}_h{horizon:02d}.csv")
            agreement = agreement_table(group, target)
            if not agreement.empty:
                agreement.to_csv(tables / f"uebereinstimmung_{target}_h{horizon:02d}.csv")
            for level, table in zip(("merkmale", "zeit"), shap_tables(group, target)):
                if not table.empty:
                    table.to_csv(tables / f"shap_{level}_{target}_h{horizon:02d}.csv")
        try:
            fig_permutation(group, horizon, out)
        except Exception as error:
            print(f"xai report: Permutation h={horizon} übersprungen ({type(error).__name__}: {error})", flush=True)
        permutation = permutation_table(group)
        if not permutation.empty:
            permutation.to_csv(tables / f"permutation_h{horizon:02d}.csv", index=False)
    cost_table(items).to_csv(tables / "xai_aufwand_und_pruefung.csv", index=False)
    print(f"xai report written to {run_dir / 'xai'}", flush=True)
    return run_dir / "xai"
