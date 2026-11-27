"""Figures, LaTeX/markdown tables and auto-generated findings for a benchmark run (German labels)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.common import paired_difference_ci, read_json, seed_mean_terms  # noqa: E402

NAMES = {"tivit": "TiViT", "timestral": "Timestral-5M", "timestral_28m": "Timestral-28M", "timestral_209m": "Timestral-209M",
         "ttm": "TTM", "ttm_all": "TTM (20 Kanäle)", "lstm": "LSTM", "hgb": "Gradient Boosting",
         "markov": "Markov-Kette", "saisonal": "Saisonal (Monat×Stunde)", "climatology": "Klimatologie"}
STAGE_NAMES = {"frozen": "eingefroren", "finetuned": "fine-tuned", "supervised": "überwacht", "reference": "Referenz"}
MODEL_ORDER = ["tivit", "timestral", "timestral_28m", "timestral_209m", "ttm", "ttm_all", "lstm", "hgb", "markov",
               "saisonal", "climatology"]
STAGE_ORDER = ["frozen", "finetuned", "supervised", "reference"]
COLORS = {"tivit": "#1f77b4", "timestral": "#d95f02", "timestral_28m": "#e6550d", "timestral_209m": "#a63603",
          "ttm": "#1b9e77", "ttm_all": "#66c2a5", "lstm": "#e7298a", "hgb": "#7570b3", "markov": "#a6761d",
          "saisonal": "#e6ab02", "climatology": "#7f7f7f"}
MARKERS = {"frozen": "o", "finetuned": "s", "supervised": "D", "reference": "X"}
CLASS_NAMES = ["Klasse 0 (trocken)", "Klasse 1 (leicht)", "Klasse 2 (stark)"]
MONTHS = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
# direction of each table column: True = lower is better
LOWER_IS_BETTER = {"brier_multiclass": True, "rps": True, "log_loss": True, "ece_wet": True, "brier_skill_vs_climatology": False,
                   "macro_f1": False, "balanced_accuracy": False, "accuracy": False, "wet_auc": False, "wet_ap": False,
                   "heavy_auc": False, "heavy_ap": False, "class2_recall": False, "class2_f1": False}


def display(model: str, stage: str) -> str:
    base = NAMES.get(model, model)
    return base if stage in ("supervised", "reference") else f"{base} ({STAGE_NAMES.get(stage, stage)})"


def _sort_key(model: str, stage: str) -> tuple:
    return (MODEL_ORDER.index(model) if model in MODEL_ORDER else 99, STAGE_ORDER.index(stage) if stage in STAGE_ORDER else 99)


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    keys = [_sort_key(m, s) for m, s in zip(frame.model, frame.stage)]
    return frame.iloc[np.argsort([k[0] * 10 + k[1] for k in keys], kind="stable")].reset_index(drop=True)


def _style(model: str, stage: str) -> dict:
    return {"color": COLORS.get(model, "#444444"), "marker": MARKERS.get(stage, "o"),
            "linestyle": "--" if stage == "frozen" else "-", "mfc": "white" if stage == "frozen" else COLORS.get(model, "#444444")}


@dataclass
class Context:
    data: object
    out: Path
    formats: tuple
    dpi: int

    def save(self, fig, name: str) -> None:
        for extension in self.formats:
            fig.savefig(self.out / "abbildungen" / f"{name}.{extension}", dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)

    @property
    def note(self) -> str:
        return " – temperatur-kalibriert auf Validation" if getattr(self.data, "calibrated", False) else ""


def _setup_style() -> None:
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 110, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8,
                         "font.size": 9})


def _summary(ctx: Context, horizon: int, reference: bool = False) -> pd.DataFrame:
    frame = ctx.data.summary[ctx.data.summary.horizon_h == horizon]
    if not reference:
        frame = frame[frame.model != "climatology"]
    return _ordered(frame)


def _entries(ctx: Context, horizon: int, reference: bool = False) -> list:
    chosen = [e for e in ctx.data.entries if e.horizon == horizon and (reference or e.model != "climatology")]
    return sorted(chosen, key=lambda e: _sort_key(e.model, e.stage))


def _climatology(ctx: Context, horizon: int, column: str):
    row = ctx.data.summary[(ctx.data.summary.horizon_h == horizon) & (ctx.data.summary.model == "climatology")]
    return None if row.empty or column not in row else float(row[column].iloc[0])


# --- figures ---------------------------------------------------------------

def fig_overview(ctx: Context, horizon: int) -> None:
    summary = _summary(ctx, horizon)
    summary = summary.sort_values("brier_multiclass", ascending=False).reset_index(drop=True)
    panels = [("brier_multiclass", "Multiklassen-Brier (niedriger besser)"), ("rps", "RPS (niedriger besser)"),
              ("macro_f1", "Macro-F1 (höher besser)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.55 * len(summary) + 2.2), sharey=True)
    for ax, (metric, title) in zip(axes, panels):
        for i, row in summary.iterrows():
            style = _style(row.model, row.stage)
            low, high = row.get(f"{metric}_ci_low"), row.get(f"{metric}_ci_high")
            error = None if low is None or high is None or not np.isfinite(low) else [[row[metric] - low], [high - row[metric]]]
            ax.errorbar(row[metric], i, xerr=error, fmt=style["marker"], color=style["color"], mfc=style["mfc"], ms=8, capsize=3)
        reference = _climatology(ctx, horizon, metric)
        if reference is not None:
            ax.axvline(reference, color="#7f7f7f", linestyle=":")
        ax.set_title(title)
        ax.set_yticks(range(len(summary)))
        ax.set_yticklabels([display(m, s) for m, s in zip(summary.model, summary.stage)])
    fig.suptitle(f"Evaluation 2024, Horizont {horizon} h: Mittel über Seeds, 95%-Intervall (Block-Bootstrap über Tage); "
                 f"gepunktete Linie = Klimatologie{ctx.note}")
    fig.tight_layout()
    ctx.save(fig, f"01_uebersicht_h{horizon:02d}")


def fig_roc_pr(ctx: Context, horizon: int) -> None:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    entries = [e for e in _entries(ctx, horizon) if e.y.max() > 0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for e in entries:
        p = e.probs[0]
        style = _style(e.model, e.stage)
        wet, heavy = (e.y > 0).astype(int), (e.y == 2).astype(int)
        wet_p = p[:, 1] + p[:, 2]
        label = display(e.model, e.stage)
        if 0 < wet.sum() < len(wet):
            fpr, tpr, _ = roc_curve(wet, wet_p)
            axes[0].plot(fpr, tpr, color=style["color"], linestyle=style["linestyle"], label=f"{label} ({roc_auc_score(wet, wet_p):.3f})")
            precision, recall, _ = precision_recall_curve(wet, wet_p)
            axes[1].plot(recall, precision, color=style["color"], linestyle=style["linestyle"],
                         label=f"{label} ({average_precision_score(wet, wet_p):.3f})")
        if heavy.sum() > 0:
            precision, recall, _ = precision_recall_curve(heavy, p[:, 2])
            axes[2].plot(recall, precision, color=style["color"], linestyle=style["linestyle"],
                         label=f"{label} ({average_precision_score(heavy, p[:, 2]):.3f})")
    if entries:
        y = entries[0].y
        axes[0].plot([0, 1], [0, 1], color="black", lw=0.8)
        axes[1].axhline((y > 0).mean(), color="black", lw=0.8, linestyle=":")
        axes[2].axhline((y == 2).mean(), color="black", lw=0.8, linestyle=":")
    for ax, title, x, yl in zip(axes, ["ROC: nass vs. trocken (AUC)", "Precision-Recall: nass (AP)", "Precision-Recall: Klasse 2 (AP)"],
                                ["Falsch-positiv-Rate", "Recall", "Recall"], ["Richtig-positiv-Rate", "Precision", "Precision"]):
        ax.set(title=title, xlabel=x, ylabel=yl)
        ax.legend(loc="best")
    fig.suptitle(f"Trennschärfe, Horizont {horizon} h (erster Seed; gestrichelt = eingefroren, gepunktet = Basisrate)")
    fig.tight_layout()
    ctx.save(fig, f"02_roc_pr_h{horizon:02d}")


def _reliability(ax, probability, observed, style, label) -> None:
    edges = np.unique(np.quantile(probability, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        return
    index = np.clip(np.digitize(probability, edges[1:-1]), 0, len(edges) - 2)
    groups = np.unique(index)
    ax.plot([probability[index == g].mean() for g in groups], [observed[index == g].mean() for g in groups],
            marker=style["marker"], ms=4, color=style["color"], linestyle=style["linestyle"], label=label)


def fig_calibration(ctx: Context, horizon: int) -> None:
    entries = _entries(ctx, horizon)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), gridspec_kw={"height_ratios": [3, 1.6]})
    for column, (name, getter, target) in enumerate([
            ("nass (P1 + P2)", lambda p: p[:, 1] + p[:, 2], lambda y: (y > 0).astype(float)),
            ("Klasse 2 (stark)", lambda p: p[:, 2], lambda y: (y == 2).astype(float))]):
        top, bottom = axes[0, column], axes[1, column]
        upper = 0.0
        for e in entries:
            probability, observed = getter(e.probs[0]), target(e.y)
            style = _style(e.model, e.stage)
            _reliability(top, probability, observed, style, display(e.model, e.stage))
            bottom.hist(probability, bins=30, histtype="step", color=style["color"], linestyle=style["linestyle"], log=True)
            upper = max(upper, probability.max(), observed.mean())
        limit = min(1.0, max(upper * 1.1, 0.05))
        top.plot([0, limit], [0, limit], color="black", lw=0.8)
        top.set(title=f"Kalibrierung: {name}", xlabel="vorhergesagte Wahrscheinlichkeit", ylabel="beobachtete Häufigkeit",
                xlim=(0, limit), ylim=(0, limit))
        bottom.set(title="Verteilung der Vorhersagen (Schärfe)", xlabel="vorhergesagte Wahrscheinlichkeit", ylabel="Fälle (log)")
        top.legend(loc="upper left")
    fig.suptitle(f"Zuverlässigkeit, Horizont {horizon} h (Dezil-Bins, erster Seed){ctx.note}")
    fig.tight_layout()
    ctx.save(fig, f"03_kalibrierung_h{horizon:02d}")


def fig_confusion(ctx: Context, horizon: int) -> None:
    entries = _entries(ctx, horizon)
    columns = min(4, len(entries))
    rows = int(np.ceil(len(entries) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.7 * columns, 3.6 * rows), squeeze=False)
    for ax, e in zip(axes.flat, entries):
        matrix = np.zeros((3, 3))
        np.add.at(matrix, (e.y, e.probs[0].argmax(axis=1)), 1)
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{int(matrix[i, j])}\n{normalized[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if normalized[i, j] > 0.6 else "black")
        ax.set(xticks=[0, 1, 2], yticks=[0, 1, 2], xlabel="vorhergesagt", ylabel="beobachtet", title=display(e.model, e.stage))
        ax.grid(False)
    for ax in list(axes.flat)[len(entries):]:
        ax.axis("off")
    fig.suptitle(f"Konfusionsmatrizen (Zeilen normiert), Horizont {horizon} h")
    fig.tight_layout()
    ctx.save(fig, f"04_konfusion_h{horizon:02d}")


def fig_classes(ctx: Context, horizon: int) -> None:
    summary = _summary(ctx, horizon)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    width = 0.8 / max(len(summary), 1)
    for ax, (metric, title) in zip(axes, [("recall", "Recall"), ("precision", "Precision"), ("f1", "F1")]):
        for i, row in summary.iterrows():
            values = [row.get(f"class{k}_{metric}", np.nan) for k in range(3)]
            style = _style(row.model, row.stage)
            ax.bar(np.arange(3) + (i - (len(summary) - 1) / 2) * width, values, width, color=style["color"],
                   alpha=0.45 if row.stage == "frozen" else 0.95, hatch="//" if row.stage == "finetuned" else None,
                   edgecolor="black", linewidth=0.4, label=display(row.model, row.stage))
        ax.set_xticks(range(3))
        ax.set_xticklabels(CLASS_NAMES, fontsize=8)
        ax.set_title(title)
    axes[0].legend(loc="upper right")
    fig.suptitle(f"Güte je Klasse, Horizont {horizon} h (schraffiert = fine-tuned, blass = eingefroren)")
    fig.tight_layout()
    ctx.save(fig, f"05_klassen_h{horizon:02d}")


def monthly_frame(ctx: Context, horizon: int) -> pd.DataFrame:
    rows = []
    for e in _entries(ctx, horizon, reference=True):
        terms = seed_mean_terms(e.y, e.probs)["brier_multiclass"]
        frame = pd.DataFrame({"month": e.months, "brier": terms, "wet": (e.y > 0).astype(float)})
        grouped = frame.groupby("month").agg(brier=("brier", "mean"), wet_share=("wet", "mean"), n=("brier", "size"))
        for month, row in grouped.iterrows():
            rows.append({"horizon_h": horizon, "model": e.model, "stage": e.stage, "month": int(month), **row.to_dict()})
    return pd.DataFrame(rows)


def fig_seasonal(ctx: Context, horizon: int) -> None:
    frame = monthly_frame(ctx, horizon)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    reference = frame[frame.model == "climatology"].set_index("month")
    for (model, stage), group in frame.groupby(["model", "stage"]):
        style = _style(model, stage)
        group = group.set_index("month")
        axes[0].plot(group.index, group.brier, marker=style["marker"], ms=4, color=style["color"],
                     linestyle=":" if model == "climatology" else style["linestyle"], label=display(model, stage))
        if model != "climatology" and not reference.empty:
            skill = 1 - group.brier / reference.brier.reindex(group.index)
            axes[1].plot(group.index, skill, marker=style["marker"], ms=4, color=style["color"], linestyle=style["linestyle"])
    base = frame[frame.model == "climatology"]
    if not base.empty:
        twin = axes[0].twinx()
        twin.bar(base.month, base.wet_share, color="#bbbbbb", alpha=0.35, width=0.6)
        twin.set_ylabel("Anteil nasser Fälle")
        twin.grid(False)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[0].set(title="Brier je Monat (2024)", ylabel="Multiklassen-Brier")
    axes[1].set(title="Brier-Skill gegen Klimatologie je Monat", ylabel="Skill (höher besser)")
    for ax in axes:
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(MONTHS)
    axes[0].legend(loc="upper left", ncol=2)
    fig.suptitle(f"Jahresgang, Horizont {horizon} h (kleine Monatsstichproben: Schwankungen vorsichtig lesen)")
    fig.tight_layout()
    ctx.save(fig, f"06_jahresgang_h{horizon:02d}")


def finetune_gain(ctx: Context, horizon: int, n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    entries = {(e.model, e.stage): e for e in _entries(ctx, horizon)}
    summary = _summary(ctx, horizon).set_index(["model", "stage"])
    for model in MODEL_ORDER:
        frozen, tuned = entries.get((model, "frozen")), entries.get((model, "finetuned"))
        if frozen is None or tuned is None or not np.array_equal(frozen.case_ids, tuned.case_ids):
            continue
        a, b = seed_mean_terms(tuned.y, tuned.probs), seed_mean_terms(frozen.y, frozen.probs)
        row = {"horizon_h": horizon, "model": model}
        for metric in ("brier_multiclass", "rps", "log_loss"):
            result = paired_difference_ci(a[metric], b[metric], tuned.days, n_boot=n_boot)
            row.update({f"delta_{metric}": result["mean"], f"delta_{metric}_ci_low": result["ci_low"],
                        f"delta_{metric}_ci_high": result["ci_high"]})
        minutes = float(summary.loc[(model, "finetuned"), "fine_tuning_seconds"] or 0) / 60
        row.update({"significant_95": bool(row["delta_brier_multiclass_ci_high"] < 0 or row["delta_brier_multiclass_ci_low"] > 0),
                    "fine_tuning_minutes": minutes, "epochs_run": summary.loc[(model, "finetuned"), "epochs_run"],
                    "best_epoch": summary.loc[(model, "finetuned"), "best_epoch"],
                    "brier_gain_per_minute": -row["delta_brier_multiclass"] / minutes if minutes > 0 else np.nan,
                    "delta_macro_f1": summary.loc[(model, "finetuned"), "macro_f1"] - summary.loc[(model, "frozen"), "macro_f1"]})
        rows.append(row)
    return pd.DataFrame(rows)


def fig_finetune_gain(ctx: Context, horizon: int) -> None:
    gain = finetune_gain(ctx, horizon)
    if gain.empty:
        raise ValueError("no model has both frozen and fine-tuned runs")
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.9 * len(gain) + 2.8))
    positions = np.arange(len(gain))
    for ax, metric, title in zip(axes[:2], ["brier_multiclass", "rps"],
                                 ["Änderung des Brier durch Fine-Tuning (negativ = besser)", "Änderung des RPS (negativ = besser)"]):
        value = gain[f"delta_{metric}"]
        error = [value - gain[f"delta_{metric}_ci_low"], gain[f"delta_{metric}_ci_high"] - value]
        ax.barh(positions, value, xerr=error, color=[COLORS[m] for m in gain.model], capsize=4, edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(positions)
        ax.set_yticklabels([NAMES[m] for m in gain.model])
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
    axes[1].set_yticklabels([])
    axes[2].barh(positions, gain.fine_tuning_minutes, color=[COLORS[m] for m in gain.model], edgecolor="black", linewidth=0.5)
    for i, row in gain.iterrows():
        axes[2].text(row.fine_tuning_minutes, i, f"  {int(row.epochs_run)} Ep.", va="center", fontsize=8)
    axes[2].set_title("Fine-Tuning-Zeit [min]", fontsize=10)
    axes[2].set_yticks(positions)
    axes[2].set_yticklabels([])
    axes[2].invert_yaxis()
    fig.suptitle(f"Nutzen und Kosten des Fine-Tunings, Horizont {horizon} h (gepaarte Differenz, 95%-Intervall)")
    fig.tight_layout()
    ctx.save(fig, f"07_finetuning_gewinn_h{horizon:02d}")


def cost_frame(summary: pd.DataFrame) -> pd.DataFrame:
    """Minutes to obtain each model: frozen = features + probe, fine-tuned = frozen + fine-tuning, others = training."""
    frame = summary.copy()
    frozen = frame[frame.stage == "frozen"].set_index("model").feature_and_probe_seconds
    cost = []
    for row in frame.itertuples():
        if row.stage == "frozen":
            base = row.feature_and_probe_seconds
        elif row.stage == "finetuned":
            base = (frozen.get(row.model, 0) or 0) + (row.fine_tuning_seconds or 0)
        else:
            base = row.fit_seconds
        cost.append(base / 60 if base is not None and np.isfinite(base) else np.nan)
    frame["cost_minutes"] = cost
    return frame


def _frontier(x: np.ndarray, y: np.ndarray) -> list[int]:
    """Indices not dominated by another point (lower x, higher y)."""
    return [i for i in range(len(x)) if np.isfinite(x[i]) and np.isfinite(y[i])
            and not any(np.isfinite(x[j]) and x[j] <= x[i] and y[j] >= y[i] and (x[j] < x[i] or y[j] > y[i]) for j in range(len(x)))]


def fig_pareto(ctx: Context, horizon: int) -> None:
    frame = cost_frame(_summary(ctx, horizon))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, column, xlabel in zip(axes, ["ms_per_case_batched", "cost_minutes"],
                                  ["Inferenzzeit pro Fall [ms], Batch (log)", "Aufwand bis zum Modell [min] (log)"]):
        x, y = frame[column].to_numpy(dtype=float), frame.brier_skill_vs_climatology.to_numpy(dtype=float)
        for i, row in frame.iterrows():
            if not (np.isfinite(x[i]) and np.isfinite(y[i])) or x[i] <= 0:
                continue
            style = _style(row.model, row.stage)
            ax.scatter(x[i], y[i], s=110, marker=style["marker"], facecolor=style["mfc"], edgecolor=style["color"], linewidth=1.8, zorder=3)
            ax.annotate(display(row.model, row.stage), (x[i], y[i]), textcoords="offset points",
                        xytext=(7, 6 if i % 2 == 0 else -13), fontsize=8)  # alternate so coinciding points stay readable
        front = sorted(_frontier(x, y), key=lambda i: x[i])
        if len(front) > 1:
            ax.step(x[front], y[front], where="post", color="black", lw=0.8, linestyle=":", label="Pareto-Front")
            ax.legend(loc="center right")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.axhline(0, color="#7f7f7f", lw=0.8)
        ax.set(xlabel=xlabel, ylabel="Brier-Skill gegen Klimatologie (höher besser)")
    axes[0].set_title("Güte gegen Inferenzzeit")
    axes[1].set_title("Güte gegen Trainingsaufwand (Features + Schicht [+ Fine-Tuning] bzw. Training)")
    fig.suptitle(f"Güte-Kosten-Abwägung, Horizont {horizon} h (oben links ist am besten){ctx.note}")
    fig.tight_layout()
    ctx.save(fig, f"08_guete_vs_zeit_h{horizon:02d}")


def fig_learning_curves(ctx: Context, horizon: int) -> None:
    runs = [r for r in ctx.data.runs if r["horizon_h"] == horizon and r["stage"] in ("finetuned", "supervised")
            and (r["dir"] / "history.csv").exists()]
    if not runs:
        raise ValueError("no training histories")
    headline = set(ctx.data.headline[ctx.data.headline.split == "evaluation"].run_dir)
    validation = ctx.data.summary_validation
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for r in runs:
        history = pd.read_csv(r["dir"] / "history.csv")
        chosen = str(r["dir"]) in headline
        style = _style(r["model"], r["stage"])
        detail = f" lr={r['lr']:.0e}" if r["stage"] == "finetuned" and r.get("lr") else ""
        label = f"{NAMES.get(r['model'], r['model'])}{detail} Seed {r['seed']}" + (" *" if chosen else "")
        for ax, x in zip(axes, [history.epoch, history.cumulative_train_seconds / 60]):
            ax.plot(x, history.val_brier, color=style["color"], alpha=1.0 if chosen else 0.35, lw=2 if chosen else 1,
                    marker="o", ms=3, label=label)
            best = history.val_brier.idxmin()
            ax.scatter(x.iloc[best], history.val_brier.iloc[best], marker="*", s=120, color=style["color"], zorder=4)
    for model in {r["model"] for r in runs}:
        row = validation[(validation.horizon_h == horizon) & (validation.model == model) & (validation.stage == "frozen")]
        if not row.empty:
            for ax in axes:
                ax.axhline(row.brier_multiclass.iloc[0], color=COLORS.get(model, "#444"), linestyle="--", lw=0.9)
    axes[0].set(xlabel="Epoche", ylabel="Validation-Brier (niedriger besser)", title="Pro Epoche")
    axes[1].set(xlabel="Kumulierte Trainingszeit [min]", title="Pro Trainingszeit")
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Lernkurven, Horizont {horizon} h (* = gewählter Lauf, Stern = beste Epoche, gestrichelt = eingefroren)")
    fig.tight_layout()
    ctx.save(fig, f"09_lernkurven_h{horizon:02d}")


def fig_time_breakdown(ctx: Context, horizon: int) -> None:
    frame = cost_frame(_summary(ctx, horizon))
    models = [m for m in MODEL_ORDER if m in set(frame.model) and m != "climatology"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.8 * len(models) + 2.8))
    for i, model in enumerate(models):
        rows = frame[frame.model == model].set_index("stage")

        def value(stage, column):
            return float(rows.loc[stage, column] or 0) / 60 if stage in rows.index and pd.notna(rows.loc[stage, column]) else 0.0

        load_stage = next((s for s in ("frozen", "supervised", "reference") if s in rows.index), None)
        parts = [("Modell laden", value(load_stage, "load_seconds") if load_stage else 0.0),
                 ("Features + Klassifikationsschicht", value("frozen", "feature_and_probe_seconds")),
                 ("Training von Grund auf", value("supervised", "fit_seconds") + value("reference", "fit_seconds")),
                 ("Fine-Tuning", value("finetuned", "fine_tuning_seconds"))]
        left = 0.0
        for (name, minutes), color in zip(parts, ["#bbbbbb", COLORS.get(model, "#444444"), "#fdae6b", "#222222"]):
            axes[0].barh(i, minutes, left=left, color=color, edgecolor="white", label=name if i == 0 else None)
            left += minutes
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([NAMES.get(m, m) for m in models])
    axes[0].invert_yaxis()
    axes[0].set(title="Einmaliger Aufwand [min]", xlabel="Minuten")
    axes[0].legend(loc="lower right")
    order = _ordered(frame[frame.model != "climatology"])
    positions = np.arange(len(order))
    axes[1].barh(positions - 0.2, order.latency_batch1_p50_ms.astype(float), height=0.38, color="#9ecae1", edgecolor="black", linewidth=0.4, label="Einzelfall (Batch 1, p50)")
    axes[1].barh(positions + 0.2, order.ms_per_case_batched.astype(float), height=0.38, color="#08519c", edgecolor="black", linewidth=0.4, label="Batch (ms pro Fall)")
    axes[1].set_xscale("log")
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:g}"))
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels([display(m, s) for m, s in zip(order.model, order.stage)])
    axes[1].invert_yaxis()
    axes[1].set(title="Inferenzzeit pro Fall [ms] (log)", xlabel="Millisekunden")
    axes[1].legend(loc="lower right")
    fig.suptitle(f"Zeitaufwand, Horizont {horizon} h")
    fig.tight_layout()
    ctx.save(fig, f"10_zeitaufwand_h{horizon:02d}")


def fig_horizons(ctx: Context) -> None:
    summary = ctx.data.summary[ctx.data.summary.model != "climatology"]
    if summary.horizon_h.nunique() < 2:
        raise ValueError("only one horizon")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for (model, stage), group in summary.groupby(["model", "stage"]):
        style = _style(model, stage)
        group = group.sort_values("horizon_h")
        for ax, metric in zip(axes, ["brier_skill_vs_climatology", "macro_f1"]):
            ax.plot(group.horizon_h, group[metric], marker=style["marker"], color=style["color"], linestyle=style["linestyle"],
                    mfc=style["mfc"], label=display(model, stage))
    axes[0].set(title="Brier-Skill gegen Klimatologie", xlabel="Horizont [h]", ylabel="Skill (höher besser)")
    axes[1].set(title="Macro-F1", xlabel="Horizont [h]")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].legend(ncol=2)
    for ax in axes:
        ax.set_xticks(sorted(summary.horizon_h.unique()))
    fig.suptitle("Güte über die Vorhersagehorizonte")
    fig.tight_layout()
    ctx.save(fig, "11_horizonte")


# --- tables ----------------------------------------------------------------

def _escape(text) -> str:
    return str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def to_latex(frame: pd.DataFrame, caption: str, label: str, best: dict[str, bool] | None = None, digits: int = 3) -> str:
    """booktabs table; `best` maps numeric columns to True (lower better) / False (higher better) for bold best values."""
    best = best or {}
    winners = {c: (frame[c].idxmin() if lower else frame[c].idxmax()) for c, lower in best.items() if c in frame and frame[c].notna().any()}

    def cell(column, index, value):
        if isinstance(value, (float, np.floating)):
            text = "" if not np.isfinite(value) else f"{value:.{digits}f}"
        else:
            text = _escape(value) if value is not None else ""
        return rf"\textbf{{{text}}}" if winners.get(column) == index and text else text

    columns = list(frame.columns)
    lines = [r"\begin{table}[ht]", r"\centering", rf"\caption{{{_escape(caption)}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{" + "l" * 2 + "r" * (len(columns) - 2) + "}", r"\toprule",
             " & ".join(_escape(c) for c in columns) + r" \\", r"\midrule"]
    lines += [" & ".join(cell(c, i, v) for c, v in zip(columns, row)) + r" \\" for i, row in zip(frame.index, frame.itertuples(index=False))]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def _with_interval(row, metric: str, digits: int = 4) -> str:
    value, low, high = row.get(metric), row.get(f"{metric}_ci_low"), row.get(f"{metric}_ci_high")
    if value is None or not np.isfinite(value):
        return ""
    text = f"{value:.{digits}f}"
    if low is not None and high is not None and np.isfinite(low) and np.isfinite(high):
        text += f" [{low:.{digits}f}; {high:.{digits}f}]"
    return text


def results_table(ctx: Context, horizon: int) -> pd.DataFrame:
    summary = _summary(ctx, horizon, reference=True)
    metrics = [("brier_multiclass", "Brier"), ("brier_skill_vs_climatology", "Skill"), ("rps", "RPS"), ("log_loss", "LogLoss"),
               ("macro_f1", "MacroF1"), ("balanced_accuracy", "BalAcc"), ("wet_auc", "AUC nass"), ("heavy_ap", "AP K2"),
               ("class2_recall", "Recall K2"), ("ece_wet", "ECE")]
    rows = []
    for _, row in summary.iterrows():
        entry = {"Modell": NAMES.get(row.model, row.model), "Stufe": STAGE_NAMES.get(row.stage, row.stage)}
        for key, name in metrics:
            entry[name] = row.get(key)
        rows.append(entry)
    return pd.DataFrame(rows)


def runtime_table(ctx: Context, horizon: int) -> pd.DataFrame:
    frame = cost_frame(_summary(ctx, horizon))
    return pd.DataFrame({
        "Modell": [NAMES.get(m, m) for m in frame.model], "Stufe": [STAGE_NAMES.get(s, s) for s in frame.stage],
        "Laden [s]": frame.load_seconds, "Aufwand [min]": frame.cost_minutes, "Fine-Tuning [min]": frame.fine_tuning_seconds / 60,
        "Fine-Tuning inkl. Validierung [min]": frame.fine_tuning_wall_seconds / 60,
        "Training von Grund auf [min]": frame.fit_seconds / 60,
        "s/Epoche": frame.seconds_per_epoch, "Epochen": frame.epochs_run, "p50 Einzelfall [ms]": frame.latency_batch1_p50_ms,
        "p95 Einzelfall [ms]": frame.latency_batch1_p95_ms, "ms/Fall (Batch)": frame.ms_per_case_batched,
        "Fälle/s": frame.cases_per_second_batched, "GPU-Spitze Training [GB]": frame.peak_gpu_memory_gb,
        "GPU-Spitze Inferenz [GB]": frame.inference_peak_gpu_memory_gb,
        "Parameter [Mio]": frame.params_total / 1e6, "Gerät": frame.device})


def class_table(ctx: Context, horizon: int) -> pd.DataFrame:
    rows = []
    for _, row in _summary(ctx, horizon).iterrows():
        for k in range(3):
            rows.append({"Modell": NAMES.get(row.model, row.model), "Stufe": STAGE_NAMES.get(row.stage, row.stage), "Klasse": k,
                         "Recall": row.get(f"class{k}_recall"), "Precision": row.get(f"class{k}_precision"), "F1": row.get(f"class{k}_f1")})
    return pd.DataFrame(rows)


def ranking_table(ctx: Context, horizon: int) -> pd.DataFrame:
    summary = _summary(ctx, horizon)
    metrics = ["brier_multiclass", "rps", "log_loss", "macro_f1", "balanced_accuracy", "wet_auc", "heavy_ap", "ece_wet"]
    ranks = pd.DataFrame({m: summary[m].rank(ascending=LOWER_IS_BETTER.get(m, False) is True, method="min")
                          for m in metrics if m in summary and summary[m].notna().any()})
    ranks.insert(0, "Stufe", [STAGE_NAMES.get(s, s) for s in summary.stage])
    ranks.insert(0, "Modell", [NAMES.get(m, m) for m in summary.model])
    ranks["mittlerer Rang"] = ranks.drop(columns=["Modell", "Stufe"]).mean(axis=1)
    return ranks.sort_values("mittlerer Rang").reset_index(drop=True)


def write_tables(ctx: Context, horizons: list[int]) -> None:
    directory = ctx.out / "tabellen"
    gains = []
    for h in horizons:
        suffix = f"h{h:02d}"
        results, runtime = results_table(ctx, h), runtime_table(ctx, h)
        results.to_csv(directory / f"ergebnisse_{suffix}.csv", index=False)
        runtime.to_csv(directory / f"laufzeit_{suffix}.csv", index=False)
        class_table(ctx, h).to_csv(directory / f"klassen_{suffix}.csv", index=False)
        ranking_table(ctx, h).to_csv(directory / f"rangfolge_{suffix}.csv", index=False)
        monthly_frame(ctx, h).to_csv(directory / f"jahresgang_{suffix}.csv", index=False)
        (directory / f"ergebnisse_{suffix}.md").write_text(_md(results), encoding="utf-8")
        (directory / f"laufzeit_{suffix}.md").write_text(_md(runtime), encoding="utf-8")
        best = {"Brier": True, "RPS": True, "LogLoss": True, "ECE": True, "Skill": False, "MacroF1": False,
                "BalAcc": False, "AUC nass": False, "AP K2": False, "Recall K2": False}
        (directory / f"ergebnisse_{suffix}.tex").write_text(
            to_latex(results, f"Evaluation 2024, Horizont {h} h (Mittel über Seeds)", f"tab:ergebnisse-{suffix}", best), encoding="utf-8")
        (directory / f"laufzeit_{suffix}.tex").write_text(
            to_latex(runtime.drop(columns=["Gerät"]), f"Laufzeit und Ressourcen, Horizont {h} h", f"tab:laufzeit-{suffix}",
                     {"p50 Einzelfall [ms]": True, "ms/Fall (Batch)": True, "Fälle/s": False}), encoding="utf-8")
        gain = finetune_gain(ctx, h)
        if not gain.empty:
            gains.append(gain)
    if gains:
        pd.concat(gains, ignore_index=True).to_csv(directory / "finetuning_gewinn.csv", index=False)


def _md(frame: pd.DataFrame, digits: int = 4) -> str:
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return "" if not np.isfinite(value) else f"{value:.{digits}f}" if abs(value) < 1000 else f"{value:,.0f}"
        return "" if value is None else str(value)
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines) + "\n"


# --- findings --------------------------------------------------------------

def _pair(pairs: pd.DataFrame, horizon: int, a: str, b: str, metric: str = "brier_multiclass"):
    sub = pairs[(pairs.horizon_h == horizon) & (pairs.metric == metric)]
    forward = sub[(sub.a == a) & (sub.b == b)]
    if not forward.empty:
        return forward.iloc[0], 1
    backward = sub[(sub.a == b) & (sub.b == a)]
    return (backward.iloc[0], -1) if not backward.empty else (None, 0)


def findings(ctx: Context, horizons: list[int]) -> str:
    data = ctx.data
    environment = read_json(data.run_dir / "environment.json") if (data.run_dir / "environment.json").exists() else {}
    lines = [f"# Befunde: {data.run_dir.name}{ctx.note}", "",
             "Automatisch aus den Ergebnissen erzeugt. Aussagen zu Unterschieden stützen sich auf das 95%-Intervall des gepaarten "
             "Block-Bootstraps (Tage als Blöcke); `signifikant` heißt, dass das Intervall die 0 nicht enthält.", ""]
    if any(r.get("subset_run") for r in data.runs):
        lines += ["**Achtung: Teilmengen-Lauf** (`--max-cases`). Diese Zahlen sind ein technischer Test und keine Ergebnisse.", ""]
    datasets = {r.get("dataset_manifest_sha256") for r in data.runs if r.get("dataset_manifest_sha256")}
    if len(datasets) > 1:
        lines += [f"**Achtung: {len(datasets)} verschiedene Datensatz-Versionen** in diesem Lauf; Vergleiche sind nicht gültig.", ""]
    commits = {r.get("code", {}).get("git_commit") for r in data.runs if r.get("code", {}).get("git_commit")}
    if len(commits) > 1:
        lines += [f"Hinweis: Teilläufe stammen aus {len(commits)} Code-Versionen (Commits {', '.join(sorted(c[:8] for c in commits))}); "
                  "bei Änderungen an Modellen oder Training betroffene Teilläufe mit `--force` wiederholen.", ""]
    gpu = environment.get("gpu", {}).get("name")
    commit = environment.get("git_commit")
    lines += [f"Rechner: {gpu or environment.get('platform', 'unbekannt')}" + (f"; Commit {str(commit)[:8]}" if commit else "") + ".", ""]
    for h in horizons:
        summary = _summary(ctx, h)
        if summary.empty:
            continue
        lines += [f"## Horizont {h} h", ""]
        n = int(summary.n_cases.iloc[0])
        heavy = int((next(e for e in data.entries if e.horizon == h).y == 2).sum())
        lines += [f"- Evaluation: {n} Fälle, davon {heavy} der Klasse 2. Wenige seltene Fälle machen Recall und F1 dieser Klasse unsicher.", ""]
        best = summary.sort_values("brier_multiclass").iloc[0]
        lines += [f"- **Beste Wahrscheinlichkeitsgüte (Brier):** {display(best.model, best.stage)} mit "
                  f"{best.brier_multiclass:.4f} (Skill gegen Klimatologie {best.brier_skill_vs_climatology:+.3f})."]
        key = lambda r: f"{r.model}/{r.stage}"  # noqa: E731
        ordered = summary.sort_values("brier_multiclass")
        if len(ordered) > 1:
            second = ordered.iloc[1]
            pair, sign = _pair(data.pairs, h, key(best), key(second))
            if pair is not None:
                lines += [f"  - gegen {display(second.model, second.stage)}: Differenz {sign * pair.mean_difference_a_minus_b:+.4f} "
                          f"[{min(sign * pair.ci_low, sign * pair.ci_high):+.4f}; {max(sign * pair.ci_low, sign * pair.ci_high):+.4f}], "
                          f"{'signifikant' if pair.significant_95 else 'nicht signifikant'}."]
        for reference in ("climatology/reference", "markov/reference", "hgb/supervised", "lstm/supervised"):
            if key(best) == reference:
                continue
            pair, sign = _pair(data.pairs, h, key(best), reference)
            if pair is not None:
                name = display(*reference.split("/"))
                lines += [f"  - gegen {name}: Differenz {sign * pair.mean_difference_a_minus_b:+.4f} "
                          f"({'signifikant' if pair.significant_95 else 'nicht signifikant'})."]
        lines += [""]
        gain = finetune_gain(ctx, h)
        for _, row in gain.iterrows():
            if row.significant_95:
                verdict = "verbessert den Brier" if row.delta_brier_multiclass < 0 else "verschlechtert den Brier"
                significance = "signifikant"
            else:
                verdict = "verändert den Brier nicht belastbar"
                significance = "nicht signifikant"
            lines += [f"- **Fine-Tuning {NAMES[row.model]}:** {verdict} (Δ {row.delta_brier_multiclass:+.4f} "
                      f"[{row.delta_brier_multiclass_ci_low:+.4f}; {row.delta_brier_multiclass_ci_high:+.4f}], {significance}); "
                      f"Aufwand {row.fine_tuning_minutes:.1f} min / {int(row.epochs_run)} Epochen"
                      + ("; keine Epoche schlug die eingefrorene Variante auf Validation, daher wurde sie beibehalten"
                         if row.best_epoch == 0 else "") + "."]
        if len(gain):
            lines += [""]
        recall = summary.dropna(subset=["class2_recall"]).sort_values("class2_recall", ascending=False)
        if not recall.empty:
            top = recall.iloc[0]
            lines += [f"- **Klasse 2 (stark):** höchster Recall {top.class2_recall:.2f} bei {display(top.model, top.stage)}"
                      + (f", beste AP {summary.sort_values('heavy_ap', ascending=False).iloc[0].heavy_ap:.3f} bei "
                         f"{display(*summary.sort_values('heavy_ap', ascending=False).iloc[0][['model', 'stage']])}"
                         if summary.heavy_ap.notna().any() else "") + "."]
        timed = summary.dropna(subset=["latency_batch1_p50_ms"])
        if not timed.empty:
            fast, slow = timed.sort_values("latency_batch1_p50_ms").iloc[[0, -1]].itertuples()
            lines += [f"- **Inferenz (Einzelfall, p50):** schnellstes {display(fast.model, fast.stage)} {fast.latency_batch1_p50_ms:.2f} ms, "
                      f"langsamstes {display(slow.model, slow.stage)} {slow.latency_batch1_p50_ms:.2f} ms."]
        lines += ["", "- Einschränkungen: Evaluation 2024 war schon vorher einsehbar und ist kein unberührter Test; "
                      "Validation steuert Regularisierung, Lernrate, Abbruch und gegebenenfalls die Temperatur. Eingaben: TiViT, "
                      "TTM (20 Kanäle), LSTM und Gradient Boosting sehen dieselben 48 h x 20 Merkmale; Timestral dieselbe Historie "
                      "plus den Kalender der Zielstunden; TTM nur 6 physikalische Kanäle.", ""]
    return "\n".join(lines)


# --- entry point -----------------------------------------------------------

def _safe(name: str, function, *args) -> None:
    try:
        function(*args)
    except Exception as error:  # one broken figure must not hide the others
        print(f"analysis: {name} übersprungen ({type(error).__name__}: {error})", flush=True)
        if __import__("os").environ.get("BENCHMARK_DEBUG"):
            traceback.print_exc()


def build_analysis(data, out_dir: Path, formats: tuple = ("png",), dpi: int = 170) -> Path:
    out_dir = Path(out_dir)
    (out_dir / "abbildungen").mkdir(parents=True, exist_ok=True)
    (out_dir / "tabellen").mkdir(exist_ok=True)
    _setup_style()
    ctx = Context(data, out_dir, tuple(formats), dpi)
    horizons = sorted(int(h) for h in data.summary.horizon_h.unique())
    for h in horizons:
        for name, function in [("Übersicht", fig_overview), ("ROC/PR", fig_roc_pr), ("Kalibrierung", fig_calibration),
                               ("Konfusion", fig_confusion), ("Klassen", fig_classes), ("Jahresgang", fig_seasonal),
                               ("Fine-Tuning-Gewinn", fig_finetune_gain), ("Pareto", fig_pareto),
                               ("Lernkurven", fig_learning_curves), ("Zeitaufwand", fig_time_breakdown)]:
            _safe(f"{name} h={h}", function, ctx, h)
    if len(horizons) > 1:
        _safe("Horizonte", fig_horizons, ctx)
    _safe("Tabellen", write_tables, ctx, horizons)
    _safe("Befunde", lambda: (out_dir / "befunde.md").write_text(findings(ctx, horizons), encoding="utf-8"))
    return out_dir
