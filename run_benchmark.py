"""One-command benchmark: TiViT, Timestral and Tiny Time Mixers (frozen, then fine-tuned) plus reference models.

    python run_benchmark.py --stages check --device cuda           # load every model, one forward/backward pass
    python run_benchmark.py --preset smoke --device cuda           # small subset, whole chain incl. report + zip
    python run_benchmark.py --preset full --device cuda --tag final
    python run_benchmark.py --tag final --stages report pack       # rebuild tables/figures and the results zip

See README ("Schnellstart") for the cluster workflow.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
import torch

from benchmark.common import environment_info, pack_results, read_json, resolve_device, utc_now, write_json
from benchmark.data import load_all_splits
from benchmark.heads import Probe
from benchmark.stages import run_count_baselines, run_finetune, run_frozen, run_hgb_baseline, run_lstm
from benchmark_timing import clock
from classification_data import file_sha256, load_classification_bundle

ROOT = Path(__file__).resolve().parent
TIMESTRAL_SIZES = {"timestral": ("mistralai/Timestral-5M", "Timestral-5M"),
                   "timestral_28m": ("mistralai/Timestral-28M", "Timestral-28M"),
                   "timestral_209m": ("mistralai/Timestral-209M", "Timestral-209M")}
FOUNDATION = ("tivit", *TIMESTRAL_SIZES, "ttm", "ttm_all")  # frozen + fine-tuned
SUPERVISED = ("lstm", "hgb")                                # trained from scratch on the shared features
REFERENCE = ("baselines",)                                  # count tables: Markov chain, seasonal climatology
MODELS = FOUNDATION + SUPERVISED + REFERENCE
STAGES = ("download", "check", "data", "frozen", "finetune", "report", "pack")
CORE = ["tivit", "timestral", "ttm", "ttm_all", "lstm", "hgb", "baselines"]
PRESETS = {
    "smoke": {"models": CORE, "horizons": [3], "max_cases": 120, "ft_epochs": 2, "lstm_epochs": 3,
              "lr_multipliers": [1.0], "seeds": [0], "latency_cases": 16},
    "standard": {"models": CORE, "horizons": [3], "max_cases": None, "ft_epochs": None, "lstm_epochs": 40,
                 "lr_multipliers": [1.0], "seeds": [0], "latency_cases": 256},
    "full": {"models": CORE + ["timestral_209m"], "horizons": [3, 6, 12, 24], "max_cases": None, "ft_epochs": None,
             "lstm_epochs": 40, "lr_multipliers": [0.3, 1.0, 3.0], "seeds": [0, 1, 2], "latency_cases": 256},
}


class Tee:
    """Mirror console output into run.log so a dropped SSH session loses nothing."""

    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, path.open("a", encoding="utf-8", buffering=1)

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):  # libraries probe encoding, fileno, ...
        return getattr(self.stream, name)


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=PRESETS, default="standard")
    parser.add_argument("--models", nargs="+", choices=MODELS, help="default: the preset's models")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=["check", "frozen", "finetune", "report", "pack"])
    parser.add_argument("--horizons", nargs="+", type=int, help="default: the preset's horizons")
    parser.add_argument("--tag", help="run name; reuse it to resume (finished runs are skipped)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32",
                        help="bf16 only affects TiViT; all other models always run in fp32")
    parser.add_argument("--no-tf32", action="store_true", help="exact fp32 matmuls (slower, same results within noise)")
    parser.add_argument("--max-cases", type=int, help="technical subset per split (overrides preset)")
    parser.add_argument("--ft-epochs", type=int, help="maximum fine-tuning epochs (overrides model default)")
    parser.add_argument("--lstm-epochs", type=int, help="maximum LSTM epochs")
    parser.add_argument("--lr-multipliers", type=float, nargs="+", help="fine-tuning LR grid relative to each model's default")
    parser.add_argument("--seeds", type=int, nargs="+", help="seeds for fine-tuning and the LSTM")
    parser.add_argument("--batch-size", type=int, help="override each model's default batch size")
    parser.add_argument("--latency-cases", type=int, help="cases used for the latency benchmark")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/precipitation_classification_v1")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/benchmark")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/foundation_models")
    parser.add_argument("--local-files-only", action="store_true", help="never contact the Hugging Face Hub")
    parser.add_argument("--clip-dir", type=Path, default=ROOT / "models/clip-vit-base-patch32")
    parser.add_argument("--tivit-layer", type=int, default=6)
    parser.add_argument("--timestral-model", help="replaces the 5M checkpoint of 'timestral' (Hub id or local folder)")
    parser.add_argument("--timestral-revision")
    parser.add_argument("--ttm-model", default="ibm-granite/granite-timeseries-ttm-r2")
    parser.add_argument("--ttm-revision", help="default: 52-16-ft-r2.1 (<=16 forecast steps) or 90-30-ft-r2.1")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--no-checkpoints", action="store_true", help="do not save fine-tuned weights")
    parser.add_argument("--keep-all-checkpoints", action="store_true",
                        help="keep weights of every learning rate (default: only the LR selected on validation)")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples in the report")
    parser.add_argument("--force", action="store_true", help="recompute finished runs")
    parser.add_argument("--fail-fast", action="store_true", help="stop at the first failing model")
    args = parser.parse_args(argv)
    args.latency_cases_explicit = args.latency_cases is not None
    preset = PRESETS[args.preset]
    for key in ("models", "horizons", "max_cases", "ft_epochs", "lstm_epochs", "lr_multipliers", "seeds", "latency_cases"):
        if getattr(args, key) is None:
            setattr(args, key, preset[key])
    if args.threads < 1 or any(h < 3 or h % 3 for h in args.horizons):
        parser.error("threads must be positive and horizons multiples of 3")
    args.tag = args.tag or f"{args.preset}_{datetime.now().strftime('%Y%m%d_%H%M')}"
    return args


def ensure_dataset(data_dir: Path) -> None:
    if (data_dir / "manifest.json").exists():
        return
    log("classification dataset missing; building it from the audited sources")
    for script in ("build_precipitation_dataset.py", "build_precipitation_classification_dataset.py"):
        subprocess.run([sys.executable, str(ROOT / script)], check=True, cwd=ROOT)


def download_models(args) -> None:
    """Fetch all weights in advance (e.g. on a login node), so compute jobs can use --local-files-only."""
    from benchmark.adapters import TTM_BRANCHES, snapshot
    for name in args.models:
        if name == "tivit":
            weights = args.clip_dir / "model.safetensors"
            ok = weights.exists() and weights.stat().st_size > 10_000_000
            log(f"  tivit: {'ok' if ok else 'MISSING (git lfs pull, or python scripts/download_clip_checkpoint.py)'} {weights}")
        elif name in TIMESTRAL_SIZES:
            model_id = (args.timestral_model if name == "timestral" and args.timestral_model else TIMESTRAL_SIZES[name][0])
            revision = args.timestral_revision if name == "timestral" else None
            log(f"  {name}: {snapshot(model_id, revision, args.cache_dir, args.local_files_only)}")
        elif name in ("ttm", "ttm_all"):
            revisions = [args.ttm_revision] if args.ttm_revision else [r for _, r in TTM_BRANCHES]
            for revision in revisions:
                log(f"  {name} {revision}: {snapshot(args.ttm_model, revision, args.cache_dir, args.local_files_only)}")


def prune_checkpoints(finetuned_dir: Path) -> None:
    """Delete weights of learning rates that lost on mean validation Brier (the report selects the same LR)."""
    import pandas as pd
    rows = []
    for directory in finetuned_dir.glob("lr*_seed*"):
        if is_done(directory):
            scores = pd.read_csv(directory / "scores.csv").set_index("split")
            rows.append({"dir": directory, "lr": directory.name.split("_seed")[0],
                         "brier": scores.loc["validation", "brier_multiclass"]})
    if len({r["lr"] for r in rows}) < 2:
        return
    frame = pd.DataFrame(rows)
    best = frame.groupby("lr").brier.mean().idxmin()
    freed = 0
    for directory in frame[frame.lr != best].dir:
        checkpoint = directory / "checkpoint.safetensors"
        if checkpoint.exists():
            freed += checkpoint.stat().st_size
            checkpoint.unlink()
    if freed:
        log(f"  kept checkpoints of {best} only; freed {freed / 1e9:.1f} GB")


def build_adapter(name: str, args, device: str, splits):
    from benchmark.adapters import LSTMAdapter, TTMAdapter, TiViTAdapter, TimestralAdapter
    length, n_features = splits["train"].length, splits["train"].x.shape[2]
    if name == "tivit":
        return TiViTAdapter(device, args.precision, model_dir=args.clip_dir, layer=args.tivit_layer)
    if name in TIMESTRAL_SIZES:
        model_id, label = TIMESTRAL_SIZES[name]
        if name == "timestral" and args.timestral_model:
            model_id, label = args.timestral_model, f"Timestral ({Path(args.timestral_model).name})"
        return TimestralAdapter.from_pretrained(device, model_id, args.timestral_revision, args.cache_dir,
                                                args.local_files_only, args.precision, name=name, label=label)
    if name in ("ttm", "ttm_all"):
        channel_set = "physical" if name == "ttm" else "all"
        return TTMAdapter.from_pretrained(device, length, args.ttm_model, args.ttm_revision, args.cache_dir,
                                          args.local_files_only, args.precision, channel_set=channel_set,
                                          n_channels=None if name == "ttm" else n_features)
    if name == "lstm":
        return LSTMAdapter(device, n_features)
    raise ValueError(name)


def is_done(directory: Path) -> bool:
    record = directory / "run.json"
    return record.exists() and read_json(record).get("status") == "complete"


def check_models(args, device: str, bundle) -> list[str]:
    """Load every foundation model, run one real forward and one backward pass; report timings and memory."""
    failures = []
    splits = load_all_splits(bundle, args.horizons[0], max_cases=16)
    log(f"check: {'cuda ' + torch.cuda.get_device_name(0) if device.startswith('cuda') else device}")
    for name in [m for m in args.models if m in FOUNDATION]:
        try:
            begin = clock()
            adapter = build_adapter(name, args, device, splits)
            load_seconds = clock() - begin
            batch = adapter.make_batch(splits["train"], np.arange(8))
            with torch.no_grad():
                z = adapter.encode(batch)
            if not torch.isfinite(z).all():
                raise ValueError("non-finite features")
            adapter.set_trainable(True)
            adapter.train_mode(True)
            adapter.encode(batch).float().pow(2).mean().backward()
            grads = [p.grad for p in adapter.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                raise ValueError("no finite gradients; fine-tuning would fail")
            peak = torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else float("nan")
            counts = adapter.parameter_counts()
            log(f"  OK  {name:15s} load {load_seconds:5.1f}s  features {tuple(z.shape)}  params {counts['total']/1e6:.1f}M  "
                f"peak GPU {peak:.2f} GB  {adapter.metadata.get('revision') or adapter.metadata.get('model')}")
            del adapter, batch, z
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        except Exception as error:  # report every broken model at once instead of the first only
            failures.append(name)
            log(f"  FAIL {name}: {type(error).__name__}: {error}")
            traceback.print_exc()
    return failures


def run_foundation(name, args, device, splits, base: Path, common: dict, registry: Path) -> None:
    horizon = splits["train"].horizon
    begin = clock()
    adapter = build_adapter(name, args, device, splits)
    common = common | {"load_seconds": clock() - begin}
    batch_size = args.batch_size or adapter.default_batch_size
    common["batch_size"] = batch_size
    frozen_dir = base / "frozen"
    if "frozen" in args.stages and (args.force or not is_done(frozen_dir)):
        log(f"[{name}] h={horizon}: frozen stage (batch {batch_size}, {adapter.precision})")
        result = run_frozen(adapter, splits, frozen_dir, batch_size=batch_size, common=common, registry=registry,
                            latency_cases=args.latency_cases)
        metrics = result["record"]["metrics"]["evaluation"]
        log(f"[{name}] frozen done: eval Brier {metrics['brier_multiclass']:.5f}, macro-F1 {metrics['macro_f1']:.3f}")
    if "finetune" in args.stages:
        if not (frozen_dir / "probe.npz").exists():
            raise FileNotFoundError(f"{frozen_dir}/probe.npz missing; run the frozen stage first")
        probe = Probe.load(frozen_dir / "probe.npz")
        defaults = adapter.default_ft
        epochs = args.ft_epochs or defaults["epochs"]
        for multiplier in args.lr_multipliers:
            lr = defaults["lr_backbone"] * multiplier
            for seed in args.seeds:
                directory = base / "finetuned" / f"lr{lr:.0e}_seed{seed}"
                if not args.force and is_done(directory):
                    log(f"[{name}] {directory.name} already complete; skipped")
                    continue
                log(f"[{name}] h={horizon}: fine-tuning lr={lr:g} seed={seed} (max {epochs} epochs)")
                result = run_finetune(adapter, splits, probe, directory, batch_size=batch_size, epochs=epochs,
                                      lr_backbone=lr, head_ratio=defaults["head_ratio"], seed=seed, common=common,
                                      patience=args.patience, registry=registry, latency_cases=args.latency_cases,
                                      save_checkpoint=not args.no_checkpoints)
                metrics, training = result["record"]["metrics"]["evaluation"], result["record"]["training"]
                log(f"[{name}] finetuned: eval Brier {metrics['brier_multiclass']:.5f}, macro-F1 {metrics['macro_f1']:.3f}, "
                    f"{training['fine_tuning_seconds']:.0f}s training, best epoch {training['best_epoch']}")
        if not args.keep_all_checkpoints:
            prune_checkpoints(base / "finetuned")
    del adapter


def run_supervised(name, args, device, splits, base: Path, common: dict, registry: Path, bundle) -> None:
    horizon = splits["train"].horizon
    if name == "hgb":
        if args.force or not is_done(base / "supervised"):
            log(f"[hgb] h={horizon}: gradient boosting on the shared features")
            run_hgb_baseline(splits, base / "supervised", common=common, registry=registry)
    elif name == "baselines":
        if args.force or not all(is_done(base.parent / m / "reference") for m in ("markov", "saisonal")):
            log(f"[baselines] h={horizon}: Markov chain and seasonal climatology")
            run_count_baselines(splits, base.parent, threshold=bundle.config.upper_class_threshold_mm, common=common,
                                registry=registry)
    elif name == "lstm":
        for seed in args.seeds:
            directory = base / "supervised" / f"seed{seed}"
            if not args.force and is_done(directory):
                continue
            adapter = build_adapter("lstm", args, device, splits)
            log(f"[lstm] h={horizon}: training from scratch, seed {seed} (max {args.lstm_epochs} epochs)")
            result = run_lstm(adapter, splits, directory, seed=seed, common=common, epochs=args.lstm_epochs,
                              batch_size=args.batch_size or adapter.default_batch_size, registry=registry,
                              latency_cases=args.latency_cases)
            log(f"[lstm] eval Brier {result['record']['metrics']['evaluation']['brier_multiclass']:.5f}, "
                f"{result['record']['training']['fit_seconds']:.0f}s training")


def main(argv=None) -> int:
    args = parse_args(argv)
    if set(args.stages) <= {"download", "data"}:  # preparation only; no run directory
        if "download" in args.stages:
            log(f"downloading weights for {args.models} into {args.cache_dir}")
            download_models(args)
        if "data" in args.stages:
            ensure_dataset(args.data_dir)
            log(f"dataset ready: {args.data_dir}")
        return 0
    run_dir = args.out_dir / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.__stdout__, run_dir / "run.log")
    sys.stderr = Tee(sys.__stderr__, run_dir / "run.log")
    log(f"run '{args.tag}' -> {run_dir}")
    torch.set_num_threads(args.threads)
    if not args.no_tf32:
        torch.set_float32_matmul_precision("high")
    if set(args.stages) <= {"report", "pack"}:
        return finish(args, run_dir, [])
    device = resolve_device(args.device)
    if device == "cpu" and not args.latency_cases_explicit:
        args.latency_cases = min(args.latency_cases, 24)  # 256 single-case calls would take hours for TiViT on a CPU
    config_path = run_dir / "config.json"
    if config_path.exists() and not args.force:
        previous = read_json(config_path)
        if previous.get("max_cases") != args.max_cases:
            log(f"tag '{args.tag}' was started with max_cases={previous.get('max_cases')}, now {args.max_cases}; "
                "subset and full results must not be mixed. Use a new --tag or --force.")
            return 2
    write_json(run_dir / "environment.json", environment_info())
    write_json(config_path, dict(vars(args)) | {"resolved_device": device, "started_utc": utc_now()})
    ensure_dataset(args.data_dir)
    bundle = load_classification_bundle(args.data_dir)
    fingerprint = file_sha256(args.data_dir / "manifest.json")
    log(f"models {args.models}, horizons {args.horizons}, seeds {args.seeds}, LR x {args.lr_multipliers}")
    free_gb = shutil.disk_usage(run_dir).free / 1e9
    if free_gb < 30:
        log(f"WARNING: only {free_gb:.0f} GB free; fine-tuned checkpoints of large models need several GB each "
            "(use --no-checkpoints if space is short)")
    if "download" in args.stages:
        download_models(args)
    if "check" in args.stages:
        failed = check_models(args, device, bundle)
        if failed:
            log(f"check failed for {failed}; fix these or drop them with --models")
            return 1
    failures: list[str] = []
    if {"frozen", "finetune"} & set(args.stages):
        registry = run_dir / "runs.jsonl"
        for horizon in args.horizons:
            log(f"horizon {horizon} h: building arrays (max_cases={args.max_cases})")
            splits = load_all_splits(bundle, horizon, args.max_cases)
            log("  cases: " + ", ".join(f"{k} {len(v)} {v.class_counts()}" for k, v in splits.items()))
            common = {"tag": args.tag, "preset": args.preset, "max_cases": args.max_cases,
                      "dataset_manifest_sha256": fingerprint, "subset_run": args.max_cases is not None}
            for name in args.models:
                base = run_dir / f"h{horizon:02d}" / name
                try:
                    if name in FOUNDATION:
                        run_foundation(name, args, device, splits, base, common, registry)
                    elif "frozen" in args.stages:
                        run_supervised(name, args, device, splits, base, common, registry, bundle)
                except Exception as error:
                    failures.append(f"{name}@h{horizon}")
                    log(f"[{name}] FAILED: {type(error).__name__}: {error}")
                    traceback.print_exc()
                    with (run_dir / "errors.log").open("a", encoding="utf-8") as stream:
                        stream.write(f"{utc_now()} {name} h={horizon}\n{traceback.format_exc()}\n")
                    if args.fail_fast:
                        return 1
                finally:
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
    return finish(args, run_dir, failures)


def finish(args, run_dir: Path, failures: list[str]) -> int:
    if "report" in args.stages:
        from benchmark.report import build_report
        build_report(run_dir, n_boot=args.n_boot)
    if "pack" in args.stages:
        log(f"results archive (no weights): {pack_results(run_dir)}")
    if failures:
        log(f"finished with failures: {failures}; completed runs are kept and can be resumed with --tag {args.tag}")
        return 1
    log("all requested stages finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
