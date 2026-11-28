"""Compute explanations for the trained benchmark models of a run (prepared for the XAI phase).

    python run_xai.py --tag final --device cuda                    # all models of the run, default methods
    python run_xai.py --tag final --models tivit lstm hgb --horizons 3 --cases-per-class 20
    python run_xai.py --run-dir outputs/benchmark/final --stages report   # only rebuild figures/tables

All models are explained on the same 48 h x 20 feature grid (see benchmark/xai.py). Fine-tuned models need their
checkpoints, so run this where the benchmark ran (cluster); frozen models, LSTM and gradient boosting also work
locally after `analyze_results.py --archive ...` if the pretrained weights are available.
Output: <run>/xai/hXX/<model>__<stage>/ (explanations.npz, permutation.csv, run.json) and <run>/xai/abbildungen, tabellen.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from benchmark.common import pack_results, read_json, resolve_device, utc_now, write_json
from benchmark_timing import clock

ROOT = Path(__file__).resolve().parent
METHODS = ("ig", "occlusion", "permutation", "shap")
STAGE_CHOICES = ("frozen", "finetuned", "supervised")


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--tag")
    where.add_argument("--run-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/benchmark")
    parser.add_argument("--models", nargs="+", help="default: every explainable model found in the run")
    parser.add_argument("--model-stages", nargs="+", choices=STAGE_CHOICES, default=list(STAGE_CHOICES))
    parser.add_argument("--stages", nargs="+", choices=["compute", "report", "pack"], default=["compute", "report", "pack"])
    parser.add_argument("--horizons", nargs="+", type=int, help="default: all horizons of the run")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--targets", nargs="+", choices=["wet", "class2", "class1", "class0"], default=["wet", "class2"])
    parser.add_argument("--cases-per-class", type=int, default=40, help="evaluation cases per class for local explanations")
    parser.add_argument("--ig-steps", type=int, default=32)
    parser.add_argument("--ig-references", type=int, default=8, help="training inputs used as IG references")
    parser.add_argument("--window", type=int, default=6, help="occlusion window and SHAP time block in hours")
    parser.add_argument("--shap-samples", type=int, default=256, help="Kernel SHAP coalitions per case (feature level)")
    parser.add_argument("--perm-cases", type=int, default=1000)
    parser.add_argument("--perm-repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def discover(run_dir: Path, horizon: int) -> list[tuple[str, str]]:
    found = []
    for model_dir in sorted((run_dir / f"h{horizon:02d}").iterdir()):
        name = model_dir.name
        if name in ("markov", "saisonal"):
            continue
        if (model_dir / "frozen" / "probe.npz").exists():
            found.append((name, "frozen"))
        if any(model_dir.glob("finetuned/*/checkpoint.safetensors")):
            found.append((name, "finetuned"))
        if (model_dir / "supervised").exists():
            found.append((name, "supervised"))
    return found


def explain(model, splits, columns, args, out: Path) -> None:
    from benchmark.xai import (ig_complete, integrated_gradients, kernel_shap, mean_baseline, occlusion,
                               permutation_importance, reference_inputs, select_cases)
    evaluation = splits["evaluation"]
    idx = select_cases(evaluation, args.cases_per_class)
    x = evaluation.x[idx]
    baseline = mean_baseline(splits["train"])
    references = reference_inputs(splits["train"], args.ig_references)
    timings, sanity = {}, {}
    begin = clock()
    probs = model.predict(x, idx, args.batch_size)
    timings["predict"] = clock() - begin
    arrays = {"case_ids": evaluation.case_ids[idx],
              "issue_time": evaluation.cases.issue_time.iloc[idx].astype(str).to_numpy(dtype=str),
              "idx": idx, "x": x, "y": evaluation.y[idx], "probs": probs, "baseline": baseline, "ig_references": references,
              "rain_mm": evaluation.target[idx], "columns": np.array(columns), "window": np.array(args.window)}
    for target in args.targets:
        if "ig" in args.methods and model.differentiable:
            begin = clock()
            attribution, error = integrated_gradients(model, x, idx, references, target, args.ig_steps, args.batch_size)
            timings[f"ig_{target}"] = clock() - begin
            arrays[f"ig_{target}"], arrays[f"ig_error_{target}"] = attribution, error
            total = np.abs(attribution.sum(axis=(1, 2)) - error)
            sanity[f"ig_{target}"] = {"mean_abs_completeness_error": float(np.abs(error).mean()),
                                      "mean_abs_output_difference": float(total.mean()),
                                      "complete": ig_complete(error, total)}
            if not sanity[f"ig_{target}"]["complete"]:
                print(f"  warning: IG for {model.key}/{target} fails the completeness check (error "
                      f"{np.abs(error).mean():.4f} vs output change {total.mean():.4f}); the report uses occlusion",
                      flush=True)
        if "occlusion" in args.methods:
            begin = clock()
            arrays[f"occlusion_{target}"] = occlusion(model, x, idx, baseline, target, args.window, args.batch_size)
            timings[f"occlusion_{target}"] = clock() - begin
    if "shap" in args.methods:
        for level in ("features", "events"):
            begin = clock()
            result = kernel_shap(model, x, idx, baseline, args.targets, level, args.window, args.shap_samples,
                                 args.batch_size)
            timings[f"shap_{level}"] = clock() - begin
            for target, values in result.items():
                arrays[f"shap_{level}_{target}"] = values["values"]
                arrays[f"shap_base_{target}"] = values["base"]
    np.savez_compressed(out / "explanations.npz", **arrays)
    if "permutation" in args.methods:
        perm_idx = np.linspace(0, len(evaluation) - 1, min(args.perm_cases, len(evaluation))).round().astype(int)
        begin = clock()
        permutation_importance(model, evaluation, perm_idx, columns, args.perm_repeats, batch_size=args.batch_size).to_csv(
            out / "permutation.csv", index=False)
        timings["permutation"] = clock() - begin
    write_json(out / "run.json", {
        "status": "complete", "model": model.name, "stage": model.stage, "label": model.label, "horizon_h": model.horizon,
        "differentiable": model.differentiable, "source": model.source, "device": model.device, "finished_utc": utc_now(),
        "methods": args.methods, "targets": args.targets, "cases": len(idx), "cases_per_class": args.cases_per_class,
        "ig_steps": args.ig_steps, "ig_references": len(references), "occlusion_window_h": args.window,
        "shap_samples": args.shap_samples,
        "permutation_cases": args.perm_cases, "permutation_repeats": args.perm_repeats, "seconds": timings, "sanity": sanity,
        "baselines": {"ig": f"{len(references)} training inputs evenly spread over the training period (averaged)",
                      "occlusion": "training mean of every feature, constant over time",
                      "shap": "absent players take the occlusion baseline"},
        "input_space": "48 h x 20 scaled shared features; Timestral/TTM inputs rebuilt from them"})


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = args.run_dir or args.out_dir / args.tag
    if not run_dir.is_dir():
        print(f"run directory not found: {run_dir}", file=sys.stderr)
        return 2
    failures = []
    if "compute" in args.stages:
        from benchmark.data import load_all_splits
        from benchmark.xai import FeatureCodec, load_explainable
        from classification_data import load_classification_bundle
        config = read_json(run_dir / "config.json")
        data_dir = Path(config.get("data_dir", ROOT / "data/processed/precipitation_classification_v1"))
        if not (data_dir / "manifest.json").exists():
            data_dir = ROOT / "data/processed/precipitation_classification_v1"
        bundle = load_classification_bundle(data_dir)
        codec = FeatureCodec.from_dataset(data_dir)
        device = resolve_device(args.device)
        horizons = args.horizons or sorted(int(p.name[1:]) for p in run_dir.glob("h[0-9][0-9]"))
        for horizon in horizons:
            splits = load_all_splits(bundle, horizon, config.get("max_cases"))
            targets = [(m, s) for m, s in discover(run_dir, horizon)
                       if s in args.model_stages and (not args.models or m in args.models)]
            log(f"horizon {horizon} h: {len(targets)} models to explain")
            for name, stage in targets:
                out = run_dir / "xai" / f"h{horizon:02d}" / f"{name}__{stage}"
                if not args.force and (out / "run.json").exists():
                    log(f"  {name}/{stage}: already explained; skipped")
                    continue
                try:
                    out.mkdir(parents=True, exist_ok=True)
                    model = load_explainable(run_dir, name, stage, splits, codec, device)
                    methods = [m for m in args.methods if m != "ig" or model.differentiable]
                    log(f"  {name}/{stage}: explaining ({', '.join(methods)})")
                    begin = clock()
                    explain(model, splits, codec.columns, args, out)
                    log(f"  {name}/{stage}: done in {clock() - begin:.0f}s")
                except Exception as error:  # e.g. fine-tuned weights not present on this machine
                    failures.append(f"{name}/{stage}@h{horizon}")
                    log(f"  {name}/{stage}: FAILED {type(error).__name__}: {error}")
                    traceback.print_exc()
                finally:
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
    if "report" in args.stages:
        from benchmark.xai_report import build_xai_report
        build_xai_report(run_dir)
    if "pack" in args.stages:
        log(f"results archive (no weights): {pack_results(run_dir)}")
    if failures:
        log(f"failed: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
