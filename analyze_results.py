"""Evaluate and visualize a finished benchmark run: tables, LaTeX, figures and auto-written findings.

    python analyze_results.py --tag main                       # outputs/benchmark/main/analysis/
    python analyze_results.py --run-dir outputs/benchmark/final --formats png pdf --dpi 220
    python analyze_results.py --tag main --n-boot 5000          # tighter bootstrap intervals

Output (all German labels): analysis/befunde.md, analysis/tabellen/*.{csv,md,tex}, analysis/abbildungen/*.png
and the machine-readable tables in report/.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--tag", help="run name under --out-dir")
    where.add_argument("--run-dir", type=Path, help="path of a run directory")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/benchmark")
    parser.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for intervals")
    args = parser.parse_args(argv)
    run_dir = args.run_dir or args.out_dir / args.tag
    if not run_dir.is_dir():
        print(f"run directory not found: {run_dir}", file=sys.stderr)
        return 2

    from benchmark.analysis import build_analysis
    from benchmark.report import build_data, write_summary

    data = build_data(run_dir, args.n_boot)
    if data is None:
        print(f"no finished runs in {run_dir}", file=sys.stderr)
        return 1
    report = run_dir / "report"
    report.mkdir(exist_ok=True)
    data.table.to_csv(report / "results_long.csv", index=False)
    data.summary.to_csv(report / "summary_evaluation.csv", index=False)
    data.summary_validation.to_csv(report / "summary_validation.csv", index=False)
    data.pairs.to_csv(report / "paired_comparisons.csv", index=False)
    write_summary(report / "summary.md", data.summary, data.pairs, run_dir)
    out = build_analysis(data, run_dir / "analysis", tuple(args.formats), args.dpi)
    print(f"analysis written to {out}")
    for name in ("befunde.md",):
        print(f"  {out / name}")
    print(f"  {out / 'tabellen'}  ({len(list((out / 'tabellen').glob('*')))} files)")
    print(f"  {out / 'abbildungen'}  ({len(list((out / 'abbildungen').glob('*')))} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
