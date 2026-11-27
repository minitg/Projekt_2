"""Evaluate a finished benchmark run locally: tables, LaTeX, figures and findings (raw and temperature-calibrated).

    python analyze_results.py --archive final_ergebnisse.zip      # zip from the cluster (run_benchmark --stages pack)
    python analyze_results.py --tag final                         # outputs/benchmark/final
    python analyze_results.py --run-dir outputs/benchmark/final --formats png pdf --dpi 220 --n-boot 5000

Output: <run>/analysis/ and <run>/analysis_kalibriert/ (befunde.md, tabellen/, abbildungen/) and <run>/report/.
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
    where.add_argument("--archive", type=Path, help="results zip from the cluster; extracted into --out-dir")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/benchmark")
    parser.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for intervals")
    parser.add_argument("--no-calibration", action="store_true", help="skip the temperature-calibrated variant")
    args = parser.parse_args(argv)

    from benchmark.common import unpack_results
    from benchmark.report import build_report

    if args.archive:
        run_dir = unpack_results(args.archive, args.out_dir)
        print(f"extracted to {run_dir}")
    else:
        run_dir = args.run_dir or args.out_dir / args.tag
    if not run_dir.is_dir():
        print(f"run directory not found: {run_dir}", file=sys.stderr)
        return 2
    build_report(run_dir, n_boot=args.n_boot, formats=tuple(args.formats), dpi=args.dpi,
                 calibration=not args.no_calibration)
    if (run_dir / "xai").is_dir():
        from benchmark.xai_report import build_xai_report
        build_xai_report(run_dir)
    for name in ("analysis", "analysis_kalibriert", "xai"):
        folder = run_dir / name
        if folder.exists():
            if (folder / "befunde.md").exists():
                print(f"  {folder / 'befunde.md'}")
            print(f"  {folder / 'abbildungen'}  ({len(list((folder / 'abbildungen').glob('*')))} files)")
            print(f"  {folder / 'tabellen'}  ({len(list((folder / 'tabellen').glob('*')))} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
