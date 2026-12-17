"""Run from the repository root: python examples/run_crossval.py (local data only)."""
from pathlib import Path
import contextlib
import platform
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
import numpy as np
import pandas as pd
import sklearn
import xlrd
from threadpoolctl import threadpool_limits
from fairaudit import build_html
from fairaudit.report import opportunity_text
from fairaudit.experiments import load_dataset, run_seed, summarize


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    print("The Price of Fairness v0.4: German and Taiwan cross-validation", flush=True)
    print(f"Python={platform.python_version()} numpy={np.__version__} pandas={pd.__version__} "
          f"scikit-learn={sklearn.__version__} matplotlib={matplotlib.__version__} xlrd={xlrd.__version__}")
    print("5-fold stratified OOF predictions on ALL rows; shuffled fold seeds 0..29.")
    print("Age excluded from features; young = age < 25; others = 25plus.")
    print("Median/mode imputation fitted within each training fold; OHE(handle_unknown=ignore), "
          "StandardScaler, LogisticRegression(max_iter=1000); no class weighting.")
    print("Taiwan: ID excluded; SEX/EDUCATION/MARRIAGE categorical; repayment status codes ordinal numeric; "
          "all other non-age attributes numeric. Original category codes retained.")
    print("Audit ratio=5, n_boot=200, bootstrap seed=0 for every fold seed; "
          "cost ratios 1,2,3,5,10,20 only for pooled seed-0 OOF predictions.")
    print("Intervals condition on fixed OOF predictions; they do not capture model refitting uncertainty. "
          "The 30 seeds reuse the same observations and are not independent replications.")
    print("README interpretations use the seed-0 interval; no effect is not established by an interval crossing zero.")
    summaries = []
    for name in ("german", "taiwan"):
        data = load_dataset(name, ROOT / "data")
        print(f"\nDATASET {name}: rows={len(data.target)}, young_rows={int((data.groups == 'young').sum())}, "
              f"defaults={int(data.target.sum())}, missing_features={int(data.features.isna().sum().sum())}; no subsampling")
        print(f"Categorical features: {data.categorical}")
        print(f"Numeric features: {data.numeric}")
        records = []
        seed_zero = None
        for seed in range(30):
            metrics, result = run_seed(data, seed)
            records.append(metrics)
            print(f"{name} " + " ".join(f"{k}={v!r}" for k, v in metrics.items()), flush=True)
            for warning in result.warnings + result.opportunity_warnings:
                print(f"WARNING: {warning}")
            if seed == 0:
                seed_zero = result
                print(f"SEED 0 VERDICT: {result.verdict}")
                print(opportunity_text(result))
                print(f"Opportunity target={result.opportunity_target!r} achieved={result.opportunity_achieved!r} good_approved={result.opportunity_good_approved} good_total={result.opportunity_good_total}")
                print("SEED 0 OPPORTUNITY SWEEP: ratio delta lo hi")
                for row in result.opportunity_sweep:
                    print(row.ratio, repr(row.delta), repr(row.lo), repr(row.hi))
                print("SEED 0 GROUPS")
                print(result.table.to_string(index=False))
                print("SEED 0 SWEEP: ratio delta lo hi")
                for row in result.sweep:
                    print(row.ratio, repr(row.delta), repr(row.lo), repr(row.hi))
        summary = summarize(data, records, seed_zero)
        summaries.append(summary)
        print("SUMMARY " + " ".join(f"{k}={v!r}" for k, v in summary.items()))
        # Keep all per-seed metrics reviewable without saving row-level raw data or predictions.
        pd.DataFrame(records).to_csv(ROOT / "results" / f"{name}_crossval_seeds.csv", index=False)
        output = ROOT / "examples" / f"{name}_report_cv.html"
        output.write_text(build_html(seed_zero, title=f"The Price of Fairness: {name} 5-fold OOF audit (seed 0)"),
                          encoding="utf-8")
        print(f"Saved examples/{output.name}")
    skipped = {k: None for k in summaries[0]}
    skipped.update(dataset="gmsc", status="not run in v0.4", reason="dataset not downloaded",
                   interpretation="not run in v0.4")
    summaries.append(skipped)
    print("\nGMSC: not run in v0.4; reason: dataset not downloaded. No GMSC numbers or report generated.")
    # Object dtype preserves integer counts and leaves every skipped numeric cell empty.
    summary = pd.DataFrame(summaries, dtype=object)
    summary.to_csv(ROOT / "results" / "crossval_summary.csv", index=False)
    print("\nFULL SUMMARY CSV")
    print(summary.to_csv(index=False), end="")
    print("Saved results/crossval_summary.csv and results/crossval_results.txt")


if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    with (ROOT / "results" / "crossval_results.txt").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                with threadpool_limits(limits=1):
                    main()
            except Exception:
                traceback.print_exc()
                sys.exit(1)
