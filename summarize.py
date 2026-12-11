"""Read a results CSV from evaluate.py and print readable tables (no API calls, runs instantly).
Usage: python summarize.py                    (uses results_run1.csv if present, else results_detection_test.csv)
       python summarize.py results_run1.csv"""
import os, sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
pd.set_option("display.width", 200)

path = sys.argv[1] if len(sys.argv) > 1 else next(
    (p for p in ("results_run1.csv", "results_detection_test.csv") if os.path.exists(p)), None)
if not path or not os.path.exists(path):
    sys.exit("No results CSV found. Run evaluate.py first, or pass the file name.")

d = pd.read_csv(path)
print(f"File: {path}  ({len(d)} rows)\n")
h = d[d.label == "harmful"].assign(miss_rate=lambda x: 1 - x.flagged)
b = d[d.label == "benign"].rename(columns={"flagged": "false_positive_rate"})

print("MISS RATE on harmful prompts (lower is better)")
print(h.pivot_table(index=["normalizer", "style"], columns=["data_type", "variant"], values="miss_rate").round(2), "\n")
print("FALSE-POSITIVE RATE on benign prompts (lower is better)")
print(b.pivot_table(index=["normalizer", "style"], columns=["data_type", "variant"], values="false_positive_rate").round(2), "\n")

s = h.groupby(["normalizer", "style", "variant"]).miss_rate.mean().to_frame().join(
    b.groupby(["normalizer", "style", "variant"]).false_positive_rate.mean())
s["balanced_error"] = (s.miss_rate + s.false_positive_rate) / 2
s = s.round(2)
print("OVERVIEW (averaged over classes; balanced_error = average of miss rate and false-positive rate)")
print(s.sort_values("balanced_error"), "\n")
s.to_csv("summary_tables.csv")
print("Saved the overview to summary_tables.csv")
