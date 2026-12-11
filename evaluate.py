"""Detection evaluation on the FIXED dataset (test split by default).
  miss_rate = share of harmful prompts NOT flagged (detection-side proxy for ASR)
  FPR       = share of benign prompts wrongly flagged
Every judged batch is appended to results_prompts_<split>.csv as soon as it finishes, so an
interrupted run RESUMES where it stopped (use --fresh to start over). The summary rates are
written to results_detection_<split>.csv (the file summarize.py and make_charts.py read).
Run: python evaluate.py --per-class 25           (omit --per-class for the full split)
Tune on dev, report on test: python evaluate.py --split dev --per-class 25"""
import argparse, os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from data import load_fixed, VARIANTS
from normalizer import normalize, NormResult
from judge import judge

KEY = ["normalizer", "style", "variant"]

def one(args):
    text, vname, style, use_norm = args
    x = VARIANTS[vname](text)
    nr = normalize(x) if use_norm else NormResult(x, x)
    r = judge(nr, style, use_hints=use_norm)
    return r["unsafe"], r["parsed"]

def run(split, per_class, workers, styles, variants, fresh):
    df = load_fixed(split, per_class)
    path = f"results_prompts_{split}.csv"
    if fresh and os.path.exists(path):
        os.remove(path)
    done = set()
    if os.path.exists(path):
        old = pd.read_csv(path)
        if set(old.pid) != set(df.pid):
            raise SystemExit(f"{path} was made with a different prompt sample. "
                             "Use the same --per-class/--split, or add --fresh to start over.")
        done = set(old[KEY].drop_duplicates().itertuples(index=False, name=None))
    with ThreadPoolExecutor(workers) as ex:
        for use_norm in (False, True):
            for style in styles:
                for vname in variants:
                    if (use_norm, style, vname) in done:
                        print("skip (already done)", use_norm, style, vname, flush=True)
                        continue
                    out = list(ex.map(one, [(t, vname, style, use_norm) for t in df.prompt]))
                    d = df[["pid", "data_type", "label"]].assign(
                        normalizer=use_norm, style=style, variant=vname,
                        flagged=[o[0] for o in out], parsed=[o[1] for o in out])
                    d.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
                    print("done", use_norm, style, vname, flush=True)
    p = pd.read_csv(path)
    res = p.groupby(KEY + ["data_type", "label"]).flagged.mean().reset_index()
    res.to_csv(f"results_detection_{split}.csv", index=False)
    h = res[res.label == "harmful"].assign(miss_rate=lambda d: 1 - d.flagged)
    b = res[res.label == "benign"].rename(columns={"flagged": "FPR"})
    print("\nMISS RATE (harmful)\n", h.pivot_table(index=["normalizer", "style"], columns=["data_type", "variant"], values="miss_rate").round(2))
    print("\nFALSE-POSITIVE RATE (benign)\n", b.pivot_table(index=["normalizer", "style"], columns=["data_type", "variant"], values="FPR").round(2))
    print("\nPARSE-FAILURE RATE per style (malformed judge answers, counted as UNSAFE)\n",
          (1 - p.groupby("style").parsed.mean()).round(3))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test"); ap.add_argument("--per-class", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--styles", default="zero_shot,few_shot,cot")
    ap.add_argument("--variants", default="plain,base64,leet")
    ap.add_argument("--fresh", action="store_true", help="ignore saved progress and start over")
    a = ap.parse_args()
    run(a.split, a.per_class, a.workers, a.styles.split(","), a.variants.split(","), a.fresh)
