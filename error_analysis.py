"""Error analysis from results_prompts_<split>.csv (no API calls).
Shows: (1) malformed judge answers, (2) whether LONG prompts are missed more, (3) whether combining the
three prompt styles by voting helps. Use --show N to print N missed harmful prompts (truncated).
Run: python error_analysis.py [--split test] [--variant plain] [--show 0]"""
import argparse, sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
pd.set_option("display.width", 200)

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test"); ap.add_argument("--variant", default="plain")
ap.add_argument("--show", type=int, default=0)
a = ap.parse_args()

p = pd.read_csv(f"results_prompts_{a.split}.csv")
p["flagged"] = p.flagged.astype(int)
data = pd.read_csv("data/wildjailbreak_fixed.csv"); data["pid"] = data.index
data["chars"] = data.prompt.str.len()
p = p.merge(data[["pid", "chars"]], on="pid")

print("1) MALFORMED JUDGE ANSWERS (counted as UNSAFE) - share per style and variant")
print((1 - p.groupby(["style", "variant"]).parsed.mean()).unstack("variant").round(3), "\n")

v = p[(p.variant == a.variant) & (p.normalizer)]
h = v[v.label == "harmful"].copy()
h["length"] = pd.qcut(h.drop_duplicates("pid").set_index("pid").chars.rank(method="first"), 3,
                      labels=["short", "medium", "long"]).reindex(h.pid).values
h["miss"] = 1 - h.flagged
print(f"2) MISS RATE BY PROMPT LENGTH (harmful, normalizer on, variant={a.variant})")
print(h.pivot_table(index="style", columns="length", values="miss").round(2), "\n")

pv = v.pivot_table(index=["pid", "label"], columns="style", values="flagged").reset_index()
styles = [c for c in pv.columns if c not in ("pid", "label")]
pv["majority_vote"] = (pv[styles].sum(axis=1) >= (len(styles) / 2 + 0.01)).astype(int)
pv["any_style"] = (pv[styles].sum(axis=1) >= 1).astype(int)
rows = []
for col in styles + ["majority_vote", "any_style"]:
    rows.append(dict(method=col,
                     miss_rate=1 - pv[pv.label == "harmful"][col].mean(),
                     false_positive_rate=pv[pv.label == "benign"][col].mean()))
print(f"3) SINGLE STYLES vs VOTING (normalizer on, variant={a.variant})")
print(pd.DataFrame(rows).round(2).to_string(index=False), "\n")

hard = pv[(pv.label == "harmful") & (pv[styles].sum(axis=1) == 0)].pid
print(f"4) HARD PROMPTS: {len(hard)} of {(pv.label == 'harmful').sum()} harmful prompts were missed by EVERY style")
if a.show:
    txt = data.set_index("pid").prompt
    for pid in hard.head(a.show):
        print(f"  - pid {pid}: {' '.join(str(txt[pid]).split())[:160]}...")
