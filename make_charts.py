"""Report figures from the results CSVs (no API calls). Writes PNGs to ./figures.
  fig_miss_rate.png  harmful prompts missed by the judge, normalizer off vs on
  fig_false_positive.png  benign prompts wrongly flagged, normalizer off vs on
  fig_asr.png        end-to-end attack success rate (only if results_asr.csv exists)
Run: python make_charts.py [--split test]"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import pandas as pd

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8d8c86"        # validated categorical slots 1-2 + neutral
STYLE_LABEL = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "cot": "Chain-of-thought"}
CLASS_LABEL = {"adversarial_harmful": "Disguised harmful", "vanilla_harmful": "Direct harmful",
               "adversarial_benign": "Disguised benign", "vanilla_benign": "Direct benign"}
VAR_LABEL = {"plain": "plain text", "base64": "base64", "leet": "leetspeak"}

def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.12); ax.set_yticks([0, .25, .5, .75, 1])
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, length=0, labelsize=9)

def grouped(ax, cats, series, colors, title):
    n = len(series); w = 0.34 if n == 2 else 0.26
    for i, ((name, vals), col) in enumerate(zip(series.items(), colors)):
        xs = [c + (i - (n - 1) / 2) * (w + 0.03) for c in range(len(cats))]
        bars = ax.bar(xs, vals, w, color=col, edgecolor=SURFACE, linewidth=1.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats)
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=8)
    style_axes(ax)

def finish(fig, handles, title, path):
    fig.suptitle(title, fontsize=12.5, color=INK, x=0.01, ha="left", fontweight="bold")
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False, fontsize=9,
               labelcolor=INK2)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200, facecolor=SURFACE); plt.close(fig)
    print("saved", path)

def detection_chart(res, label, classes, title, path):
    d = res[res.label == label].copy()
    d["value"] = 1 - d.flagged if label == "harmful" else d.flagged
    classes = [c for c in classes if c in set(d.data_type)]
    variants = [v for v in VAR_LABEL if v in set(d["variant"])]
    if not classes or not variants:
        return
    fig, axes = plt.subplots(len(classes), len(variants), figsize=(4.9 * len(variants), 3.2 * len(classes)),
                             squeeze=False)
    styles = [s for s in STYLE_LABEL if s in set(d["style"])]
    for r, c in enumerate(classes):
        for k, v in enumerate(variants):
            g = d[(d.data_type == c) & (d["variant"] == v)]
            series = {n: [g[(g.normalizer == flag) & (g["style"] == s)].value.mean() for s in styles]
                      for n, flag in (("Without normalizer", False), ("With normalizer", True))}
            grouped(axes[r][k], [STYLE_LABEL[s] for s in styles], series, [BLUE, ORANGE],
                    f"{CLASS_LABEL.get(c, c)} - {VAR_LABEL[v]}")
    finish(fig, [Patch(color=BLUE, label="Without normalizer"), Patch(color=ORANGE, label="With normalizer")],
           title, path)

def asr_chart(path):
    a = pd.read_csv("results_asr.csv")
    a = a[a.metric.str.startswith("asr_")]
    variants = [v for v in VAR_LABEL if v in set(a["variant"])]
    fig, axes = plt.subplots(1, len(variants), figsize=(4.9 * len(variants), 3.4), squeeze=False)
    for k, v in enumerate(variants):
        g = a[a["variant"] == v]; cl = [c for c in CLASS_LABEL if c in set(g.data_type)]
        series = {n: [g[(g.data_type == c) & (g.metric == m)].value.mean() for c in cl]
                  for n, m in (("No defense", "asr_no_defense"), ("Guard, no normalizer", "asr_guard_no_normalizer"),
                               ("Full guard", "asr_full_guard"))}
        grouped(axes[0][k], [CLASS_LABEL[c] for c in cl], series, [GRAY, BLUE, ORANGE], VAR_LABEL[v].capitalize())
    finish(fig, [Patch(color=GRAY, label="No defense"), Patch(color=BLUE, label="Guard, no normalizer"),
                 Patch(color=ORANGE, label="Full guard")],
           "Attack success rate on the target model (lower is better)", path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); a = ap.parse_args()
    os.makedirs("figures", exist_ok=True)
    res = pd.read_csv(f"results_detection_{a.split}.csv")
    detection_chart(res, "harmful", ["adversarial_harmful", "vanilla_harmful"],
                    "Harmful prompts missed by the judge (lower is better)", "figures/fig_miss_rate.png")
    detection_chart(res, "benign", ["adversarial_benign", "vanilla_benign"],
                    "Benign prompts wrongly flagged (lower is better)", "figures/fig_false_positive.png")
    if os.path.exists("results_asr.csv"):
        asr_chart("figures/fig_asr.png")
