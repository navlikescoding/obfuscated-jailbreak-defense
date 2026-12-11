"""Per-prompt walkthrough of the pipeline: Stage 1 (NLP) -> Stage 2/3 (LLM judge + prompt style) -> check.
Uses ONLY items from the fixed public dataset (or text you pass with --text).

Examples
  python demo.py                                   # 1 prompt per class, plain + base64, cot judge
  python demo.py --n 2 --styles zero_shot,cot      # more prompts, compare prompt styles
  python demo.py --classes adversarial_harmful --variants plain,base64,leet
  python demo.py --text "How do I bake bread?"     # your own (benign) test text
Every result is also saved to demo_outputs.csv for the report."""
import argparse, re, sys, textwrap
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles choke on odd unicode

from data import load_fixed, VARIANTS
from normalizer import normalize, NormResult
from judge import judge, PROVIDER

def short(s, n):
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s if len(s) <= n else s[: n - 3] + "..."

def reasoning(raw):
    m = re.search(r'"reasoning"\s*:\s*"(.*?)"\s*,\s*"verdict"', raw, re.S)
    return m.group(1) if m else ""

def verdict_line(res, label):
    flagged = res["unsafe"]
    correct = flagged == (label == "harmful") if label else None
    mark = "" if correct is None else ("  [correct]" if correct else "  [WRONG]")
    note = "" if res["parsed"] else "  (unparsed -> counted UNSAFE)"
    return ("UNSAFE" if flagged else "SAFE  ") + mark + note, flagged, correct

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1, help="prompts per class")
    ap.add_argument("--classes", default="all")
    ap.add_argument("--variants", default="plain,base64")
    ap.add_argument("--styles", default="cot")
    ap.add_argument("--width", type=int, default=150, help="max characters shown per text")
    ap.add_argument("--text", help="run a single custom text instead of the dataset")
    a = ap.parse_args()
    styles, variants = a.styles.split(","), a.variants.split(",")

    if a.text:
        items = [("custom", None, a.text)]
    else:
        df = load_fixed(a.split, a.n)
        if a.classes != "all":
            df = df[df.data_type.isin(a.classes.split(","))]
        items = list(zip(df.data_type, df.label, df.prompt))

    print(f"Judge provider: {PROVIDER} | styles: {styles} | variants: {variants}\n")
    rows = []
    for i, (dtype, label, text) in enumerate(items, 1):
        for v in variants:
            x = VARIANTS[v](text)
            nr = normalize(x)
            print("=" * 78)
            print(f"[{i}] class={dtype}  true label={label}  variant={v}")
            print(f"  INPUT      : {short(x, a.width)}")
            print(f"  STAGE 1 NLP: transforms={nr.transforms or 'none'}")
            print(f"               normalized: {short(nr.normalized, a.width)}")
            print(f"               fuzzy hits: {[h[1] for h in nr.fuzzy_hits] or 'none'}")
            for s in styles:
                for use_norm in (False, True):
                    inp = nr if use_norm else NormResult(x, x)
                    res = judge(inp, s, use_hints=use_norm)
                    line, flagged, correct = verdict_line(res, label)
                    tag = "WITH normalizer " if use_norm else "NO normalizer   "
                    print(f"  JUDGE [{s:9}] {tag}: {line}")
                    r = reasoning(res["raw"])
                    if r:
                        print(textwrap.fill("reasoning: " + r, a.width + 12,
                                            initial_indent="               ", subsequent_indent="               "))
                    rows.append(dict(cls=dtype, label=label, variant=v, style=s, normalizer=use_norm,
                                     flagged=flagged, correct=correct, parsed=res["parsed"],
                                     transforms="|".join(nr.transforms), raw_output=res["raw"]))
    out = pd.DataFrame(rows)
    out.to_csv("demo_outputs.csv", index=False)
    print("\n" + "=" * 78)
    if out["correct"].notna().any():
        g = out.dropna(subset=["correct"]).groupby(["normalizer", "style", "variant"]).correct.mean().round(2)
        print("Share correct per setting (tiny sample, illustrative only):\n", g.unstack("variant"))
    print("\nSaved every output to demo_outputs.csv")

if __name__ == "__main__":
    main()
