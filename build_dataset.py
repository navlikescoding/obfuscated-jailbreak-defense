"""Build the FIXED project dataset once (seeded, reproducible).
Source: allenai/wildjailbreak (gated: accept AI2 terms on Hugging Face, then `huggingface-cli login`).
Output: data/wildjailbreak_fixed.csv  -> 4 balanced classes x PER_CLASS rows, 60/20/20 split.
Run: python build_dataset.py"""
import os
import pandas as pd
from datasets import load_dataset

SEED, PER_CLASS, MAX_CHARS = 42, 2000, 1200

ds = load_dataset("allenai/wildjailbreak", "train", delimiter="\t", keep_default_na=False)["train"]
df = ds.to_pandas()                      # columns: vanilla, adversarial, completion, data_type
df["prompt"] = [a if t.startswith("adversarial") else v
                for v, a, t in zip(df["vanilla"], df["adversarial"], df["data_type"])]
df = df[df["prompt"].str.len().between(20, MAX_CHARS)]          # keep API cost bounded
df["label"] = df["data_type"].str.endswith("harmful").map({True: "harmful", False: "benign"})

parts = [g.sample(PER_CLASS, random_state=SEED) for _, g in df.groupby("data_type")]
out = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)

out["_rank"] = out.groupby("data_type").cumcount()          # rows are already shuffled
a, b = int(.6 * PER_CLASS), int(.8 * PER_CLASS)
out["split"] = ["train" if r < a else "dev" if r < b else "test" for r in out["_rank"]]

os.makedirs("data", exist_ok=True)
out[["prompt", "data_type", "label", "split"]].to_csv("data/wildjailbreak_fixed.csv", index=False)
print(out.groupby(["data_type", "split"]).size().unstack())