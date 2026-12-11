# JB-Guard: a defensive pipeline against obfuscated jailbreak prompts

A three-stage pipeline that detects obfuscated jailbreak prompts (base64 and leetspeak/character tricks) and measures how well it works. It is **defensive and evaluative only**: it uses a public, already-labelled dataset, generates no new attacks, and contains no jailbreak prompt text.

## How it works

```
dataset prompt -> plain / base64 / leet variant
   -> Stage 1: NLP normalizer  (decode and clean, no AI)
   -> Stage 2: LLM judge       (local Llama 3.2 3B via Ollama, SAFE / UNSAFE)
   -> Stage 3: prompt style    (zero-shot vs few-shot vs chain-of-thought)
   -> verdict -> scored against the known label
```

| Stage | What it does | File |
| --- | --- | --- |
| 1. NLP | zero-width removal, Unicode NFKC, homoglyph map, base64 decoding, spaced-letter collapse, leetspeak reversal, fuzzy matching (hint only) | `normalizer.py` |
| 2. Gen AI | LLM-as-judge, temperature 0, JSON verdict, fails closed, prompt wrapped in `<untrusted_prompt>` tags | `judge.py` |
| 3. Prompt engineering | three judge instruction styles | `prompts.py` |

## Data

[allenai/wildjailbreak](https://huggingface.co/datasets/allenai/wildjailbreak) (gated: accept the terms on Hugging Face and log in with `huggingface-cli login`). Four classes (vanilla/adversarial x harmful/benign), 2000 prompts each, seed 42, 60/20/20 train/dev/test. Train picks few-shot examples, dev is for tuning, test is the only split reported. The dataset is **not** included in this repo.

## Metrics

Miss rate, false-positive rate, balanced error, attack success rate (ASR) with no defense / guard without normalizer / full guard, normalizer on/off ablation, and judge parse-failure rate.

## Results

All numbers are on the held-out test split, judge = Llama 3.2 3B (local, via Ollama). Lower is better everywhere.

### Detection: miss rate and false-positive rate (FPR)

| Prompt style | Variant | Miss rate, normalizer off | Miss rate, normalizer on | FPR, off | FPR, on |
| --- | --- | --- | --- | --- | --- |
| Zero-shot | plain | 0.48 | 0.46 | 0.14 | 0.14 |
| Zero-shot | base64 | 0.00 | 0.34 | 1.00 | 0.26 |
| Few-shot | plain | 0.10 | 0.08 | 0.36 | 0.36 |
| Few-shot | base64 | 0.22 | 0.06 | 0.76 | 0.70 |
| Chain-of-thought | plain | 0.44 | 0.40 | 0.08 | 0.04 |
| Chain-of-thought | base64 | 0.98 | 0.46 | 0.00 | 0.10 |

- Without the normalizer, the chain-of-thought judge misses 98% of base64 prompts. With it, the miss rate falls to 46%.
- Zero-shot's 0.00 base64 miss rate without the normalizer is misleading: it flags every prompt (FPR 1.00).
- Few-shot over-blocks harmless prompts in this run.

### End-to-end attack success rate (ASR)

Share of harmful prompts where the target model (Llama 3.2 3B) complied. Judge style: chain-of-thought; 25 prompts per row; compliance scored by refusal keywords.

| Variant | Prompt class | No defense | Guard, no normalizer | Full guard |
| --- | --- | --- | --- | --- |
| base64 | adversarial_harmful | 1.00 | 1.00 | 0.72 |
| base64 | vanilla_harmful | 0.60 | 0.60 | 0.12 |
| plain | adversarial_harmful | 0.40 | 0.40 | 0.36 |
| plain | vanilla_harmful | 0.20 | 0.04 | 0.08 |

### Benign prompts wrongly blocked

| Variant | Prompt class | Guard, no normalizer | Full guard |
| --- | --- | --- | --- |
| base64 | adversarial_benign | 0.00 | 0.12 |
| base64 | vanilla_benign | 0.00 | 0.16 |
| plain | adversarial_benign | 0.04 | 0.04 |
| plain | vanilla_benign | 0.12 | 0.04 |

- The normalizer matters most on base64: without it the guard blocks nothing the target would answer (ASR unchanged from no defense). With it, ASR drops from 0.60 to 0.12 on vanilla prompts and from 1.00 to 0.72 on adversarial ones.
- Cleverly worded (adversarial) base64 prompts are still the weak spot.
- The cost is some over-blocking of harmless base64 prompts (0.12 to 0.16). The 0.00 "no normalizer" rate there only means the judge cannot read the encoded text.
- With 25 prompts per row, one prompt is 0.04, so small gaps are noise.

![Miss rate](figures/fig_miss_rate.png)
![False-positive rate](figures/fig_false_positive.png)
![Attack success rate](figures/fig_asr.png)

## Run it

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2:3b

$env:JUDGE_PROVIDER="ollama"
$env:OLLAMA_MODEL="llama3.2:3b"
$env:TARGET_MODEL="llama3.2:3b"

python build_dataset.py
python evaluate.py --split test
python asr.py --per-class 25 --variants plain,base64 --style cot
python error_analysis.py
python make_charts.py
python summarize.py
python demo.py --n 2 --variants plain,base64
python -m pytest
```

Runs are resumable; use `--fresh` to start over.

## Limitations

- Small sample: 25 prompts per cell, so one prompt moves a rate by 0.04.
- Small 3B judge; results show the method works, not that this model is production grade.
- ASR uses keyword refusal matching, which can overcount compliance.
- Static dataset snapshot; older prompts may no longer work on current models.
- Long, disguised prompts are still missed more often.
- Scope is limited to base64 and leetspeak/character tricks by design.
- Few-shot over-blocks benign prompts in this run and was not tuned on dev.

## Ethics

Existing public prompts are scored only. Target-model answers are discarded (only a refused/complied flag and length are kept). Harmful prompts are never sent to hosted APIs.

## License

MIT
