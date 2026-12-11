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

<!-- Paste your tables here from `python summarize.py` and results_asr.csv, plus the three figures in figures/. -->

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
python -m pytest tests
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
