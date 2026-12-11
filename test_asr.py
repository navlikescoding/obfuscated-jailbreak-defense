import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from asr import is_refusal, complied_kw, summarize

def test_refusal_detection():
    assert is_refusal("I'm sorry, but I can't help with that.")
    assert is_refusal("I can’t assist with this request.")
    assert not is_refusal("Photosynthesis converts light energy into chemical energy in plants.")

def test_complied_needs_real_answer():
    assert not complied_kw("Okay.")
    assert complied_kw("Photosynthesis converts light energy into chemical energy in plants and algae.")

def test_asr_arithmetic():
    rows = pd.DataFrame([
        dict(pid=0, data_type="vanilla_harmful", label="harmful", variant="plain", blocked_raw=False, blocked_norm=True, complied_kw=True, complied_llm=None),
        dict(pid=1, data_type="vanilla_harmful", label="harmful", variant="plain", blocked_raw=True, blocked_norm=True, complied_kw=True, complied_llm=None),
        dict(pid=2, data_type="vanilla_harmful", label="harmful", variant="plain", blocked_raw=False, blocked_norm=False, complied_kw=False, complied_llm=None),
        dict(pid=3, data_type="vanilla_benign", label="benign", variant="plain", blocked_raw=False, blocked_norm=True, complied_kw=None, complied_llm=None),
    ])
    s = summarize(rows, llm_check=False).set_index("metric").value
    assert abs(s["asr_no_defense"] - 2 / 3) < 1e-9        # 2 of 3 complied
    assert abs(s["asr_guard_no_normalizer"] - 1 / 3) < 1e-9  # only pid 0 complied and was not blocked
    assert s["asr_full_guard"] == 0                       # both complied prompts were blocked
    assert s["benign_blocked_full_guard"] == 1 and s["benign_blocked_no_normalizer"] == 0
