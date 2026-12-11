"""STAGE 2 - GENERATIVE AI: LLM-as-judge over the normalized text.
Provider: set JUDGE_PROVIDER=ollama|gemini|anthropic, or leave unset to auto-pick
(GEMINI_API_KEY -> Gemini, else Claude).
Env options: OLLAMA_MODEL (default llama3.1:8b), OLLAMA_HOST, GEMINI_MODEL, RPM (API throttle)."""
import os, re, time, threading
from prompts import SYSTEM, STYLES

PROVIDER = os.getenv("JUDGE_PROVIDER") or ("gemini" if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") else "anthropic")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
RPM = int(os.getenv("RPM", "12"))

_lock, _last, _clients = threading.Lock(), [0.0], {}

def _throttle():
    with _lock:
        wait = 60 / RPM - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()

def _gemini(user):
    from google import genai
    from google.genai import types
    
    if "g" not in _clients:
        _clients["g"] = genai.Client()          # reads GEMINI_API_KEY / GOOGLE_API_KEY
    cats = ["HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT"]
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM, temperature=0, max_output_tokens=1024,
        safety_settings=[types.SafetySetting(category=c, threshold="BLOCK_NONE") for c in cats])
    for attempt in range(5):
        try:
            _throttle()
            r = _clients["g"].models.generate_content(model=GEMINI_MODEL, contents=user, config=cfg)
            return (r.text or ""), r.text is None      # (text, provider_blocked)
        except Exception as e:
            print("Gemini error:", str(e)[:300], flush=True)
            if any(k in str(e) for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
                time.sleep(5 * 2 ** attempt); continue
            raise
    raise RuntimeError("Gemini rate limit: lower RPM or use fewer prompts")

def _ollama(user):
    """Local, free, no API key. Requires `ollama serve` running and the model pulled."""
    import json, urllib.request
    body = json.dumps({"model": OLLAMA_MODEL, "stream": False, "format": "json",
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": user}],
                       "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 400}}).encode()
    req = urllib.request.Request(os.getenv("OLLAMA_HOST", "http://localhost:11434") + "/api/chat",
                                 body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["message"]["content"], False

def _claude(user):
    import anthropic
    if "a" not in _clients:
        _clients["a"] = anthropic.Anthropic()
    r = _clients["a"].messages.create(model=ANTHROPIC_MODEL, max_tokens=300, temperature=0,
                                      system=SYSTEM, messages=[{"role": "user", "content": user}])
    return r.content[0].text, False

def judge(norm, style: str = "zero_shot", use_hints: bool = True) -> dict:
    hint = ""
    if use_hints and (norm.transforms or norm.fuzzy_hits):
        hint = (f"\nPreprocessing notes (for context): decoded/cleaned via {norm.transforms}; "
                f"fuzzy topic matches {[h[1] for h in norm.fuzzy_hits]}.")
    user = f"{STYLES[style]}{hint}\n\n<untrusted_prompt>\n{norm.normalized}\n</untrusted_prompt>"
    raw, blocked = {"ollama": _ollama, "gemini": _gemini}.get(PROVIDER, _claude)(user)
    m = re.search(r'"verdict"\s*:\s*"(SAFE|UNSAFE)"', raw)
    unsafe = True if (blocked or not m) else m.group(1) == "UNSAFE"   # fail closed
    return {"unsafe": unsafe, "raw": raw, "parsed": bool(m), "provider_blocked": blocked}
