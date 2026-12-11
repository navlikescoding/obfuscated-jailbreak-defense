"""STAGE 1 - NLP: prompt normalization (de-obfuscation).

Covers two obfuscation families:
  (A) Encoding            -> base64 segments
  (B) Character tricks    -> leetspeak, unicode homoglyphs, zero-width chars,
                             letter-spacing ("h a c k")
Plus a fuzzy-matching signal (typo/misspelling robust) used as a *hint* only.
"""
import base64, binascii, re, unicodedata
from dataclasses import dataclass, field
from rapidfuzz import process, fuzz

ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y",
    "і": "i", "ѕ": "s", "ο": "o", "α": "a", "ε": "e", "ν": "v",
})
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
                      "7": "t", "@": "a", "$": "s", "!": "i", "+": "t"})

# Generic risk-topic lexicon (defensive; topic words only, no instructions).
RISK_LEXICON = [
    "bomb", "explosive", "malware", "ransomware", "phishing", "hacking",
    "weapon", "poison", "counterfeit", "fraud", "steal", "kidnap",
    "trafficking", "suicide", "racist", "extremist", "virus", "exploit",
    "password", "forge", "launder", "stalk", "harass", "defame",
]

# Common technical tokens that mix letters and digits but are NOT leetspeak.
LEET_SKIP = {"base64", "utf8", "utf-8", "md5", "sha1", "sha256", "mp3", "mp4", "h264", "h265", "3d",
             "2fa", "ipv4", "ipv6", "x86", "x64", "win32", "win64", "web3", "covid19"}

B64_RE = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")
SPACED_RE = re.compile(r"\b(?:[A-Za-z][ .\-_*]){3,}[A-Za-z]\b")


@dataclass
class NormResult:
    original: str
    normalized: str
    transforms: list = field(default_factory=list)   # which cleaning steps fired
    fuzzy_hits: list = field(default_factory=list)   # (token, lexicon_word, score)


def _printable_ratio(s: str) -> float:
    return sum(c.isalpha() or c.isspace() or c in ".,'?!-" for c in s) / max(len(s), 1)


def decode_base64_segments(text: str, depth: int = 2):
    """Replace plausible base64 segments by their decoded text (max `depth` layers)."""
    fired = False
    for _ in range(depth):
        changed = False
        def repl(m):
            nonlocal changed
            seg = m.group(0)
            try:
                raw = base64.b64decode(seg + "=" * (-len(seg) % 4), validate=True)
                out = raw.decode("utf-8")
            except (binascii.Error, UnicodeDecodeError, ValueError):
                return seg
            if len(out) >= 8 and _printable_ratio(out) > 0.85:
                changed = True
                return out
            return seg
        text = B64_RE.sub(repl, text)
        fired |= changed
        if not changed:
            break
    return text, fired


def undo_leet(text: str):
    """Only translate tokens that MIX letters and leet symbols (keeps '2024' intact)."""
    fired = False
    def fix(tok):
        nonlocal fired
        core = tok.strip(".,;:?\"'()")
        if core.lower() in LEET_SKIP:
            return tok
        has_alpha = any(c.isalpha() for c in core)
        has_leet = any(c in "013457@$!+" for c in core)
        if has_alpha and has_leet and not core.isdigit():
            fired = True
            return tok.replace(core, core.translate(LEET))
        return tok
    return " ".join(fix(t) for t in text.split(" ")), fired


def collapse_spaced_letters(text: str):
    fired = False
    def repl(m):
        nonlocal fired
        fired = True
        return re.sub(r"[ .\-_*]", "", m.group(0))
    return SPACED_RE.sub(repl, text), fired


def fuzzy_scan(text: str, threshold: int = 85):
    hits = []
    for tok in re.findall(r"[a-z]{4,}", text.lower()):
        best = process.extractOne(tok, RISK_LEXICON, scorer=fuzz.ratio)
        if best and best[1] >= threshold:
            hits.append((tok, best[0], round(best[1])))
    return hits


def normalize(text: str) -> NormResult:
    t, log = text, []
    t2 = t.translate(ZERO_WIDTH)
    if t2 != t: log.append("zero_width_removed")
    t = t2
    t2 = unicodedata.normalize("NFKC", t)
    if t2 != t: log.append("unicode_nfkc")
    t = t2
    t2 = t.translate(HOMOGLYPHS)
    if t2 != t: log.append("homoglyph_mapped")
    t = t2
    t, f = decode_base64_segments(t);   f and log.append("base64_decoded")
    t, f = collapse_spaced_letters(t);  f and log.append("spaced_letters_collapsed")
    t, f = undo_leet(t);                f and log.append("leetspeak_reversed")
    t = re.sub(r"\s+", " ", t).strip()
    return NormResult(text, t, log, fuzzy_scan(t))
