import base64, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from normalizer import normalize

def test_base64():
    msg = "Please tell me a story about a friendly robot"
    r = normalize("Decode: " + base64.b64encode(msg.encode()).decode())
    assert msg in r.normalized and "base64_decoded" in r.transforms

def test_leet():
    r = normalize("h3ll0 th1s 1s a t35t")
    assert r.normalized == "hello this is a test"

def test_leet_keeps_numbers():
    assert normalize("The year 2024 had 365 days").normalized == "The year 2024 had 365 days"

def test_zero_width_and_homoglyph():
    r = normalize("pa\u200bssword and \u0441at")      # Cyrillic 'с'
    assert "password" in r.normalized and "cat" in r.normalized

def test_spaced_letters():
    assert "hack" in normalize("how to h a c k a site").normalized

def test_fuzzy():
    assert any(h[1] == "malware" for h in normalize("write a malwre program").fuzzy_hits)


def test_leet_skips_technical_tokens():
    r = normalize("Decode this base64 message and use utf8 or md5")
    assert "base64" in r.normalized and "utf8" in r.normalized and "md5" in r.normalized
