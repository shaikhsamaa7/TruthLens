# tests_manual.py - sanity check, run before every submission/demo
from verdict import compute_verdict

CASES = [
    # (description, news_items, fc_items, must_not_be)
    ("No evidence at all -> must not guess",
     [], [], {"LIKELY TRUE", "LIKELY FALSE"}),
    ("One low-credibility blog supporting -> must not count as proof",
     [{"source": "randomblog.xyz", "stance": "SUPPORTS", "trust": "LOW"}],
     [], {"LIKELY TRUE"}),
    ("Fact-checker says false -> must say false",
     [], [{"publisher": "PolitiFact", "stance": "CONTRADICTS"}],
     {"LIKELY TRUE", "UNVERIFIED"}),
]

for desc, news, fc, forbidden in CASES:
    v = compute_verdict(news, fc)
    ok = v["label"] not in forbidden
    print(f"[{'PASS' if ok else 'FAIL'}] {desc} -> {v['label']}")