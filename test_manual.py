"""Sanity checks for verdict.py — run this before every demo or deploy.

python tests_manual.py

Every line should say PASS. A FAIL means the verdict logic regressed -
do not demo or submit until it's fixed.
"""
from verdict import compute_verdict

PASS, FAIL = [], []


def check(desc, news_items, fc_items, expected_label):
    result = compute_verdict(news_items, fc_items)
    got = result["label"]
    if got == expected_label:
        PASS.append(desc)
        print(f"[PASS] {desc}")
    else:
        FAIL.append(desc)
        print(f"[FAIL] {desc}")
        print(f"       expected: {expected_label}")
        print(f"       got:      {got}  (why: {result['why']})")


# ---------------------------------------------------------------------
# 1. No evidence at all -> must not guess
# ---------------------------------------------------------------------
check(
    "No evidence, no fact-check -> UNVERIFIED",
    news_items=[],
    fc_items=[],
    expected_label="UNVERIFIED",
)

# ---------------------------------------------------------------------
# 2. THE REGRESSION TEST FOR THE ACTUAL BUG FOUND IN THE SCREENSHOT.
#    "SHOCKING: Doctors hate this one trick that cures everything
#    overnight!" matched github.com, meme.com, drsimpson.com and
#    lindushealth.com - all "Not in our list" (unrated) - and the old
#    weighting let 4 unrated sources add up to a confident LIKELY TRUE.
#    This must never happen again, no matter how many unrated sources
#    pile up on one side.
# ---------------------------------------------------------------------
check(
    "Four unrated sources all 'supporting' a clickbait phrase -> must NOT be LIKELY TRUE",
    news_items=[
        {"source": "github.com", "stance": "SUPPORTS", "trust": ""},
        {"source": "meme.com", "stance": "SUPPORTS", "trust": ""},
        {"source": "drsimpson.com", "stance": "SUPPORTS", "trust": ""},
        {"source": "lindushealth.com", "stance": "SUPPORTS", "trust": ""},
    ],
    fc_items=[],
    expected_label="UNVERIFIED",
)

# ---------------------------------------------------------------------
# 3. Explicitly low-trust (known unreliable) sources must behave the
#    same way - piling on fake news sites must never prove a claim true.
# ---------------------------------------------------------------------
check(
    "Five known-unreliable sources all supporting -> must NOT be LIKELY TRUE",
    news_items=[
        {"source": "theonion.com", "stance": "SUPPORTS", "trust": "LOW"},
        {"source": "infowars.com", "stance": "SUPPORTS", "trust": "LOW"},
        {"source": "naturalnews.com", "stance": "SUPPORTS", "trust": "LOW"},
        {"source": "beforeitsnews.com", "stance": "SUPPORTS", "trust": "LOW"},
        {"source": "yournewswire.com", "stance": "SUPPORTS", "trust": "LOW"},
    ],
    fc_items=[],
    expected_label="UNVERIFIED",
)

# ---------------------------------------------------------------------
# 4. A single genuinely credible source SHOULD be enough to commit.
#    This confirms the fix isn't overcorrected into never saying anything.
# ---------------------------------------------------------------------
check(
    "One HIGH-trust source supporting, no contradiction -> LIKELY TRUE",
    news_items=[
        {"source": "reuters.com", "stance": "SUPPORTS", "trust": "HIGH"},
    ],
    fc_items=[],
    expected_label="LIKELY TRUE",
)

check(
    "One HIGH-trust source contradicting, no support -> LIKELY FALSE",
    news_items=[
        {"source": "bbc.com", "stance": "CONTRADICTS", "trust": "HIGH"},
    ],
    fc_items=[],
    expected_label="LIKELY FALSE",
)

# ---------------------------------------------------------------------
# 5. Mixed credible evidence -> must not force a one-sided answer.
# ---------------------------------------------------------------------
check(
    "One HIGH-trust source on each side, evenly matched -> MIXED / DISPUTED",
    news_items=[
        {"source": "reuters.com", "stance": "SUPPORTS", "trust": "HIGH"},
        {"source": "bbc.com", "stance": "CONTRADICTS", "trust": "HIGH"},
    ],
    fc_items=[],
    expected_label="MIXED / DISPUTED",
)

# ---------------------------------------------------------------------
# 6. Fact-checks must outrank web evidence entirely, in both directions.
# ---------------------------------------------------------------------
check(
    "Fact-checker rates it false -> LIKELY FALSE, even with supporting web evidence",
    news_items=[
        {"source": "somesite.com", "stance": "SUPPORTS", "trust": "HIGH"},
    ],
    fc_items=[
        {"publisher": "PolitiFact", "stance": "CONTRADICTS"},
    ],
    expected_label="LIKELY FALSE",
)

check(
    "Fact-checker rates it true -> LIKELY TRUE",
    news_items=[],
    fc_items=[
        {"publisher": "Snopes", "stance": "SUPPORTS"},
    ],
    expected_label="LIKELY TRUE",
)

check(
    "Two fact-checkers disagree with each other -> MIXED / DISPUTED",
    news_items=[],
    fc_items=[
        {"publisher": "PolitiFact", "stance": "SUPPORTS"},
        {"publisher": "Snopes", "stance": "CONTRADICTS"},
    ],
    expected_label="MIXED / DISPUTED",
)

# ---------------------------------------------------------------------
# 7. A mix of unrated noise plus one real credible source -> the
#    credible source should still carry it, unaffected by the noise.
# ---------------------------------------------------------------------
check(
    "Three unrated sources + one HIGH-trust source, same side -> LIKELY TRUE",
    news_items=[
        {"source": "randomblog.xyz", "stance": "SUPPORTS", "trust": ""},
        {"source": "forum.example", "stance": "SUPPORTS", "trust": ""},
        {"source": "notnews.net", "stance": "SUPPORTS", "trust": ""},
        {"source": "apnews.com", "stance": "SUPPORTS", "trust": "HIGH"},
    ],
    fc_items=[],
    expected_label="LIKELY TRUE",
)

# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------
print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("\nDO NOT demo or submit until every line above says PASS.")
    raise SystemExit(1)
else:
    print("All checks passed — verdict logic is safe to demo.")