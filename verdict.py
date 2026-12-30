"""Combines fact-checks and web evidence into ONE main verdict.
The writing-style model is deliberately NOT an input here - see app.py.
"""

# How much one domain's stance counts, based on its credibility rating.
# Unknown and low-trust domains contribute ZERO toward a confident verdict -
# a pile of unrated sources (forums, code repos, memes, random blogs) must
# never be enough to call a claim true or false on their own, no matter how
# many of them turn up.
_DOMAIN_WEIGHT = {"HIGH": 1.5, "LOW": 0.0, "": 0.0}


def _weight(trust):
    return _DOMAIN_WEIGHT.get(trust, 0.0)


def compute_verdict(news_items, fc_items):
    """
    news_items: list from app.py's normalize_news() - each has
                'source' (domain), 'stance' (SUPPORTS/CONTRADICTS/UNCLEAR),
                'trust' (HIGH/LOW/'').
    fc_items:   list from app.py's normalize_factchecks() - each has
                'publisher', 'stance' (SUPPORTS/CONTRADICTS/UNCLEAR).
    """
    news_items = news_items or []
    fc_items = fc_items or []

    # ---- 1. Fact-checkers outrank everything else: they are human-reviewed ----
    fc_support = {it["publisher"] for it in fc_items if it["stance"] == "SUPPORTS"}
    fc_contra = {it["publisher"] for it in fc_items if it["stance"] == "CONTRADICTS"}

    if fc_contra and not fc_support:
        n = len(fc_contra)
        return {
            "label": "LIKELY FALSE",
            "why": (f"{n} independent fact-checking organisation{'s' if n > 1 else ''} "
                    f"rated this claim false or misleading."),
            "counts": {"fc_support": 0, "fc_contra": n, "ev_support": 0, "ev_contra": 0},
        }
    if fc_support and not fc_contra:
        n = len(fc_support)
        return {
            "label": "LIKELY TRUE",
            "why": (f"{n} independent fact-checking organisation{'s' if n > 1 else ''} "
                    f"rated this claim true or accurate."),
            "counts": {"fc_support": n, "fc_contra": 0, "ev_support": 0, "ev_contra": 0},
        }
    if fc_support and fc_contra:
        return {
            "label": "MIXED / DISPUTED",
            "why": "Fact-checking organisations have given conflicting ratings on this claim.",
            "counts": {"fc_support": len(fc_support), "fc_contra": len(fc_contra),
                       "ev_support": 0, "ev_contra": 0},
        }

    # ---- 2. No fact-check exists yet: fall back to credibility-weighted web evidence ----
    sup_domains, con_domains = {}, {}
    for it in news_items:
        d = it.get("source") or it.get("url", "")
        w = _weight(it.get("trust", ""))
        if w <= 0 or not d:
            continue  # unrated / low-trust sources never enter the scoring at all
        if it["stance"] == "SUPPORTS":
            sup_domains[d] = max(sup_domains.get(d, 0), w)
        elif it["stance"] == "CONTRADICTS":
            con_domains[d] = max(con_domains.get(d, 0), w)

    sup_score, con_score = sum(sup_domains.values()), sum(con_domains.values())
    sup_n, con_n = len(sup_domains), len(con_domains)
    counts = {"fc_support": 0, "fc_contra": 0, "ev_support": sup_n, "ev_contra": con_n}

    # A confident verdict REQUIRES at least one genuinely credible (HIGH-trust)
    # source on that side. Unrated sources are shown in the Web Evidence list
    # for reference, but can never tip the verdict by themselves.
    if sup_n >= 1 and (sup_score - con_score) >= 1.0:
        return {"label": "LIKELY TRUE",
                "why": f"Reported by {sup_n} independent, reliable source{'s' if sup_n > 1 else ''}.",
                "counts": counts}

    if con_n >= 1 and (con_score - sup_score) >= 1.0:
        return {"label": "LIKELY FALSE",
                "why": f"Contradicted by {con_n} independent, reliable source{'s' if con_n > 1 else ''}.",
                "counts": counts}

    if sup_n and con_n:
        return {"label": "MIXED / DISPUTED",
                "why": "The reliable sources we found disagree with each other on this claim.",
                "counts": counts}

    return {"label": "UNVERIFIED",
            "why": ("No fact-check or reliable, independent source could confirm or deny this "
                    "claim. Unrated sources are shown below for reference, but cannot produce "
                    "a verdict on their own."),
            "counts": counts}