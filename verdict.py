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
    return _DOMAIN_WEIGHT.get(str(trust or "").upper(), 0.0)


def _publishers(fc_items, stance):
    pubs = set()
    for it in fc_items:
        if it.get("stance") == stance:
            pub = str(it.get("publisher") or it.get("title") or "").strip()
            if pub:
                pubs.add(pub)
    return pubs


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
    fc_support = _publishers(fc_items, "SUPPORTS")
    fc_contra = _publishers(fc_items, "CONTRADICTS")

    if fc_contra and not fc_support:
        n = len(fc_contra)
        label = "FALSE" if n >= 2 else "LIKELY FALSE"
        return {
            "label": label,
            "why": (
                f"{n} independent fact-checking organisation{'s' if n > 1 else ''} "
                f"rated this claim false or misleading."
            ),
            "counts": {"fc_support": 0, "fc_contra": n, "ev_support": 0, "ev_contra": 0},
        }

    if fc_support and not fc_contra:
        n = len(fc_support)
        label = "TRUE" if n >= 2 else "LIKELY TRUE"
        return {
            "label": label,
            "why": (
                f"{n} independent fact-checking organisation{'s' if n > 1 else ''} "
                f"rated this claim true or accurate."
            ),
            "counts": {"fc_support": n, "fc_contra": 0, "ev_support": 0, "ev_contra": 0},
        }

    if fc_support and fc_contra:
        return {
            "label": "MIXED / DISPUTED",
            "why": "Fact-checking organisations have given conflicting ratings on this claim.",
            "counts": {
                "fc_support": len(fc_support),
                "fc_contra": len(fc_contra),
                "ev_support": 0,
                "ev_contra": 0,
            },
        }

    # ---- 2. No fact-check exists yet: fall back to credibility-weighted web evidence ----
    sup_domains, con_domains = {}, {}
    for it in news_items:
        d = (it.get("source") or it.get("url") or "").strip()
        w = _weight(it.get("trust", ""))
        if w <= 0 or not d:
            continue  # unrated / low-trust sources never enter scoring
        stance = it.get("stance")
        if stance == "SUPPORTS":
            sup_domains[d] = max(sup_domains.get(d, 0.0), w)
        elif stance == "CONTRADICTS":
            con_domains[d] = max(con_domains.get(d, 0.0), w)

    sup_score = sum(sup_domains.values())
    con_score = sum(con_domains.values())
    sup_n = len(sup_domains)
    con_n = len(con_domains)
    counts = {"fc_support": 0, "fc_contra": 0, "ev_support": sup_n, "ev_contra": con_n}

    if sup_n >= 1 and (sup_score - con_score) >= 1.0:
        label = "TRUE" if (sup_n >= 2 and con_n == 0) else "LIKELY TRUE"
        return {
            "label": label,
            "why": f"Reported by {sup_n} independent, reliable source{'s' if sup_n > 1 else ''}.",
            "counts": counts,
        }

    if con_n >= 1 and (con_score - sup_score) >= 1.0:
        label = "FALSE" if (con_n >= 2 and sup_n == 0) else "LIKELY FALSE"
        return {
            "label": label,
            "why": f"Contradicted by {con_n} independent, reliable source{'s' if con_n > 1 else ''}.",
            "counts": counts,
        }

    if sup_n and con_n:
        return {
            "label": "MIXED / DISPUTED",
            "why": "The reliable sources we found disagree with each other on this claim.",
            "counts": counts,
        }

    return {
        "label": "UNVERIFIED",
        "why": (
            "No fact-check or reliable, independent source could confirm or deny this "
            "claim. Unrated sources are shown below for reference, but cannot produce "
            "a verdict on their own."
        ),
        "counts": counts,
    }