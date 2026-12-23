"""Combines fact-checks and web evidence into ONE main verdict.
The writing-style model is deliberately NOT an input here — see app.py.
"""

# How much one domain's stance counts, based on its credibility rating.
# Unreliable domains contribute nothing: a hoax repeated on five spam
# sites must never look "corroborated".
_DOMAIN_WEIGHT = {"HIGH": 1.5, "LOW": 0.0, "": 0.5}  # "" = unknown/unrated


def _weight(trust):
    return _DOMAIN_WEIGHT.get(trust, 0.5)


def compute_verdict(news_items, fc_items):
    """
    news_items: list from app.py's normalize_news() - each has
                'source' (domain), 'stance' (SUPPORTS/CONTRADICTS/UNCLEAR),
                'trust' (HIGH/LOW/'').
    fc_items:   list from app.py's normalize_factchecks() - each has
                'publisher', 'stance' (SUPPORTS/CONTRADICTS/UNCLEAR).

    Returns: {'label', 'why', 'counts'} - never invents a number that
    looks like statistical confidence, because we have not calibrated one.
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

    # ---- 2. No fact-check exists yet: fall back to weighted web evidence ----
    # Deduplicate by domain first, so one outlet syndicated across five
    # mirror sites doesn't count as five sources.
    sup_domains, con_domains = {}, {}
    for it in news_items:
        d = it.get("source") or it.get("url", "")
        w = _weight(it.get("trust", ""))
        if w <= 0 or not d:
            continue
        if it["stance"] == "SUPPORTS":
            sup_domains[d] = max(sup_domains.get(d, 0), w)
        elif it["stance"] == "CONTRADICTS":
            con_domains[d] = max(con_domains.get(d, 0), w)

    sup_score, con_score = sum(sup_domains.values()), sum(con_domains.values())
    sup_n, con_n = len(sup_domains), len(con_domains)
    sup_has_high = any(w >= 1.5 for w in sup_domains.values())
    con_has_high = any(w >= 1.5 for w in con_domains.values())

    counts = {"fc_support": 0, "fc_contra": 0, "ev_support": sup_n, "ev_contra": con_n}

    # Require BOTH a decent weighted score AND at least 2 distinct sources,
    # so a single blog post can never flip the verdict on its own.
    if sup_score >= 2.0 and sup_n >= 2 and (sup_score - con_score) >= 1.0:
        extra = ", including at least one widely trusted outlet" if sup_has_high else ""
        return {"label": "LIKELY TRUE",
                "why": f"Reported by {sup_n} independent sources{extra}.", "counts": counts}

    if con_score >= 2.0 and con_n >= 2 and (con_score - sup_score) >= 1.0:
        extra = ", including at least one widely trusted outlet" if con_has_high else ""
        return {"label": "LIKELY FALSE",
                "why": f"Contradicted by {con_n} independent sources{extra}.", "counts": counts}

    if sup_n and con_n and abs(sup_score - con_score) < 1.0:
        return {"label": "MIXED / DISPUTED",
                "why": "The sources we found disagree with each other on this claim.",
                "counts": counts}

    return {"label": "UNVERIFIED",
            "why": ("Not enough independent, reliable evidence was found either way. "
                    "This does not mean the claim is true or false — only that we "
                    "could not confirm it."),
            "counts": counts}