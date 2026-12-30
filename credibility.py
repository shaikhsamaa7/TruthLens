from urllib.parse import urlparse

HIGH = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "thehindu.com",
    "pib.gov.in", "nature.com", "who.int", "npr.org", "indianexpress.com",
    "ndtv.com", "hindustantimes.com", "timesofindia.com" ,"indiatimes.com",
    "indiatoday.in", "theprint.in", "scroll.in", "thewire.in",
    "livelaw.in", "barandbench.com", "theguardian.com", "aljazeera.com",
    "nytimes.com", "washingtonpost.com","toi.com"
}

LOW = {
    "theonion.com", "infowars.com", "naturalnews.com", "beforeitsnews.com",
    "worldnewsdailyreport.com", "yournewswire.com",
    # Not news sources at all — code hosts, forums, and meme/parody pages
    # should never register as corroborating evidence for a factual claim,
    # however closely their text happens to match the claim.
    "github.com", "gist.github.com", "stackoverflow.com", "reddit.com",
    "quora.com", "pinterest.com", "meme.com", "knowyourmeme.com",
    "9gag.com", "imgur.com",
}


def get_domain(url):
    url = url.strip()
    if "//" not in url:
        url = "https://" + url
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def check_credibility(url):
    """Return {'domain', 'rating', 'note'}. Rating: HIGH, LOW or UNKNOWN."""
    if not url or not url.strip():
        return None
    domain = get_domain(url)
    if any(domain == d or domain.endswith("." + d) for d in HIGH):
        return {"domain": domain, "rating": "HIGH",
                "note": "Listed as a generally reliable source."}
    if any(domain == d or domain.endswith("." + d) for d in LOW):
        return {"domain": domain, "rating": "LOW",
                "note": "Listed as an unreliable or satire source."}
    return {"domain": domain, "rating": "UNKNOWN",
            "note": "Not in our list. This does not mean it is unreliable."}