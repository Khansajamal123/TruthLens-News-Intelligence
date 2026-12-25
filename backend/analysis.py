import re

from fastapi import HTTPException

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
URDU_RE = re.compile(r"[\u0600-\u06ff]")
HEURISTIC_MODEL_ID = "free_heuristics"

CLICKBAIT = {"shocking", "unbelievable", "secret", "exposed", "you won't believe", "must see"}
EMOTIONAL = {"outrage", "terrifying", "disaster", "furious", "bombshell", "shocking", "destroy"}
POSITIVE = {"good", "success", "confirmed", "improved", "benefit", "positive", "safe"}
NEGATIVE = {"fake", "false", "danger", "crisis", "fraud", "scam", "disaster", "shocking"}
TOPICS = {
    "Politics": {"government", "minister", "election", "president", "parliament", "policy"},
    "Health": {"health", "doctor", "hospital", "vaccine", "disease", "patient"},
    "Technology": {"technology", "software", "artificial", "intelligence", "computer", "internet"},
    "Sports": {"sports", "team", "match", "player", "league", "tournament"},
    "Economy": {"economy", "market", "inflation", "bank", "business", "jobs"},
    "International affairs": {"country", "international", "world", "war", "diplomatic", "border"},
}
KNOWN_DOMAINS = {"reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "factcheck.org", "fullfact.org"}

def detect_language(text: str) -> str:
    return "ur" if URDU_RE.search(text) else "en"


def _signals(text: str, headline: str) -> dict:
    normalized = text.lower()
    tokens = set(WORD_RE.findall(normalized))
    clickbait_hits = [term for term in sorted(CLICKBAIT) if term in normalized]
    emotional_hits = sorted(tokens & EMOTIONAL)
    sentiment_score = len(tokens & POSITIVE) - len(tokens & NEGATIVE)
    sentiment = "positive" if sentiment_score > 0 else "negative" if sentiment_score < 0 else "neutral"
    topic_scores = {name: len(tokens & words) for name, words in TOPICS.items()}
    topic = max(topic_scores, key=topic_scores.get) if max(topic_scores.values(), default=0) else "Unclassified"
    head_tokens = set(WORD_RE.findall(headline.lower()))
    body_tokens = set(WORD_RE.findall(text.lower()))
    overlap = len(head_tokens & body_tokens) / max(1, len(head_tokens)) if headline and text else None
    return {
        "sentiment": {"label": sentiment, "method": "lexicon signal", "score": sentiment_score},
        "sensationalism": {"flagged": bool(emotional_hits), "terms": emotional_hits, "method": "lexicon signal"},
        "clickbait": {"flagged": bool(clickbait_hits), "terms": clickbait_hits, "method": "lexicon signal"},
        "topic": {"label": topic, "method": "keyword signal"},
        "headline_body_overlap": {
            "score": round(overlap, 3) if overlap is not None else None,
            "note": "Lexical overlap only; this does not verify factual consistency.",
        },
        "notice": "These keyword and language indicators are simple heuristics. They do not identify misinformation or determine truth.",
    }


def _duplicate(content: str, headline: str, previous: list[dict]) -> dict:
    candidate = set(WORD_RE.findall(f"{headline} {content}".lower()))
    best_score, best_id = 0.0, None
    for row in previous:
        prior = set(WORD_RE.findall(f"{row['headline']} {row['content']}".lower()))
        if not candidate or not prior:
            continue
        score = len(candidate & prior) / len(candidate | prior)
        if score > best_score:
            best_score, best_id = score, row["id"]
    return {
        "similar": best_score >= 0.75,
        "similarity": round(best_score, 3),
        "analysis_id": best_id if best_score >= 0.75 else None,
        "scope": "your saved analysis history",
    }


def available_model_list() -> list[dict]:
    return []


def analyze_text(
    content: str,
    headline: str,
    setting: str,
    language: str,
    requested_model: str | None,
    prior_analyses: list[dict],
    source_url: str,
) -> dict:
    detected = detect_language(f"{headline} {content}")
    language = detected if language == "auto" else language
    if detected == "ur":
        raise HTTPException(
            status_code=503,
            detail="The free keyword heuristics are English-only. Urdu text was not analyzed.",
        )
    if requested_model:
        raise HTTPException(
            status_code=400,
            detail="Trained classifiers are disabled. This deployment provides free heuristic signals only.",
        )

    combined = f"{headline} {content}".strip()
    signals = _signals(combined, headline)
    domain = ""
    if source_url:
        from urllib.parse import urlsplit
        domain = (urlsplit(source_url).hostname or "").lower()
        if domain.startswith("www."):
            domain = domain[4:]
    domain_status = "recognized_reference_domain" if domain in KNOWN_DOMAINS else "not_assessed"
    return {
        "prediction": "Heuristic signals only",
        "model_label": None,
        "probability_real": None,
        "confidence": None,
        "model": {
            "id": HEURISTIC_MODEL_ID,
            "label": "Free heuristic signals · no classifier",
            "setting": setting,
            "kind": "heuristic",
        },
        "explanations": [],
        "word_scores": {},
        "signals": signals,
        "language": {"code": language, "detected": detected},
        "source": {
            "url": source_url,
            "domain": domain,
            "reputation_status": domain_status,
            "note": "A domain label is not an endorsement or verification of article claims.",
        },
        "duplicate": _duplicate(content, headline, prior_analyses),
        "external_evidence": {
            "status": "disabled",
            "items": [],
            "message": "External fact-check searches are disabled in free mode. No claim verification was performed.",
        },
        "limitation": (
            "Free heuristic mode uses simple English word lists and text patterns only. It does not "
            "classify stories as true or false, verify facts, or contact a paid inference provider."
        ),
    }
