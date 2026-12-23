import os
import re
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import json

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.predictor import available_models, load_model

MODEL_CACHE = {}
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
URDU_RE = re.compile(r"[\u0600-\u06ff]")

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
        "notice": "These language and topic indicators are lightweight heuristics, not trained classifiers.",
    }


def _fact_checks(text: str) -> dict:
    api_key = os.getenv("GOOGLE_FACT_CHECK_API_KEY")
    if not api_key:
        return {
            "status": "not_configured",
            "items": [],
            "message": "External fact-check search is not configured. This analysis is not a fact-check.",
        }
    query = " ".join(text.split())[:600]
    endpoint = "https://factchecktools.googleapis.com/v1alpha1/claims:search?"
    try:
        with urlopen(endpoint + urlencode({"query": query, "key": api_key, "pageSize": 5}), timeout=6) as response:
            data = json.loads(response.read(1_000_000))
    except (OSError, ValueError, TimeoutError) as exc:
        return {"status": "unavailable", "items": [], "message": f"Fact-check provider unavailable: {exc}"}
    claims = data.get("claims", [])
    return {
        "status": "results" if claims else "no_matches",
        "items": [
            {
                "claim": item.get("text", ""),
                "publisher": item.get("claimant", ""),
                "url": (item.get("claimReview") or [{}])[0].get("url", ""),
                "rating": (item.get("claimReview") or [{}])[0].get("textualRating", ""),
            }
            for item in claims
        ],
        "message": "External fact-check search results; these are separate from the model prediction.",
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
    return [
        {
            "id": model_id,
            "label": info["label"],
            "kind": info["kind"],
            "setting": info["setting"],
            "macro_f1": info.get("macro_f1"),
        }
        for model_id, info in available_models().items()
    ]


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
    if language == "ur":
        raise HTTPException(
            status_code=503,
            detail="Urdu was detected, but this workspace has no Urdu-trained misinformation model. "
                   "No English model was applied to Urdu text.",
        )

    models = available_models()
    candidates = {
        model_id: info for model_id, info in models.items()
        if info["setting"] == setting
    }
    if requested_model:
        if requested_model not in candidates:
            raise HTTPException(status_code=400, detail="Choose a trained model that supports this input type.")
        model_id = requested_model
    else:
        if not candidates:
            raise HTTPException(
                status_code=503,
                detail="No trained model is available for this input type. Add the dataset and train the project first.",
            )
        model_id = max(
            candidates,
            key=lambda key: candidates[key].get("macro_f1") if candidates[key].get("macro_f1") is not None else -1,
        )

    model_info = models[model_id]
    if model_id not in MODEL_CACHE:
        MODEL_CACHE[model_id] = load_model(model_info)
    model = MODEL_CACHE[model_id]
    text_to_classify = headline if setting == "headline" else content
    prediction = model.predict(text_to_classify, model_id)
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
        "prediction": "Likely reliable style" if prediction.label == "Real" else "Potentially misleading style",
        "model_label": prediction.label,
        "probability_real": prediction.proba_real,
        "confidence": prediction.confidence,
        "model": {"id": model_id, "label": model_info["label"], "setting": setting},
        "explanations": [
            {"term": term, "contribution": score}
            for term, score in prediction.top_features
        ],
        "word_scores": prediction.word_scores,
        "signals": signals,
        "language": {"code": language, "detected": detected},
        "source": {
            "url": source_url,
            "domain": domain,
            "reputation_status": domain_status,
            "note": "A domain label is not an endorsement or verification of article claims.",
        },
        "duplicate": _duplicate(content, headline, prior_analyses),
        "external_evidence": _fact_checks(combined),
        "limitation": "This model identifies patterns learned from its training data. It does not determine truth.",
    }
