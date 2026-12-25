import json
import math
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import HTTPException

MODEL_ID = "hamzab/roberta-fake-news-classification"
MODEL_KEY = "hf_roberta_fulltext"
MODEL_LABEL = "Hugging Face RoBERTa · English · Full article"
INFERENCE_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_ID}"


def classify_news(headline: str, content: str, token: str) -> dict:
    if not token.strip():
        raise HTTPException(
            status_code=503,
            detail="Hosted inference is not configured. Add HF_TOKEN to the Vercel project settings.",
        )

    model_input = f"<title> {headline.strip()} <content> {content.strip()} <end>"
    request = Request(
        INFERENCE_URL,
        data=json.dumps({"inputs": model_input, "parameters": {"top_k": 2}}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=25) as response:
            payload = json.loads(response.read(1_000_000).decode("utf-8"))
    except HTTPError as exc:
        if exc.code in (401, 403):
            detail = "Hugging Face rejected HF_TOKEN. Check that it permits Inference Providers."
        elif exc.code in (402, 429):
            detail = "Hugging Face usage quota or billing limit was reached. Check provider usage."
        elif exc.code == 503:
            detail = "The hosted model is loading or temporarily unavailable. Try again shortly."
        else:
            detail = f"Hugging Face inference failed with HTTP {exc.code}."
        raise HTTPException(status_code=502 if exc.code not in (402, 429, 503) else 503, detail=detail) from exc
    except (URLError, TimeoutError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Hugging Face inference is unreachable. Try again shortly.",
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Hugging Face returned an unreadable inference response.",
        ) from exc

    if isinstance(payload, dict) and "error" in payload:
        if "loading" in str(payload["error"]).lower():
            raise HTTPException(
                status_code=503,
                detail="The hosted model is loading. Try again shortly.",
            )
        raise HTTPException(status_code=502, detail="Hugging Face returned a model error.")

    if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], list):
        payload = payload[0]
    if not isinstance(payload, list):
        raise HTTPException(status_code=502, detail="Hugging Face returned an unexpected response.")

    label_names = {
        "FAKE": "Fake",
        "TRUE": "Real",
        "REAL": "Real",
        "LABEL_0": "Fake",
        "LABEL_1": "Real",
    }
    scores = {}
    for item in payload:
        if not isinstance(item, dict):
            raise HTTPException(status_code=502, detail="Hugging Face returned an unexpected response.")
        label = label_names.get(str(item.get("label", "")).strip().upper())
        score = item.get("score")
        if (
            label is None
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise HTTPException(status_code=502, detail="Hugging Face returned invalid class scores.")
        scores[label] = float(score)

    if set(scores) != {"Fake", "Real"}:
        raise HTTPException(status_code=502, detail="Hugging Face did not return both news classes.")

    probability_real = scores["Real"]
    return {
        "label": "Real" if probability_real >= 0.5 else "Fake",
        "probability_real": probability_real,
    }
