"""Loads the saved models and makes predictions + word-level explanations for the GUI."""
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C                                  # noqa: E402


@dataclass
class Prediction:
    label: str                 # "Real" / "Fake"
    proba_real: float
    model_id: str
    word_scores: dict = field(default_factory=dict)   # word -> score (+ real, - fake)
    top_features: list = field(default_factory=list)  # [(feature, score)]

    @property
    def confidence(self) -> float:
        return self.proba_real if self.label == "Real" else 1 - self.proba_real


def available_models() -> dict:
    """model_id -> info for every model found in models/."""
    found = {}
    for key in ("nb", "lr", "svm"):
        for setting in C.INPUT_SETTINGS:
            p = C.MODELS_DIR / f"tfidf_{key}_{setting}.joblib"
            if p.exists():
                found[f"{key}_{setting}"] = {"kind": "tfidf", "key": key, "setting": setting, "path": p}
    for setting in C.INPUT_SETTINGS:
        p = C.MODELS_DIR / f"distilbert_{setting}"
        if (p / "config.json").exists():
            found[f"distilbert_{setting}"] = {"kind": "bert", "key": "distilbert", "setting": setting, "path": p}
    # attach test scores so the GUI can show / sort by them
    for mid, info in found.items():
        exp = C.EXPERIMENT_IDS[(info["key"], info["setting"])]
        f = C.RESULTS_DIR / f"{exp}_{info['key']}_{info['setting']}.json"
        info["experiment"] = exp
        info["macro_f1"] = json.loads(f.read_text())["macro_f1"] if f.exists() else None
        info["label"] = (f"{exp} · {C.MODEL_DISPLAY_NAMES[info['key']]} · "
                         f"{'Headline' if info['setting'] == 'headline' else 'Full text'}")
    return found


def model_label(info: dict) -> str:
    score = f"  (test macro-F1 {info['macro_f1']:.3f})" if info.get("macro_f1") is not None else ""
    return info["label"] + score


class TfidfModel:
    def __init__(self, path: Path):
        import joblib
        b = joblib.load(path)
        self.pipe = b["pipeline"]
        self.key = b["model_key"]
        self.vec = self.pipe.named_steps["tfidf"]
        lin = b["linear_model"]
        names = self.vec.get_feature_names_out()
        if self.key == "nb":   # log-probability ratio of the two classes
            w = lin.feature_log_prob_[1] - lin.feature_log_prob_[0]
        else:                  # LR / SVM weights (positive -> real)
            w = lin.coef_.ravel()
        self.weights = w
        self.names = names

    def predict(self, raw_text: str, model_id: str, explain: bool = True) -> Prediction:
        from src.text_cleaning import heavy_clean

        clean = heavy_clean(raw_text)
        proba_real = float(self.pipe.predict_proba([clean])[0, 1])
        feats = []
        if explain:
            x = self.vec.transform([clean])
            idx = x.indices
            contrib = x.data * self.weights[idx]
            feats = sorted(zip(self.names[idx], contrib), key=lambda t: abs(t[1]), reverse=True)
        word_scores = {f: float(s) for f, s in feats if " " not in f}
        return Prediction("Real" if proba_real >= 0.5 else "Fake", proba_real, model_id,
                          word_scores=word_scores, top_features=[(f, float(s)) for f, s in feats[:15]])


class BertModel:
    def __init__(self, path: Path, setting: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.max_len = C.BERT_MAX_LEN[setting]
        self.setting = setting

    def _proba(self, texts):
        with self.torch.no_grad():
            enc = self.tok(texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
            return self.torch.softmax(self.model(**enc).logits, -1)[:, 1].numpy()

    def predict(self, raw_text: str, model_id: str, explain: bool = True) -> Prediction:
        from src.text_cleaning import light_clean

        text = light_clean(raw_text)
        p = float(self._proba([text])[0])
        word_scores = {}
        # Leave-one-word-out explanation: cheap enough for headlines
        words = text.split()
        if explain and self.setting == "headline" and 1 < len(words) <= 40:
            variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
            drops = p - self._proba(variants)          # >0: word pushed towards REAL
            for w, d in zip(words, drops):
                k = re.sub(r"[^a-z]", "", w.lower())
                if k:
                    word_scores[k] = word_scores.get(k, 0) + float(d)
        top = sorted(word_scores.items(), key=lambda t: abs(t[1]), reverse=True)[:15]
        return Prediction("Real" if p >= 0.5 else "Fake", p, model_id, word_scores, top)


def load_model(info: dict):
    if info["kind"] == "tfidf":
        return TfidfModel(info["path"])
    return BertModel(info["path"], info["setting"])


def highlight_html(raw_text: str, word_scores: dict, max_chars: int = 4000) -> str:
    """Colour every word by its contribution: blue = towards Real, red = towards Fake."""
    import html
    text = raw_text[:max_chars]
    if not word_scores:
        return html.escape(text)
    scale = max(abs(v) for v in word_scores.values()) or 1.0
    out = []
    for token in re.split(r"(\s+)", text):
        key = re.sub(r"[^a-z]", "", token.lower())
        s = word_scores.get(key)
        esc = html.escape(token)
        if s is None or abs(s) < 0.05 * scale:
            out.append(esc)
            continue
        a = min(0.85, 0.15 + 0.7 * abs(s) / scale)
        rgb = "46,134,171" if s > 0 else "228,87,46"
        out.append(f'<span title="{s:+.3f}" style="background:rgba({rgb},{a:.2f});'
                   f'border-radius:4px;padding:1px 3px">{esc}</span>')
    suffix = " …" if len(raw_text) > max_chars else ""
    return "".join(out) + suffix
