"""Generalisation check: test the best TF-IDF model (and DistilBERT if trained)
on the ISOT Fake News dataset, after removing articles that also appear in WELFake.

Run:  python -m src.isot_check
"""
import json

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.metrics import compute_metrics, plot_confusion
from src.text_cleaning import heavy_clean, light_clean, strip_publisher_tags


def _key(s: pd.Series) -> pd.Series:
    """Normalised key used to find the same article in both datasets."""
    return s.fillna("").astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True).str[:200]


def load_isot_without_overlap() -> tuple[pd.DataFrame, dict]:
    real = pd.read_csv(C.ISOT_TRUE_CSV).assign(label=1)
    fake = pd.read_csv(C.ISOT_FAKE_CSV).assign(label=0)
    df = pd.concat([real, fake], ignore_index=True)[["title", "text", "label"]]
    stats = {"isot_raw_rows": int(len(df))}
    df = df.dropna()
    df = df[(df.title.str.strip() != "") & (df.text.str.strip() != "")]
    df = df.drop_duplicates(subset=["title", "text"])

    # Overlap with WELFake (raw file, so nothing is missed)
    wel = pd.read_csv(C.WELFAKE_CSV, usecols=["title", "text"])
    wel_title_keys = set(_key(wel["title"]))
    wel_text_keys = set(_key(wel["text"].map(strip_publisher_tags)))
    overlap = _key(df["title"]).isin(wel_title_keys) | _key(df["text"].map(strip_publisher_tags)).isin(wel_text_keys)
    stats["isot_overlap_removed"] = int(overlap.sum())
    df = df[~overlap].copy()

    df["title"] = df["title"].map(strip_publisher_tags)
    df["text"] = df["text"].map(strip_publisher_tags)
    for col in ("title", "text"):
        df[f"{col}_tfidf"] = df[col].map(heavy_clean)
        df[f"{col}_bert"] = df[col].map(light_clean)
    stats["isot_rows_after"] = int(len(df))
    stats["isot_class_counts"] = {C.LABEL_NAMES[k]: int(v) for k, v in df.label.value_counts().items()}
    return df.reset_index(drop=True), stats


def main():
    for p in (C.ISOT_TRUE_CSV, C.ISOT_FAKE_CSV, C.WELFAKE_CSV):
        if not p.exists():
            raise SystemExit(f"Missing {p}. See README.md -> 'Get the data'.")
    df, stats = load_isot_without_overlap()
    df.to_csv(C.ISOT_CLEAN_CSV, index=False)
    print(json.dumps(stats, indent=2))
    if len(df) == 0:
        raise SystemExit("Every ISOT article overlaps with WELFake - nothing left to test on.")

    from src.evaluate import load_results
    res = load_results()
    out = {"stats": stats, "results": []}

    # Best TF-IDF experiment per setting
    tf = res[res.model != "distilbert"]
    for setting, grp in tf.groupby("setting"):
        best = grp.loc[grp.macro_f1.idxmax()]
        bundle = joblib.load(C.MODELS_DIR / f"tfidf_{best.model}_{setting}.joblib")
        X = df[f"{C.INPUT_SETTINGS[setting]}_tfidf"].fillna("")
        y_pred = bundle["pipeline"].predict(X)
        m = compute_metrics(df.label.values, y_pred, bundle["pipeline"].predict_proba(X)[:, 1])
        out["results"].append({"model": best.model_name, "setting": setting,
                               "welfake_macro_f1": float(best.macro_f1), "isot_macro_f1": m["macro_f1"], **m})
        plot_confusion(np.array(m["confusion_matrix"]), f"ISOT: {best.model_name} ({setting})",
                       C.FIGURES_DIR / f"cm_isot_{best.model}_{setting}.png")

    # DistilBERT, if a trained model exists
    for setting in C.INPUT_SETTINGS:
        mdir = C.MODELS_DIR / f"distilbert_{setting}"
        if not mdir.exists():
            continue
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mdir)
        model = AutoModelForSequenceClassification.from_pretrained(mdir).eval()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(dev)
        texts = df[f"{C.INPUT_SETTINGS[setting]}_bert"].fillna("").astype(str).tolist()
        preds = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                enc = tok(texts[i:i + 64], truncation=True, max_length=C.BERT_MAX_LEN[setting],
                          padding=True, return_tensors="pt").to(dev)
                preds.extend(model(**enc).logits.argmax(-1).cpu().tolist())
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                enc = tok(texts[i:i + 64], truncation=True, max_length=C.BERT_MAX_LEN[setting],
                          padding=True, return_tensors="pt").to(dev)
                logits = model(**enc).logits
                probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        m = compute_metrics(df.label.values, preds, probs)
        wf = res[(res.model == "distilbert") & (res.setting == setting)]
        out["results"].append({"model": "DistilBERT", "setting": setting,
                               "welfake_macro_f1": float(wf.macro_f1.iloc[0]) if len(wf) else None,
                               "isot_macro_f1": m["macro_f1"], **m})
        plot_confusion(np.array(m["confusion_matrix"]), f"ISOT: DistilBERT ({setting})",
                       C.FIGURES_DIR / f"cm_isot_distilbert_{setting}.png")

    with open(C.RESULTS_DIR / "isot_generalisation.json", "w") as f:
        json.dump(out, f, indent=2)
    print(pd.DataFrame(out["results"])[["model", "setting", "welfake_macro_f1", "isot_macro_f1"]].round(4))


if __name__ == "__main__":
    main()
