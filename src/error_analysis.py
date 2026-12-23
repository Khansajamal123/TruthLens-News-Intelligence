"""RQ3: which articles are misclassified and why?

Picks ~50 misclassified test articles from the chosen experiment (default: the
best one), adds automatic hints for each, and writes a CSV you then read and
label by hand in the `manual_category` column.

The automatic hints are only a starting point for the manual review described
in the proposal; they are not a substitute for reading the articles.

Run:  python -m src.error_analysis            # best experiment
      python -m src.error_analysis --exp E4
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config as C
from src.evaluate import load_results

EMOTIONAL = re.compile(r"\b(shocking|outrage|destroy|disaster|horrific|slams?|blasts?|furious|"
                       r"unbelievable|insane|disgusting|terrifying|bombshell|humiliat\w*|breaking)\b", re.I)
SATIRE = re.compile(r"\b(satire|parody|onion|lol|haha|sarcas\w*)\b", re.I)


def hint(row) -> str:
    words = len(str(row["text"]).split())
    title = str(row["title"])
    emo = len(EMOTIONAL.findall(title + " " + str(row["text"])[:1500]))
    caps = sum(w.isupper() and len(w) > 2 for w in title.split())
    tags = []
    if words < 80:
        tags.append("very short text")
    if SATIRE.search(title + " " + str(row["text"])[:1500]):
        tags.append("possible satire")
    if row["label"] == 1 and (emo >= 2 or caps >= 2 or "!" in title):
        tags.append("real news with emotional / sensational language")
    if row["label"] == 0 and emo == 0 and caps == 0 and "!" not in title:
        tags.append("fake news written in neutral style")
    if 0.4 <= row["proba_real"] <= 0.6:
        tags.append("model unsure (prob 0.4-0.6)")
    return "; ".join(tags) or "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=None, help="Experiment ID, e.g. E8. Default: best macro-F1")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()

    res = load_results()
    if a.exp:
        candidates = res[res.experiment == a.exp]
    else:   # best experiment that actually has errors to analyse
        candidates = res[res.macro_f1 < 1.0].sort_values("macro_f1", ascending=False)
    if candidates.empty:
        raise SystemExit("No experiment with misclassified articles found.")
    row = candidates.iloc[0]
    pred_file = C.RESULTS_DIR / f"pred_{row.experiment}_{row.model}_{row.setting}.csv"
    pred = pd.read_csv(pred_file)
    wrong = pred[pred.label != pred.pred].copy()
    print(f"{row.experiment} {row.model_name} ({row.setting}): {len(wrong)} of {len(pred)} test articles misclassified")
    if wrong.empty:
        raise SystemExit("No misclassified articles in this experiment - pick another with --exp.")

    wrong["error_type"] = wrong.apply(lambda r: "False Real (fake predicted as real)" if r.label == 0
                                      else "False Fake (real predicted as fake)", axis=1)
    wrong["confidence"] = wrong["proba_real"].where(wrong.pred == 1, 1 - wrong["proba_real"])
    wrong["text_words"] = wrong["text"].astype(str).str.split().str.len()
    wrong["auto_hint"] = wrong.apply(hint, axis=1)
    wrong["manual_category"] = ""      # <- fill in by hand while reading

    # Balanced sample of both error types, most confident mistakes first
    half = a.n // 2
    sample = pd.concat([g.sort_values("confidence", ascending=False).head(half)
                        for _, g in wrong.groupby("error_type")])
    sample["text_preview"] = sample["text"].astype(str).str[:600]
    cols = ["error_type", "confidence", "text_words", "auto_hint", "manual_category", "title", "text_preview"]
    sample[cols].to_csv(C.RESULTS_DIR / "error_analysis_sample.csv", index=False)

    # Summary of hints over ALL errors
    hints = wrong["auto_hint"].str.split("; ").explode().value_counts()
    hints.to_csv(C.RESULTS_DIR / "error_hint_counts.csv", header=["count"])
    fig, ax = plt.subplots(figsize=(7, 4))
    hints.sort_values().plot.barh(ax=ax, color="#6C5B7B")
    ax.set_title(f"Automatic hints over all errors - {row.experiment} {row.model_name} ({row.setting})", fontsize=9)
    ax.set_xlabel("Misclassified articles")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "error_hints.png", dpi=150); plt.close(fig)

    # Length effect: error rate by article length bucket (useful for "very short text")
    pred["bucket"] = pd.cut(pred["text"].astype(str).str.split().str.len(),
                            [0, 80, 200, 400, 800, 100_000], labels=["<80", "80-200", "200-400", "400-800", "800+"])
    rate = pred.assign(err=pred.label != pred.pred).groupby("bucket", observed=False)["err"].mean()
    rate.to_csv(C.RESULTS_DIR / "error_rate_by_length.csv", header=["error_rate"])
    print(hints.to_string())
    print("\nWrote error_analysis_sample.csv - read the articles and fill in 'manual_category'.")


if __name__ == "__main__":
    main()
