"""Collect all experiment results into one table and draw the comparison charts.

Answers RQ1 (classical vs transformer) and RQ2 (headline vs full text).
Run:  python -m src.evaluate
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

COLS = ["experiment", "model_name", "setting", "accuracy", "macro_f1",
        "roc_auc", "fake_precision", "fake_recall", "fake_f1",
        "real_precision", "real_recall", "real_f1"]


def load_results() -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(C.RESULTS_DIR.glob("E[0-9]_*.json"))]
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows)
    df["order"] = df["experiment"].str[1:].astype(int)
    return df.sort_values("order").drop(columns="order").reset_index(drop=True)


def headline_vs_fulltext(df: pd.DataFrame) -> pd.DataFrame:
    piv = df.pivot_table(index="model_name", columns="setting", values="macro_f1")
    piv = piv.reindex([m for m in C.MODEL_DISPLAY_NAMES.values() if m in piv.index])
    if {"headline", "fulltext"} <= set(piv.columns):
        piv["difference (full - headline)"] = piv["fulltext"] - piv["headline"]
    return piv


def plot_comparison(df: pd.DataFrame):
    piv = df.pivot_table(index="model_name", columns="setting", values="macro_f1")
    piv = piv.reindex([m for m in C.MODEL_DISPLAY_NAMES.values() if m in piv.index])
    x = np.arange(len(piv))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (setting, color) in enumerate((("headline", "#F18F01"), ("fulltext", "#2E86AB"))):
        if setting not in piv:
            continue
        vals = piv[setting].values
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label="Headline only" if setting == "headline" else "Full text",
                      color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, piv.index)
    ax.set_ylabel("Macro-F1 (test set)")
    ax.set_ylim(max(0, np.nanmin(piv.values) - 0.1), 1.0)
    ax.set_title("Headline vs full text: macro-F1 for each model")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "headline_vs_fulltext.png", dpi=150); plt.close(fig)


def main():
    df = load_results()
    if df.empty:
        raise SystemExit("No experiment results found. Run train_tfidf / train_distilbert first.")
    table = df[COLS].round(4)
    table.to_csv(C.RESULTS_DIR / "results_table.csv", index=False)
    hv = headline_vs_fulltext(df).round(4)
    hv.to_csv(C.RESULTS_DIR / "headline_vs_fulltext.csv")
    plot_comparison(df)

    base = df[(df.model == "nb") & (df.setting == "fulltext")]
    if not base.empty:
        b = base["macro_f1"].iloc[0]
        df["gain_vs_baseline"] = df["macro_f1"] - b
        df[["experiment", "model_name", "setting", "macro_f1", "gain_vs_baseline"]].round(4) \
            .to_csv(C.RESULTS_DIR / "gain_vs_baseline.csv", index=False)

    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print("\nHeadline vs full text (macro-F1):\n", hv)
    best = df.loc[df["macro_f1"].idxmax()]
    print(f"\nBest experiment: {best.experiment} {best.model_name} ({best.setting}) macro-F1={best.macro_f1:.4f}")


if __name__ == "__main__":
    main()
