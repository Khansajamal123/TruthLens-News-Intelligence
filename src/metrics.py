"""Metric helpers shared by all experiments so every model is scored the same way."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from src import config as C


def compute_metrics(y_true, y_pred, proba_real=None) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    try:
        roc_auc = float(roc_auc_score(y_true, proba_real)) if proba_real is not None else None
    except ValueError:
        roc_auc = None
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "roc_auc": roc_auc,
        "fake_precision": float(p[0]), "fake_recall": float(r[0]), "fake_f1": float(f[0]),
        "real_precision": float(p[1]), "real_recall": float(r[1]), "real_f1": float(f[1]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def save_experiment(model_key: str, setting: str, metrics: dict, extra: dict | None = None):
    exp_id = C.EXPERIMENT_IDS[(model_key, setting)]
    record = {"experiment": exp_id, "model": model_key,
              "model_name": C.MODEL_DISPLAY_NAMES[model_key], "setting": setting,
              **metrics, **(extra or {})}
    with open(C.RESULTS_DIR / f"{exp_id}_{model_key}_{setting}.json", "w") as f:
        json.dump(record, f, indent=2)
    plot_confusion(np.array(metrics["confusion_matrix"]),
                   f"{exp_id}: {C.MODEL_DISPLAY_NAMES[model_key]} ({setting})",
                   C.FIGURES_DIR / f"cm_{exp_id}_{model_key}_{setting}.png")
    return record


def save_predictions(model_key: str, setting: str, test_df: pd.DataFrame, y_pred, proba_real):
    """Per-article predictions, used later for error analysis."""
    exp_id = C.EXPERIMENT_IDS[(model_key, setting)]
    out = pd.DataFrame({
        "title": test_df["title"].values,
        "text": test_df["text"].values,
        "label": test_df["label"].values,
        "pred": np.asarray(y_pred),
        "proba_real": np.asarray(proba_real),
    })
    out.to_csv(C.RESULTS_DIR / f"pred_{exp_id}_{model_key}_{setting}.csv", index=False)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Fake", "Real"]); ax.set_yticks([0, 1], ["Fake", "Real"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, fontsize=9)
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
