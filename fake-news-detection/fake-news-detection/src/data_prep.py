"""Step 1-2: load WELFake, clean it, report statistics and create the 70/15/15 split.

Run:  python -m src.data_prep
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as C
from src.text_cleaning import heavy_clean, light_clean, strip_publisher_tags


def _detect_fake_label(df: pd.DataFrame) -> int:
    """Return the raw label value that means FAKE in this file."""
    if C.WELFAKE_LABEL_CONVENTION == "0=fake":
        return 0
    if C.WELFAKE_LABEL_CONVENTION == "1=fake":
        return 1
    reuters = df["text"].str.contains(r"\(Reuters\)", regex=True, na=False)
    rate = reuters.groupby(df["label"]).mean()
    real_label = int(rate.idxmax())          # label with most Reuters tags = real
    fake_label = 1 - real_label
    print(f"[label check] share of '(Reuters)' per raw label: {rate.round(3).to_dict()}")
    print(f"[label check] -> raw label {fake_label} treated as FAKE, {real_label} as REAL")
    return fake_label


def load_welfake(path=C.WELFAKE_CSV) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    df = df[[c for c in df.columns if c in ("title", "text", "label")]]
    stats = {"raw_rows": int(len(df))}

    fake_label = _detect_fake_label(df)
    # Convert to the project convention: 1 = REAL, 0 = FAKE
    df["label"] = (df["label"] != fake_label).astype(int)
    stats["raw_class_counts"] = {C.LABEL_NAMES[k]: int(v) for k, v in df["label"].value_counts().items()}

    # 1) empty title or text
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    empty = (df["title"] == "") | (df["text"] == "")
    stats["removed_empty"] = int(empty.sum())
    df = df[~empty]

    # 2) exact duplicates (same title + text). Drop any article that appears
    #    with BOTH labels, since we cannot know which one is right.
    before = len(df)
    conflict = df.groupby(["title", "text"])["label"].transform("nunique") > 1
    df = df[~conflict].drop_duplicates(subset=["title", "text"])
    stats["removed_duplicates"] = int(before - len(df))

    # 3) strip publisher tags, then drop articles that became too short
    df["title"] = df["title"].map(strip_publisher_tags)
    df["text"] = df["text"].map(strip_publisher_tags)
    short = (df["title"].str.split().str.len() < 2) | (df["text"].str.split().str.len() < 5)
    stats["removed_too_short"] = int(short.sum())
    df = df[~short].reset_index(drop=True)

    # Pre-compute both cleaned versions once
    for col in ("title", "text"):
        df[f"{col}_tfidf"] = df[col].map(heavy_clean)
        df[f"{col}_bert"] = df[col].map(light_clean)

    stats["clean_rows"] = int(len(df))
    stats["clean_class_counts"] = {C.LABEL_NAMES[k]: int(v) for k, v in df["label"].value_counts().items()}
    stats["title_words_mean"] = float(df["title"].str.split().str.len().mean())
    stats["text_words_mean"] = float(df["text"].str.split().str.len().mean())
    stats["text_words_median"] = float(df["text"].str.split().str.len().median())
    return df, stats


def split(df: pd.DataFrame):
    train, temp = train_test_split(df, test_size=C.TEST_SIZE + C.VAL_SIZE,
                                   stratify=df["label"], random_state=C.SEED)
    rel_test = C.TEST_SIZE / (C.TEST_SIZE + C.VAL_SIZE)
    val, test = train_test_split(temp, test_size=rel_test,
                                 stratify=temp["label"], random_state=C.SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def eda_figures(df: pd.DataFrame):
    colors = {"Fake": "#E4572E", "Real": "#2E86AB"}
    names = df["label"].map(C.LABEL_NAMES)

    fig, ax = plt.subplots(figsize=(5, 4))
    counts = names.value_counts()
    ax.bar(counts.index, counts.values, color=[colors[k] for k in counts.index])
    ax.set_title("Class balance after cleaning")
    ax.set_ylabel("Articles")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "eda_class_balance.png", dpi=150); plt.close(fig)

    for col, cap, fname in (("title", 40, "eda_title_length.png"), ("text", 2000, "eda_text_length.png")):
        fig, ax = plt.subplots(figsize=(6, 4))
        lengths = df[col].str.split().str.len().clip(upper=cap)
        for lab in ("Fake", "Real"):
            ax.hist(lengths[names == lab], bins=40, alpha=0.6, label=lab, color=colors[lab])
        ax.set_title(f"{'Headline' if col == 'title' else 'Article'} length (words, capped at {cap})")
        ax.set_xlabel("Words"); ax.set_ylabel("Articles"); ax.legend()
        fig.tight_layout(); fig.savefig(C.FIGURES_DIR / fname, dpi=150); plt.close(fig)


def main():
    if not C.WELFAKE_CSV.exists():
        raise SystemExit(f"Dataset not found at {C.WELFAKE_CSV}. See README.md -> 'Get the data'.")
    df, stats = load_welfake()
    train, val, test = split(df)
    stats["split_sizes"] = {"train": len(train), "val": len(val), "test": len(test)}

    train.to_csv(C.TRAIN_CSV, index=False)
    val.to_csv(C.VAL_CSV, index=False)
    test.to_csv(C.TEST_CSV, index=False)
    eda_figures(df)

    with open(C.RESULTS_DIR / "dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
