import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd                 # noqa: E402
import plotly.express as px         # noqa: E402
import streamlit as st              # noqa: E402

from src import config as C         # noqa: E402
from ui import hero, setup, warn_if_sample_results  # noqa: E402

setup("Dataset Explorer", "🗂️")
hero("Dataset Explorer", "WELFake after cleaning: duplicates and empty rows removed, publisher tags stripped, "
     "stratified 70 / 15 / 15 split.")
warn_if_sample_results()

sf = C.RESULTS_DIR / "dataset_stats.json"
if not sf.exists():
    st.warning("Run `python -m src.data_prep` first.")
    st.stop()
s = json.loads(sf.read_text())

a, b, c, d = st.columns(4)
a.metric("Raw articles", f"{s['raw_rows']:,}")
b.metric("After cleaning", f"{s['clean_rows']:,}", f"-{s['raw_rows'] - s['clean_rows']:,}", delta_color="off")
c.metric("Avg headline length", f"{s['title_words_mean']:.1f} words")
d.metric("Median article length", f"{s['text_words_median']:.0f} words")

l, r = st.columns(2)
with l:
    st.markdown("##### Cleaning steps")
    steps = pd.DataFrame({"Step": ["Empty title or text", "Exact duplicates / conflicting labels",
                                   "Too short after stripping publisher tags"],
                          "Rows removed": [s["removed_empty"], s["removed_duplicates"], s["removed_too_short"]]})
    st.dataframe(steps, hide_index=True, width="stretch")
    st.markdown("##### Split sizes")
    st.dataframe(pd.DataFrame([s["split_sizes"]]), hide_index=True, width="stretch")
with r:
    cc = pd.DataFrame(list(s["clean_class_counts"].items()), columns=["Class", "Articles"])
    st.plotly_chart(px.pie(cc, names="Class", values="Articles", hole=0.5, color="Class",
                           color_discrete_map={"Fake": "#E4572E", "Real": "#2E86AB"},
                           title="Class balance after cleaning"), width="stretch")


@st.cache_data
def load_split(name):
    p = {"train": C.TRAIN_CSV, "val": C.VAL_CSV, "test": C.TEST_CSV}[name]
    return pd.read_csv(p, usecols=["title", "text", "label"]) if p.exists() else None


df = load_split("train")
if df is not None:
    df["Class"] = df["label"].map(C.LABEL_NAMES)
    df["headline words"] = df["title"].astype(str).str.split().str.len()
    df["article words"] = df["text"].astype(str).str.split().str.len()

    st.markdown("### Length distributions (training split)")
    t1, t2 = st.columns(2)
    t1.plotly_chart(px.histogram(df, x="headline words", color="Class", nbins=40, barmode="overlay", opacity=0.6,
                                 range_x=[0, 40], color_discrete_map={"Fake": "#E4572E", "Real": "#2E86AB"}),
                    width="stretch")
    t2.plotly_chart(px.histogram(df[df["article words"] < 2000], x="article words", color="Class", nbins=50,
                                 barmode="overlay", opacity=0.6,
                                 color_discrete_map={"Fake": "#E4572E", "Real": "#2E86AB"}),
                    width="stretch")

    for setting in ("headline", "fulltext"):
        tw = C.RESULTS_DIR / f"top_words_lr_{setting}.csv"
        if tw.exists():
            st.markdown(f"### Most indicative terms · Logistic Regression ({'headline' if setting == 'headline' else 'full text'})")
            st.caption("Used to check for dataset leaks (e.g. a publisher name that only appears in one class).")
            w = pd.read_csv(tw).head(20)
            x1, x2 = st.columns(2)
            x1.plotly_chart(px.bar(w.iloc[::-1], x="fake_weight", y="top_fake_words", orientation="h",
                                   color_discrete_sequence=["#E4572E"], title="→ Fake",
                                   labels={"top_fake_words": "", "fake_weight": "weight"}), width="stretch")
            x2.plotly_chart(px.bar(w.iloc[::-1], x="real_weight", y="top_real_words", orientation="h",
                                   color_discrete_sequence=["#2E86AB"], title="→ Real",
                                   labels={"top_real_words": "", "real_weight": "weight"}), width="stretch")

    st.markdown("### Browse articles")
    q1, q2 = st.columns([3, 1])
    query = q1.text_input("Search headlines", "")
    cls = q2.selectbox("Class", ["All", "Fake", "Real"])
    view = df
    if query:
        view = view[view["title"].str.contains(query, case=False, na=False)]
    if cls != "All":
        view = view[view["Class"] == cls]
    st.caption(f"{len(view):,} articles")
    st.dataframe(view[["Class", "title", "headline words", "article words"]].head(300),
                 width="stretch", hide_index=True)
