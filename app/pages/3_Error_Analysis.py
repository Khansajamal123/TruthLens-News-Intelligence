import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd                     # noqa: E402
import plotly.express as px             # noqa: E402
import streamlit as st                  # noqa: E402

from src import config as C             # noqa: E402
from src.evaluate import load_results   # noqa: E402
from ui import hero, setup, warn_if_sample_results  # noqa: E402

setup("Error Analysis", "🔎")
hero("Error Analysis", "RQ3: which articles does each model get wrong, and why?")
warn_if_sample_results()

res = load_results()
if res.empty:
    st.warning("No results yet.")
    st.stop()

res["Input"] = res["setting"].map({"headline": "Headline", "fulltext": "Full text"})
opts = {f"{r.experiment} · {r.model_name} · {r.Input}  (macro-F1 {r.macro_f1:.3f})": r for _, r in res.iterrows()}
misclassified = res[res["macro_f1"] < 1.0].sort_values("macro_f1", ascending=False)
default_exp = misclassified.iloc[0]["experiment"] if not misclassified.empty else res.loc[res.macro_f1.idxmax(), "experiment"]
default = list(opts).index(next(k for k, v in opts.items() if v.experiment == default_exp))
choice = opts[st.selectbox("Experiment", list(opts), index=default)]

pf = C.RESULTS_DIR / f"pred_{choice.experiment}_{choice.model}_{choice.setting}.csv"
if not pf.exists():
    st.warning(f"Prediction file {pf.name} not found.")
    st.stop()


@st.cache_data
def load_pred(path):
    d = pd.read_csv(path)
    d["words"] = d["text"].astype(str).str.split().str.len()
    d["correct"] = d.label == d.pred
    d["error_type"] = "Correct"
    d.loc[(d.label == 0) & (d.pred == 1), "error_type"] = "False Real (fake → real)"
    d.loc[(d.label == 1) & (d.pred == 0), "error_type"] = "False Fake (real → fake)"
    d["confidence"] = d["proba_real"].where(d.pred == 1, 1 - d["proba_real"])
    return d


d = load_pred(pf)
wrong = d[~d.correct]
a, b, c = st.columns(3)
a.metric("Misclassified", f"{len(wrong):,} / {len(d):,}", f"{len(wrong) / len(d):.2%} error rate", delta_color="off")
b.metric("Fake predicted as real", f"{(wrong.label == 0).sum():,}")
c.metric("Real predicted as fake", f"{(wrong.label == 1).sum():,}")

l, r = st.columns(2)
d["length bucket"] = pd.cut(d["words"], [0, 80, 200, 400, 800, 10 ** 6],
                            labels=["<80", "80-200", "200-400", "400-800", "800+"])
rate = d.groupby("length bucket", observed=False)["correct"].agg(lambda x: 1 - x.mean()).reset_index(name="error rate")
l.plotly_chart(px.bar(rate, x="length bucket", y="error rate", title="Error rate by article length (words)",
                      color_discrete_sequence=["#6C5B7B"], text_auto=".1%"), width="stretch")
r.plotly_chart(px.histogram(d, x="confidence", color="correct", nbins=25, barmode="overlay", opacity=0.65,
                            title="Model confidence: correct vs wrong",
                            color_discrete_map={True: "#2E86AB", False: "#E4572E"}), width="stretch")

st.markdown("### Misclassified articles")
f1, f2 = st.columns([2, 1])
etype = f1.radio("Show", ["All errors", "False Real (fake → real)", "False Fake (real → fake)"], horizontal=True)
sort = f2.selectbox("Sort by", ["Most confident mistakes", "Least confident", "Shortest", "Longest"])
v = wrong if etype == "All errors" else wrong[wrong.error_type == etype]
v = {"Most confident mistakes": v.sort_values("confidence", ascending=False),
     "Least confident": v.sort_values("confidence"),
     "Shortest": v.sort_values("words"), "Longest": v.sort_values("words", ascending=False)}[sort]

for _, row in v.head(25).iterrows():
    with st.expander(f"{row.error_type} · conf {row.confidence:.0%} · {row.words} words — {str(row.title)[:110]}"):
        st.markdown(f"**Headline:** {row.title}")
        st.write(str(row.text)[:1500] + ("…" if len(str(row.text)) > 1500 else ""))

sample = C.RESULTS_DIR / "error_analysis_sample.csv"
if sample.exists():
    st.markdown("### Manual review sheet")
    st.caption("Created by `python -m src.error_analysis`. Fill in `manual_category` while reading, "
               "then summarise the groups in the report.")
    es = pd.read_csv(sample)
    if es["manual_category"].notna().any():
        cats = es["manual_category"].dropna().value_counts().reset_index()
        cats.columns = ["category", "count"]
        st.plotly_chart(px.bar(cats, x="count", y="category", orientation="h",
                               title="Manual error categories"), width="stretch")
    st.dataframe(es, width="stretch", hide_index=True)
