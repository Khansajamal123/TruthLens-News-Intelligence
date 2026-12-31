import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd                     # noqa: E402
import plotly.express as px             # noqa: E402
import plotly.graph_objects as go       # noqa: E402
import streamlit as st                  # noqa: E402

from src import config as C             # noqa: E402
from src.evaluate import load_results   # noqa: E402
from ui import hero, setup, warn_if_sample_results  # noqa: E402

setup("Model Comparison", "📊")
hero("Model Comparison", "RQ1: classical TF-IDF models vs DistilBERT · RQ2: headline vs full text. "
     "All numbers are on the same held-out test set.")
warn_if_sample_results()

res = load_results()
if res.empty:
    st.warning("No results yet. Run the training scripts, then `python -m src.evaluate`.")
    st.stop()

res["Input"] = res["setting"].map({"headline": "Headline", "fulltext": "Full text"})
best = res.loc[res.macro_f1.idxmax()]
base = res[(res.model == "nb") & (res.setting == "fulltext")]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Experiments run", f"{len(res)} / 8")
k2.metric("Best macro-F1", f"{best.macro_f1:.3f}", f"{best.experiment} {best.model_name} ({best.Input})",
          delta_color="off")
if not base.empty:
    k3.metric("Baseline (NB, full text)", f"{base.macro_f1.iloc[0]:.3f}")
    k4.metric("Best gain over baseline", f"{best.macro_f1 - base.macro_f1.iloc[0]:+.3f}")

tab1, tab2, tab3, tab4 = st.tabs(["📋 Results table", "📈 Headline vs full text",
                                   "🧮 Confusion matrices", "🌍 ISOT generalisation"])

with tab1:
    cols = ["experiment", "model_name", "Input", "accuracy", "macro_f1", "fake_precision", "fake_recall",
            "fake_f1", "real_precision", "real_recall", "real_f1"]
    show = res[cols].rename(columns={"experiment": "Exp", "model_name": "Model", "accuracy": "Accuracy",
                                     "macro_f1": "Macro-F1", "fake_precision": "Fake P", "fake_recall": "Fake R",
                                     "fake_f1": "Fake F1", "real_precision": "Real P", "real_recall": "Real R",
                                     "real_f1": "Real F1"})
    num = show.columns[3:]
    st.dataframe(show.style.format({c: "{:.4f}" for c in num}).background_gradient(subset=["Macro-F1"], cmap="Blues"),
                 width="stretch", hide_index=True)
    st.download_button("⬇️ Download results CSV", show.to_csv(index=False), "results_table.csv")

    with st.expander("Hyper-parameters chosen on the validation set"):
        hp = res[["experiment", "model_name", "Input"]].copy()
        hp["chosen"] = res.get("best_param", pd.Series([None] * len(res))).astype(str)
        hp["val macro-F1"] = res.get("val_macro_f1")
        hp["train size"] = res.get("train_size")
        if "train_subset" in res:
            hp["DistilBERT subset"] = res["train_subset"]
        st.dataframe(hp, width="stretch", hide_index=True)

with tab2:
    order = [m for m in C.MODEL_DISPLAY_NAMES.values() if m in set(res.model_name)]
    fig = px.bar(res, x="model_name", y="macro_f1", color="Input", barmode="group", text_auto=".3f",
                 category_orders={"model_name": order, "Input": ["Headline", "Full text"]},
                 color_discrete_map={"Headline": "#F18F01", "Full text": "#2E86AB"},
                 labels={"model_name": "", "macro_f1": "Macro-F1"})
    fig.update_layout(yaxis_range=[max(0, res.macro_f1.min() - 0.1), 1], height=420)
    st.plotly_chart(fig, width="stretch")

    piv = res.pivot_table(index="model_name", columns="setting", values="macro_f1").reindex(order)
    if {"headline", "fulltext"} <= set(piv.columns):
        piv["Δ (full − headline)"] = piv["fulltext"] - piv["headline"]
        st.dataframe(piv.rename(columns={"headline": "Headline", "fulltext": "Full text"})
                     .style.format("{:.4f}"), width="stretch")

    metric = st.selectbox("Compare another metric", ["accuracy", "fake_f1", "real_f1", "fake_recall", "real_recall"])
    fig2 = px.bar(res, x="model_name", y=metric, color="Input", barmode="group", text_auto=".3f",
                  category_orders={"model_name": order, "Input": ["Headline", "Full text"]},
                  color_discrete_map={"Headline": "#F18F01", "Full text": "#2E86AB"}, labels={"model_name": ""})
    fig2.update_layout(height=360)
    st.plotly_chart(fig2, width="stretch")

with tab3:
    grid = st.columns(4)
    for i, r in res.reset_index(drop=True).iterrows():
        cm = r.confusion_matrix
        fig = go.Figure(go.Heatmap(z=cm, x=["Pred Fake", "Pred Real"], y=["Fake", "Real"], colorscale="Blues",
                                   showscale=False, text=[[f"{v:,}" for v in row] for row in cm],
                                   texttemplate="%{text}"))
        fig.update_layout(title=dict(text=f"{r.experiment} {r.model_name}<br><sub>{r.Input}</sub>", font=dict(size=12)),
                          height=250, margin=dict(l=10, r=10, t=55, b=10), yaxis_autorange="reversed")
        grid[i % 4].plotly_chart(fig, width="stretch")

with tab4:
    f = C.RESULTS_DIR / "isot_generalisation.json"
    if not f.exists():
        st.info("Run `python -m src.isot_check` to test the best models on ISOT (overlap with WELFake removed).")
    else:
        d = json.loads(f.read_text())
        s = d["stats"]
        st.markdown(f"ISOT articles: **{s['isot_raw_rows']:,}** raw · **{s['isot_overlap_removed']:,}** removed "
                    f"because they also appear in WELFake · **{s['isot_rows_after']:,}** used for testing.")
        iso = pd.DataFrame(d["results"])
        iso["Drop"] = iso["isot_macro_f1"] - iso["welfake_macro_f1"]
        st.dataframe(iso[["model", "setting", "welfake_macro_f1", "isot_macro_f1", "Drop"]]
                     .style.format({"welfake_macro_f1": "{:.4f}", "isot_macro_f1": "{:.4f}", "Drop": "{:+.4f}"}),
                     width="stretch", hide_index=True)
        long = iso.melt(id_vars=["model", "setting"], value_vars=["welfake_macro_f1", "isot_macro_f1"],
                        var_name="Test set", value_name="Macro-F1")
        long["Test set"] = long["Test set"].map({"welfake_macro_f1": "WELFake test", "isot_macro_f1": "ISOT"})
        long["Model"] = long["model"] + " (" + long["setting"] + ")"
        st.plotly_chart(px.bar(long, x="Model", y="Macro-F1", color="Test set", barmode="group", text_auto=".3f",
                               color_discrete_sequence=["#2E86AB", "#6C5B7B"]), width="stretch")
