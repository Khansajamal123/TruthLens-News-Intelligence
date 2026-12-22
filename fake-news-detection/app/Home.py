"""Streamlit demo - main page: the detector.

Run from the project folder:  streamlit run app/Home.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd                        # noqa: E402
import plotly.graph_objects as go          # noqa: E402
import streamlit as st                     # noqa: E402

from predictor import (available_models, highlight_html, load_model,  # noqa: E402
                       model_label)
from src import config as C                # noqa: E402
from ui import hero, setup                 # noqa: E402

setup("Detector")
hero("Fake News & Misinformation Detector",
     "Paste a headline or a full article. The model estimates whether it looks like "
     "<b>likely real</b> or <b>likely fake</b> news and shows which words drove the decision.")

models = available_models()
if not models:
    st.warning("No trained models found in the `models/` folder yet.")
    st.markdown("""
Train them first (see README):

```bash
python -m src.data_prep        # clean WELFake + 70/15/15 split
python -m src.train_tfidf      # E1-E6
python -m src.train_distilbert # E7-E8 (Colab GPU)
python -m src.evaluate
```
Then reload this page.""")
    st.stop()


@st.cache_resource(show_spinner="Loading model…")
def get_model(model_id: str):
    return load_model(models[model_id])


@st.cache_data
def test_sample():
    if C.TEST_CSV.exists():
        return pd.read_csv(C.TEST_CSV, usecols=["title", "text", "label"])
    return None


def gauge(p_real: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(p_real * 100, 1),
        number={"suffix": "%", "font": {"size": 34}},
        title={"text": "Probability of REAL", "font": {"size": 14}},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#1d3557", "thickness": 0.25},
               "steps": [{"range": [0, 40], "color": "#f7c6b8"},
                         {"range": [40, 60], "color": "#eeeeee"},
                         {"range": [60, 100], "color": "#bfdcec"}],
               "threshold": {"line": {"color": "black", "width": 3}, "value": 50}}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def contrib_chart(top_features):
    if not top_features:
        return None
    df = pd.DataFrame(top_features, columns=["term", "score"]).sort_values("score")
    fig = go.Figure(go.Bar(x=df.score, y=df.term, orientation="h",
                           marker_color=["#2E86AB" if s > 0 else "#E4572E" for s in df.score]))
    fig.update_layout(height=max(260, 24 * len(df)), margin=dict(l=10, r=10, t=30, b=10),
                      title=dict(text="Strongest terms  (→ Real   ← Fake)", font=dict(size=13)),
                      xaxis_title="contribution")
    return fig


# ------------------------------------------------------------------ inputs
if "title_in" not in st.session_state:
    st.session_state.title_in, st.session_state.text_in, st.session_state.true_label = "", "", None

c1, c2 = st.columns([3, 1])
with c2:
    st.write("")
    sample = test_sample()
    if sample is not None and st.button("🎲 Load a random test article", width="stretch"):
        r = sample.sample(1).iloc[0]
        st.session_state.title_in, st.session_state.text_in = r.title, r.text
        st.session_state.true_label = C.LABEL_NAMES[int(r.label)]
    if st.button("🧹 Clear", width="stretch"):
        st.session_state.title_in, st.session_state.text_in, st.session_state.true_label = "", "", None
with c1:
    title = st.text_input("Headline", key="title_in", placeholder="Paste the headline here")
text = st.text_area("Full article text (optional)", key="text_in", height=180,
                    placeholder="Paste the article body here to use the full-text models")
if st.session_state.true_label:
    st.caption(f"Loaded from the held-out test set · dataset label: **{st.session_state.true_label}**")

headline_words = len(title.split())
article_words = len(text.split())
stat1, stat2, stat3 = st.columns(3)
stat1.metric("Headline length", f"{headline_words} words")
stat2.metric("Article length", f"{article_words:,} words")
stat3.metric("Estimated reading time", f"{max(1, (article_words + 199) // 200)} min" if article_words else "—")

# ------------------------------------------------------------------ model choice
mode = st.radio("Mode", ["Single model (with explanation)", "Compare all models"], horizontal=True)

if mode.startswith("Single"):
    ordered = sorted(models, key=lambda m: -(models[m]["macro_f1"] or 0))
    default_setting = "fulltext" if text.strip() else "headline"
    default = next((m for m in ordered if models[m]["setting"] == default_setting), ordered[0])
    model_id = st.selectbox("Model", ordered, index=ordered.index(default),
                            format_func=lambda m: model_label(models[m]))
    info = models[model_id]
    input_text = title if info["setting"] == "headline" else text

    if st.button("🔍 Analyse", type="primary", width="stretch"):
        if not input_text.strip():
            need = "a headline" if info["setting"] == "headline" else "the full article text"
            st.error(f"This model needs {need}.")
            st.stop()
        if info["setting"] == "fulltext" and len(input_text.split()) < 30:
            st.info("Short input: full-text models were trained on whole articles, so results on a few "
                    "sentences are less reliable.")
        pred = get_model(model_id).predict(input_text, model_id)

        left, right = st.columns([1.05, 1])
        with left:
            css = "real" if pred.label == "Real" else "fake"
            icon = "✅" if pred.label == "Real" else "⚠️"
            st.markdown(f'<div class="verdict {css}"><div class="small">Prediction</div>'
                        f'<div class="big">{icon} LIKELY {pred.label.upper()}</div>'
                        f'<div class="small">Confidence {pred.confidence:.1%} · {info["label"]}</div></div>',
                        unsafe_allow_html=True)
            if 0.4 <= pred.proba_real <= 0.6:
                st.warning("The model is unsure about this one (probability close to 50%).")
            st.plotly_chart(gauge(pred.proba_real), width="stretch")
        with right:
            fig = contrib_chart(pred.top_features)
            if fig:
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("Word-level explanation is available for the TF-IDF models and for "
                        "DistilBERT on headlines.")

        if pred.word_scores:
            st.markdown("#### Why? Words highlighted by their influence")
            st.markdown('<div class="legend"><span style="background:rgba(46,134,171,.6)">pushes towards Real'
                        '</span><span style="background:rgba(228,87,46,.6)">pushes towards Fake</span></div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="card explain">{highlight_html(input_text, pred.word_scores)}</div>',
                        unsafe_allow_html=True)
            st.markdown('<p class="note">Hover a highlighted word to see its score. Explanations show '
                        'statistical patterns from the training data, not reasons why a claim is true or false.</p>',
                        unsafe_allow_html=True)

else:
    if st.button("🔍 Run every model", type="primary", width="stretch"):
        rows = []
        prog = st.progress(0.0)
        for i, (mid, info) in enumerate(sorted(models.items(), key=lambda t: t[1]["experiment"])):
            inp = title if info["setting"] == "headline" else text
            if inp.strip():
                p = get_model(mid).predict(inp, mid)
                rows.append({"Exp": info["experiment"], "Model": C.MODEL_DISPLAY_NAMES[info["key"]],
                             "Input": "Headline" if info["setting"] == "headline" else "Full text",
                             "Prediction": f"Likely {p.label}", "P(real)": p.proba_real,
                             "Test macro-F1": info["macro_f1"]})
            prog.progress((i + 1) / len(models))
        prog.empty()
        if not rows:
            st.error("Enter a headline and/or article text first.")
            st.stop()
        df = pd.DataFrame(rows)
        votes = (df["P(real)"] >= 0.5).mean()
        st.markdown(f"**{(df['P(real)'] >= 0.5).sum()} of {len(df)} models** say *likely real* "
                    f"({votes:.0%}).")
        st.dataframe(df.style.format({"P(real)": "{:.1%}", "Test macro-F1": "{:.3f}"})
                     .bar(subset=["P(real)"], color="#9cc9df", vmin=0, vmax=1),
                     width="stretch", hide_index=True)
        fig = go.Figure(go.Bar(x=df["Exp"] + " " + df["Model"] + " (" + df["Input"] + ")", y=df["P(real)"],
                               marker_color=["#2E86AB" if v >= 0.5 else "#E4572E" for v in df["P(real)"]]))
        fig.add_hline(y=0.5, line_dash="dash")
        fig.update_layout(height=340, yaxis=dict(range=[0, 1], title="P(real)"), margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        if not text.strip():
            st.caption("Only headline models ran - paste article text to include the full-text models.")

with st.expander("📄 Batch-analyse articles from a CSV"):
    st.caption("Upload a CSV, select the column containing headlines or article text, and download predictions with real-class probability.")
    uploaded_csv = st.file_uploader("CSV file", type=["csv"], key="batch_csv")
    if uploaded_csv is not None:
        try:
            batch_data = pd.read_csv(uploaded_csv)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            st.error(f"Could not read this CSV: {exc}")
            batch_data = None

        if batch_data is not None:
            if batch_data.empty or len(batch_data.columns) == 0:
                st.error("The uploaded CSV has no rows or columns.")
            else:
                ordered_models = sorted(models, key=lambda m: -(models[m]["macro_f1"] or 0))
                batch_model_id = st.selectbox(
                    "Model for batch predictions",
                    ordered_models,
                    format_func=lambda m: model_label(models[m]),
                    key="batch_model",
                )
                batch_setting = models[batch_model_id]["setting"]
                preferred_column = "title" if batch_setting == "headline" else "text"
                columns = list(batch_data.columns)
                default_column = columns.index(preferred_column) if preferred_column in columns else 0
                input_column = st.selectbox(
                    "Text column",
                    columns,
                    index=default_column,
                    key="batch_text_column",
                )
                st.caption(f"{len(batch_data):,} rows · empty values are retained and marked as skipped.")

                if st.button("Run batch predictions", type="primary", key="run_batch"):
                    batch_model = get_model(batch_model_id)
                    predictions = []
                    probabilities = []
                    confidences = []
                    statuses = []
                    progress = st.progress(0.0)
                    input_values = batch_data[input_column]
                    for row_number, raw_value in enumerate(input_values):
                        if pd.isna(raw_value) or not str(raw_value).strip():
                            predictions.append("")
                            probabilities.append(None)
                            confidences.append(None)
                            statuses.append("Skipped: empty text")
                        else:
                            prediction = batch_model.predict(
                                str(raw_value), batch_model_id, explain=False
                            )
                            predictions.append(f"Likely {prediction.label}")
                            probabilities.append(prediction.proba_real)
                            confidences.append(prediction.confidence)
                            statuses.append("Predicted")
                        progress.progress((row_number + 1) / len(batch_data))
                    progress.empty()

                    batch_result = batch_data.copy()
                    batch_result["prediction"] = predictions
                    batch_result["probability_real"] = probabilities
                    batch_result["confidence"] = confidences
                    batch_result["status"] = statuses
                    st.dataframe(batch_result.head(100), width="stretch", hide_index=True)
                    st.download_button(
                        "⬇️ Download predictions",
                        batch_result.to_csv(index=False),
                        "fake_news_predictions.csv",
                        mime="text/csv",
                    )
                    st.caption("Predictions reflect learned writing patterns; they do not establish whether an article is factually true.")
