"""Shared look and feel for all pages."""
import streamlit as st

from src import config as C

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1180px; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.12);}
[data-testid="stSidebar"] > div {padding-top: 1.1rem;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stToolbar"] {right: 0;}
.stAppDeployButton {display: none;}
.stMainBlockContainer {padding-left: 2.2rem; padding-right: 2.2rem;}
.stButton > button {border-radius: 10px; min-height: 42px; font-weight: 650;}
.stButton > button[kind="primary"] {box-shadow: 0 6px 18px rgba(46,134,171,.18);}
.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"] {border-radius: 8px 8px 0 0; padding-left: 14px; padding-right: 14px;}
.js-plotly-plot {border-radius: 10px; overflow: hidden;}
.hero {background: linear-gradient(120deg,#0f2b46 0%,#1d5c87 60%,#2E86AB 100%);
       color: #fff; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.4rem;}
.hero h1 {color:#fff; font-size: 2rem; margin: 0 0 .3rem 0; line-height:1.15;}
.hero p {color:#dbe9f4; margin:0; font-size: 1rem;}
.stMetric {background: var(--secondary-background-color); border: 1px solid rgba(128,128,128,.14);
           border-radius: 12px; padding: .8rem 1rem;}
.stDataFrame {border: 1px solid rgba(128,128,128,.12); border-radius: 10px; overflow: hidden;}
.verdict {border-radius: 14px; padding: 1.2rem 1.4rem; color: #fff; margin-bottom: .6rem;}
.verdict.real {background: linear-gradient(135deg,#1b6f99,#2E86AB);}
.verdict.fake {background: linear-gradient(135deg,#b23a17,#E4572E);}
.verdict .big {font-size: 1.9rem; font-weight: 800; letter-spacing:.5px;}
.verdict .small {opacity:.9; font-size:.92rem;}
.card {background: var(--secondary-background-color); border-radius: 12px;
       padding: 1rem 1.2rem; border: 1px solid rgba(128,128,128,.18);}
.legend span {padding:2px 8px; border-radius:4px; margin-right:6px; font-size:.85rem;}
.explain {line-height: 1.9; font-size: .98rem;}
.note {font-size:.85rem; opacity:.8;}
</style>
"""


def setup(title: str, icon: str = "📰"):
    st.set_page_config(page_title=f"{title} · Fake News Detector", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### 📰 Fake News Detector")
        st.caption("NLP Project · Fall 2026\n\nInstitute of Space Technology, Islamabad")
        st.divider()
        st.caption("Output is **likely real / likely fake** based on writing patterns learnt "
                   "from the WELFake dataset. It is not a fact-check.")


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def warn_if_sample_results():
    if not C.TEST_CSV.exists():
        st.warning(
            "The checked-in benchmark and error-analysis outputs are from the dummy-data smoke test, "
            "not real research results. Do not report these values as model performance.",
            title="Smoke-test outputs",
        )
