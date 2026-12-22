import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st      # noqa: E402

from ui import hero, setup  # noqa: E402

setup("About", "ℹ️")
hero("About this project", "Fake News and Misinformation Detection: TF-IDF classifiers vs DistilBERT, "
     "headlines vs full article text")

st.markdown("""
**Institute of Space Technology, Islamabad** · Department of Computer Science
Natural Language Processing · Fall 2026 · Section DS-01 · Submitted to Ms. Ammara

| Member | Reg. no. | Main responsibility |
|---|---|---|
| Syeda Mahnoor Aijaz | 241201061 | Dataset preparation, TF-IDF baselines, Streamlit demo |
| Khansa Jamal | 241201037 | Transformer fine-tuning, evaluation, error analysis |

### Research questions
- **RQ1** How do TF-IDF + Naive Bayes / Logistic Regression / Linear SVM compare with a fine-tuned DistilBERT?
- **RQ2** Do headlines alone or full article text give better detection, and by how much for each model?
- **RQ3** Which kinds of articles are most often misclassified, and why?

### Method
1. **Data**: WELFake (72,134 articles) - empty rows and exact duplicates removed, publisher tags such as
   *"WASHINGTON (Reuters) -"* stripped so models cannot cheat, stratified 70/15/15 split.
2. **Features**: TF-IDF unigrams + bigrams (≤ 50,000 features) for classical models; DistilBERT sub-word
   tokens (max 32 tokens for headlines, 256 for full text).
3. **Models**: Multinomial NB, Logistic Regression, Linear SVM, `distilbert-base-uncased`.
4. **Tuning** on the validation set only; the test set is used once.
5. **Evaluation**: accuracy, per-class precision / recall / F1, **macro-F1 (main metric)**, confusion
   matrices; baseline = NB on full text; ISOT used as an extra test set with WELFake overlap removed.

**8 experiments** = 4 models × 2 input settings (E1-E8).

### Limitations
- The model learns **writing style**, not facts. Output means "looks like the fake / real articles in
  the training data", never "this claim is false".
- WELFake is mostly **US political news from 2016-2018**; results may not transfer to other topics,
  years or to Urdu content.
- Very short inputs (a few words) are harder to classify; this is measured in RQ2 rather than hidden.

### References
Verma et al., *WELFake*, IEEE TCSS 2021 · Ahmed, Traore & Saad, ISOT dataset, ISDDC 2017 ·
Sanh et al., *DistilBERT*, 2019 · Devlin et al., *BERT*, NAACL 2019 · Pedregosa et al., *scikit-learn*, JMLR 2011.
""")
