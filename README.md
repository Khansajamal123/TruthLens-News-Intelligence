# Fake News and Misinformation Detection

**A comparative study of TF-IDF classifiers and a fine-tuned DistilBERT model, using headlines vs full article text**

Natural Language Processing · Fall 2026 · Institute of Space Technology, Islamabad
Syeda Mahnoor Aijaz (241201061) · Khansa Jamal (241201037) · Section DS-01 · Submitted to Ms. Ammara
Project category C, Idea 7

---

## What the project does

| | |
|---|---|
| **Task** | Binary classification of English news articles: likely **real** vs likely **fake** |
| **Main dataset** | WELFake (72,134 articles, title + text) |
| **Extra test set** | ISOT Fake News (WELFake overlap removed) |
| **Models** | TF-IDF + Multinomial Naive Bayes, Logistic Regression, Linear SVM · `distilbert-base-uncased` |
| **Inputs** | Headline only vs full article text |
| **Experiments** | 4 models × 2 inputs = **8 experiments (E1–E8)** |
| **Main metric** | Macro-F1 (also accuracy, per-class precision / recall / F1, confusion matrices) |
| **Baseline** | TF-IDF + Naive Bayes on full text (E2) |
| **Demo** | Multi-page Streamlit app with confidence gauge and word-level explanations |

| Exp | Model | Input |
|---|---|---|
| E1 / E2 | Naive Bayes | Headline / Full text |
| E3 / E4 | Logistic Regression | Headline / Full text |
| E5 / E6 | Linear SVM | Headline / Full text |
| E7 / E8 | DistilBERT | Headline / Full text |

## Project structure

```
fake-news-detection/
├── notebooks/FakeNews_Detection_Colab.ipynb   ← run everything on Google Colab
├── run_all.py                                 ← or run the whole pipeline locally
├── src/
│   ├── config.py           paths, seed, hyper-parameter grids, experiment IDs
│   ├── text_cleaning.py    publisher-tag removal, heavy (TF-IDF) and light (BERT) cleaning
│   ├── data_prep.py        load WELFake, remove empties/duplicates, stats, EDA, 70/15/15 split
│   ├── train_tfidf.py      E1–E6, tuning on validation set, saves models + predictions
│   ├── train_distilbert.py E7–E8, fine-tuning with Hugging Face Trainer
│   ├── metrics.py          shared metrics, confusion matrices, prediction files
│   ├── evaluate.py         results table, headline-vs-full-text table + chart (RQ1, RQ2)
│   ├── error_analysis.py   misclassified sample with hints for manual review (RQ3)
│   └── isot_check.py       generalisation test on ISOT with overlap removed
├── app/
│   ├── Home.py             Detector page
│   └── pages/              Model Comparison · Dataset Explorer · Error Analysis · About
├── data/raw/               put the downloaded CSV files here
├── data/processed/         train / val / test splits (created)
├── models/                 trained models (created)
├── results/                metrics JSON/CSV, prediction files, figures/ (created)
└── tests/make_dummy_data.py   random placeholder data to check the code runs
```

## 1. Get the data

Put these files in `data/raw/` with exactly these names:

| File | Dataset | Kaggle |
|---|---|---|
| `WELFake_Dataset.csv` | WELFake (Verma et al., 2021) | `saurabhshahane/fake-news-classification` |
| `True.csv`, `Fake.csv` | ISOT Fake News (Ahmed et al., 2017) | `clmentbisaillon/fake-and-real-news-dataset` |

With the Kaggle API:
```bash
kaggle datasets download -d saurabhshahane/fake-news-classification -p data/raw --unzip
kaggle datasets download -d clmentbisaillon/fake-and-real-news-dataset -p data/raw --unzip
```

> **Label check.** WELFake's documentation says `0 = fake, 1 = real`, but users report that the file is
> labelled the other way round. `data_prep.py` checks this automatically (real articles contain far more
> "(Reuters)" tags) and prints which raw label it treated as fake. Inside this project **1 = Real, 0 = Fake**
> everywhere. You can force a convention with `WELFAKE_LABEL_CONVENTION` in `src/config.py`.

## 2. Run the experiments

### Option A: Google Colab (recommended, free GPU for DistilBERT)
1. Zip this folder as `fake-news-detection.zip`.
2. Open `notebooks/FakeNews_Detection_Colab.ipynb` in Colab and set **Runtime → T4 GPU**.
3. Upload the zip and run the cells from top to bottom.
4. The last cell downloads `trained_project.zip` (models + results). Unzip it over your local folder.

### Option B: local
```bash
pip install -r requirements.txt
python run_all.py                 # everything
python run_all.py --skip-bert     # only TF-IDF experiments, no GPU needed
```
or step by step:
```bash
python -m src.data_prep
python -m src.train_tfidf
python -m src.train_distilbert            # add --subset 20000 if training is too slow
python -m src.evaluate
python -m src.error_analysis              # --exp E4 to analyse a specific experiment
python -m src.isot_check
```

## 3. Run the demo

### TruthLens web app (React + FastAPI)

The newer TruthLens interface is split into a React frontend and a FastAPI backend. It uses SQLite for
local development and can use PostgreSQL by setting `DATABASE_URL`.

```bash
pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL (normally `http://localhost:5173`). The web analyzer uses free English text heuristics
and does not make true/fake classifications, call inference providers, or search external fact-check
services. Accounts, private analysis history, CSV export, safe public-URL extraction, interactive
benchmark charts, and print-to-PDF reports are supported. Urdu text is not analyzed by the English-only
heuristics.

### Screenshot OCR

In News Analysis, choose **Screenshot OCR**, select a PNG/JPEG/WebP image up to 8 MB, review and edit the
recognized text, and then analyze it like any other article. OCR runs in the browser with Tesseract.js;
the screenshot itself is not uploaded to the API. Tesseract downloads its language data the first time it is
used. English OCR is the default; choose Urdu before selecting an image to use Urdu OCR. OCR language
support does not mean the misinformation classifier supports that language.

### Chrome extension

Start the API and React app, then open `chrome://extensions`, enable **Developer mode**, choose **Load
unpacked**, and select this project's `extension/` folder. On an article page, open the TruthLens extension
and choose **Analyze this article**. It extracts up to 30,000 characters from the active tab and sends that
text to the local API at `http://127.0.0.1:8000`; the extension uses the API's anonymous analysis mode.
Only the extension's standard Chrome origin is allowed by the API CORS policy.

### Enable “Continue with Google”

1. Create an OAuth 2.0 web client in Google Cloud Console.
2. Add `http://localhost:5173` and `http://127.0.0.1:5173` to Authorized JavaScript origins.
3. Start the API with `GOOGLE_CLIENT_ID=<your-client-id>` set in the environment.
4. Start the frontend with `VITE_GOOGLE_CLIENT_ID=<your-client-id>` set in the frontend environment.

The backend verifies Google ID tokens against that client ID and creates or links a local user record.
Google OAuth secrets are not stored in or sent to the React app.

The API keeps anonymous analyses in memory in the browser only; signed-in analyses are stored in the
configured database. Use HTTPS, a strong `TRUTHLENS_SECRET_KEY`, and a production-grade deployment
configuration before hosting outside a trusted local environment.

For Vercel, import the repository root. `vercel.json` deploys the root React frontend and FastAPI API
as two services on one domain, routing `/api/*` to the API and other paths to the frontend. The API
uses `requirements-vercel.txt` to avoid installing the separate model-training stack. Configure
`TRUTHLENS_SECRET_KEY` and a persistent PostgreSQL `DATABASE_URL` in Vercel before using accounts;
SQLite under `/tmp` is only suitable for a temporary demo and loses data between instances.

The deployed analyzer uses **free heuristic mode**: it reports simple English sentiment, sensational
wording, topic-keyword, and headline-overlap indicators. It does not produce real/fake labels or
probabilities, call Hugging Face or another inference provider, or search external fact-check services.
Article text is not sent to those providers. `HF_TOKEN` is not required. Adding any trained classifier
or inference provider requires a separate code change and may incur charges. The existing
`tests/make_dummy_data.py` generator is only for pipeline smoke-tests; its random examples and scores
must not be used as a real classifier or reported as research results.

### Legacy Streamlit research demo

```bash
streamlit run app/Home.py
```

#### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from the repository and set the
   entrypoint to `app/Home.py`.
3. Select Python 3.12 (or another version supported by the app's dependencies) and deploy. The app-specific
   `app/requirements.txt` keeps the deployment separate from the API and model-training dependencies in the
   repository-root `requirements.txt`.

The repository currently contains no trained model files or processed dataset, so the Detector will report
that no models are available and dataset exploration will be limited. The checked-in benchmark outputs were
generated from the 350-row dummy-data smoke test; they are not research results. The research pages display
a warning while the processed test split is absent. To deploy a functioning detector with reportable results,
first run the pipeline on the real datasets and include the required processed splits under `data/processed/`,
metrics and predictions under `results/`, and model files under `models/`. These data and model directories
are Git-ignored by default, so explicitly include the intended deployable artifacts (use Git LFS if needed).
The lightweight Streamlit dependencies support TF-IDF models; deploying DistilBERT also requires adding
`torch` and `transformers` to `app/requirements.txt`.

| Page | What it shows |
|---|---|
| **Detector** | Paste a headline and/or article → *Likely Real / Likely Fake*, confidence gauge, the terms that pushed the decision, and the text highlighted word by word (blue = towards real, red = towards fake). "Compare all models" runs every trained model at once. "Load a random test article" pulls an unseen article from the test split. |
| **Model Comparison** | All 8 results, headline vs full-text chart and table, confusion matrices, ISOT generalisation |
| **Dataset Explorer** | Cleaning statistics, class balance, length distributions, most indicative words, article browser |
| **Error Analysis** | Error rate by article length, confidence of wrong predictions, browsable misclassified articles, manual review sheet |
| **About** | Team, research questions, method, limitations, references |

The app finds whatever models exist in `models/`, so it already works after only the TF-IDF experiments.
On the Detector page, you can also upload a CSV, select its headline or article-text column, and download
predictions alongside the original rows. Empty text cells are retained and marked as skipped.

## Outputs for the report

| File in `results/` | Use |
|---|---|
| `dataset_stats.json` | Dataset size, cleaning steps, class balance, split sizes |
| `results_table.csv` | Main table of all 8 experiments |
| `headline_vs_fulltext.csv`, `figures/headline_vs_fulltext.png` | RQ2 table and chart |
| `gain_vs_baseline.csv` | Every model vs the NB full-text baseline |
| `figures/cm_E*.png` | Confusion matrix per experiment |
| `top_words_lr_*.csv` | Leak check / interpretation |
| `error_analysis_sample.csv` | ~50 misclassified articles. **Fill in `manual_category` by hand** |
| `error_hint_counts.csv`, `error_rate_by_length.csv`, `figures/error_hints.png` | Error patterns (RQ3) |
| `isot_generalisation.json`, `figures/cm_isot_*.png` | Generalisation check |

## Methodology notes

- **Fair comparison:** one fixed split (seed 42); every model uses the same train/val/test files; the TF-IDF
  vectorizer is fitted on the training set only; hyper-parameters are picked on validation; the test set is used once.
- **Shortcut removal:** publisher tags such as `WASHINGTON (Reuters) -`, the word "Reuters", reporting/editing
  credits and image-credit lines are removed before training. Check `top_words_lr_*.csv` for any other leaks.
- **Duplicates:** exact duplicates are removed before splitting; articles that appear with both labels are dropped.
- **Linear SVM probabilities:** LinearSVC has no probabilities, so it is calibrated (Platt scaling) on the
  validation set for the demo's confidence score. Its predicted labels are unchanged.
- **DistilBERT:** max length 32 tokens (headline) / 256 (full text), 2 epochs, LR 2e-5, best epoch picked
  on validation macro-F1. If `--subset` is used, the subset size is saved in the results JSON.
- **Explanations:** TF-IDF models: term weight × TF-IDF value. DistilBERT (headline): leave-one-word-out.
  These show learnt patterns, not reasons a claim is true or false.

## Testing the code without the real data

```bash
python tests/make_dummy_data.py --out data/raw     # random word salad, NOT real news
python run_all.py --skip-bert
```
Scores on the dummy data are meaningless. Delete `data/raw`, `data/processed`, `models` and `results`
before running on the real datasets.

## Limitations

- The model learns **writing style**, not facts: "likely fake" means "similar to the fake articles in the training data".
- WELFake is mostly US political news from 2016–2018; results may not transfer to other topics, years or Urdu content.
- Very short inputs are harder to classify; this is measured (RQ2 and error rate by length).

## References

1. W. Y. Wang, "Liar, Liar Pants on Fire", ACL 2017.
2. P. K. Verma et al., "WELFake: Word embedding over linguistic features for fake news detection", IEEE TCSS 8(4), 2021.
3. H. Ahmed, I. Traore, S. Saad, "Detection of online fake news using N-gram analysis and machine learning techniques", ISDDC 2017.
4. K. Shu et al., "Fake news detection on social media: A data mining perspective", SIGKDD Explorations 19(1), 2017.
5. J. Devlin et al., "BERT", NAACL-HLT 2019.
6. V. Sanh et al., "DistilBERT", arXiv:1910.01108, 2019.
7. F. Pedregosa et al., "Scikit-learn: Machine learning in Python", JMLR 12, 2011.
