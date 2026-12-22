"""Central configuration: paths, seeds and hyper-parameter grids.

Every script imports from here so all experiments share the same settings.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

for _p in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Raw dataset files (download instructions in README.md)
WELFAKE_CSV = DATA_RAW / "WELFake_Dataset.csv"
ISOT_TRUE_CSV = DATA_RAW / "True.csv"
ISOT_FAKE_CSV = DATA_RAW / "Fake.csv"

# Processed split files
TRAIN_CSV = DATA_PROCESSED / "train.csv"
VAL_CSV = DATA_PROCESSED / "val.csv"
TEST_CSV = DATA_PROCESSED / "test.csv"
ISOT_CLEAN_CSV = DATA_PROCESSED / "isot_clean.csv"

SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Label convention used everywhere in this project: 1 = REAL, 0 = FAKE
# WELFake's documentation says 0 = fake, 1 = real, but several users report the
# file is actually the other way round. data_prep.py checks this automatically
# (real news contains far more "(Reuters)" tags) and prints what it found.
# Set this to "0=fake" or "1=fake" to force a convention instead of auto-detecting.
WELFAKE_LABEL_CONVENTION = "auto"
LABEL_NAMES = {0: "Fake", 1: "Real"}

# The two input settings compared in RQ2
INPUT_SETTINGS = {
    "headline": "title",   # headline only
    "fulltext": "text",    # full article body
}

# ---------------- TF-IDF settings ----------------
TFIDF_MAX_FEATURES = 50_000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2

# Grids searched on the validation set only
NB_ALPHAS = [0.01, 0.05, 0.1, 0.5, 1.0]
LR_CS = [0.1, 1.0, 5.0, 10.0]
SVM_CS = [0.05, 0.1, 0.5, 1.0]

# ---------------- DistilBERT settings ----------------
BERT_MODEL_NAME = "distilbert-base-uncased"
BERT_MAX_LEN = {"headline": 32, "fulltext": 256}
BERT_EPOCHS = 2
BERT_BATCH_SIZE = 32
BERT_LR = 2e-5
# Set to an int (e.g. 20000) to train on a stratified subset when Colab is slow.
# The subset size is written into the results so it can be reported honestly.
BERT_TRAIN_SUBSET = None

MODEL_DISPLAY_NAMES = {
    "nb": "Naive Bayes",
    "lr": "Logistic Regression",
    "svm": "Linear SVM",
    "distilbert": "DistilBERT",
}

# Experiment IDs as in the proposal (Figure 2)
EXPERIMENT_IDS = {
    ("nb", "headline"): "E1", ("nb", "fulltext"): "E2",
    ("lr", "headline"): "E3", ("lr", "fulltext"): "E4",
    ("svm", "headline"): "E5", ("svm", "fulltext"): "E6",
    ("distilbert", "headline"): "E7", ("distilbert", "fulltext"): "E8",
}
