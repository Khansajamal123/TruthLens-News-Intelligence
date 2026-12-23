"""Experiments E1-E6: TF-IDF + Naive Bayes / Logistic Regression / Linear SVM,
on headline-only and full-text input.

Hyper-parameters are chosen on the VALIDATION set by macro-F1.
The test set is used once at the end.

Run:  python -m src.train_tfidf
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config as C
from src.metrics import compute_metrics, save_experiment, save_predictions


def make_model(key: str, param: float):
    if key == "nb":
        return MultinomialNB(alpha=param)
    if key == "lr":
        return LogisticRegression(C=param, max_iter=2000, solver="liblinear")
    if key == "svm":
        return LinearSVC(C=param)
    raise ValueError(key)


GRIDS = {"nb": C.NB_ALPHAS, "lr": C.LR_CS, "svm": C.SVM_CS}


def run_setting(setting: str, train, val, test):
    col = f"{C.INPUT_SETTINGS[setting]}_tfidf"
    X_tr, X_va, X_te = (d[col].fillna("") for d in (train, val, test))
    y_tr, y_va, y_te = train["label"].values, val["label"].values, test["label"].values

    # One vectorizer per setting, fitted on TRAINING data only
    vec = TfidfVectorizer(max_features=C.TFIDF_MAX_FEATURES, ngram_range=C.TFIDF_NGRAM_RANGE,
                          min_df=C.TFIDF_MIN_DF, sublinear_tf=True)
    Xtr = vec.fit_transform(X_tr)
    Xva = vec.transform(X_va)
    Xte = vec.transform(X_te)
    print(f"\n=== {setting}: vocabulary size {len(vec.vocabulary_):,} ===")

    records = []
    for key, grid in GRIDS.items():
        best_param, best_f1 = None, -1
        tuning = {}
        for p in grid:
            clf = make_model(key, p).fit(Xtr, y_tr)
            f1 = f1_score(y_va, clf.predict(Xva), average="macro")
            tuning[str(p)] = round(float(f1), 4)
            if f1 > best_f1:
                best_param, best_f1 = p, f1
        print(f"{C.MODEL_DISPLAY_NAMES[key]:20s} best param={best_param}  val macro-F1={best_f1:.4f}")

        clf = make_model(key, best_param).fit(Xtr, y_tr)
        y_pred = clf.predict(Xte)

        # Probabilities for the demo / error analysis. LinearSVC has no
        # predict_proba, so we calibrate it on the validation set.
        proba_model = calibrate(clf, Xva, y_va) if key == "svm" else clf
        proba_real = proba_model.predict_proba(Xte)[:, 1]

        metrics = compute_metrics(y_te, y_pred, proba_real)
        rec = save_experiment(key, setting, metrics,
                              {"best_param": best_param, "val_macro_f1": float(best_f1),
                               "tuning": tuning, "train_size": int(len(y_tr))})
        save_predictions(key, setting, test, y_pred, proba_real)
        records.append(rec)

        # Save a self-contained pipeline the Streamlit app can load directly
        pipe = Pipeline([("tfidf", vec), ("clf", proba_model)])
        joblib.dump({"pipeline": pipe, "linear_model": clf,
                     "model_key": key, "setting": setting, "param": best_param},
                    C.MODELS_DIR / f"tfidf_{key}_{setting}.joblib", compress=3)

    # Top words of Logistic Regression = quick check for dataset leaks (proposal risk table)
    lr = make_model("lr", records[1]["best_param"]).fit(Xtr, y_tr)
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(lr.coef_[0])
    pd.DataFrame({"top_fake_words": names[order[:30]], "fake_weight": lr.coef_[0][order[:30]],
                  "top_real_words": names[order[::-1][:30]], "real_weight": lr.coef_[0][order[::-1][:30]]}
                 ).to_csv(C.RESULTS_DIR / f"top_words_lr_{setting}.csv", index=False)
    return records


def calibrate(clf, X_val, y_val):
    """Wrap an already-trained LinearSVC so it outputs probabilities (Platt scaling
    on the validation set). Works on old and new scikit-learn versions."""
    try:
        from sklearn.frozen import FrozenEstimator          # scikit-learn >= 1.6
        cal = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid")
    except ImportError:
        cal = CalibratedClassifierCV(clf, method="sigmoid", cv="prefit")
    return cal.fit(X_val, y_val)


def main():
    train = pd.read_csv(C.TRAIN_CSV)
    val = pd.read_csv(C.VAL_CSV)
    test = pd.read_csv(C.TEST_CSV)
    for setting in C.INPUT_SETTINGS:
        run_setting(setting, train, val, test)
    print("\nDone. Results in", C.RESULTS_DIR)


if __name__ == "__main__":
    main()
