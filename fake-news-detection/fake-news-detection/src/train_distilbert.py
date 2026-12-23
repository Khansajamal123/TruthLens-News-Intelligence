"""Experiments E7-E8: fine-tune distilbert-base-uncased on headline-only and full-text input.

Designed for Google Colab's free GPU (Runtime > Change runtime type > T4 GPU).
Best epoch is picked on the VALIDATION set; the test set is used once at the end.

Run:  python -m src.train_distilbert                 # both settings
      python -m src.train_distilbert --setting headline
      python -m src.train_distilbert --subset 20000   # stratified subset if Colab is slow
      python -m src.train_distilbert --batch 16       # if the GPU runs out of memory
"""
import argparse

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

from src import config as C
from src.metrics import compute_metrics, save_experiment, save_predictions


def _stratified_subset(df: pd.DataFrame, n: int | None) -> pd.DataFrame:
    if not n or n >= len(df):
        return df
    sub, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=C.SEED)
    return sub.reset_index(drop=True)


def run_setting(setting: str, subset: int | None, epochs: int, batch: int = C.BERT_BATCH_SIZE):
    set_seed(C.SEED)
    col = f"{C.INPUT_SETTINGS[setting]}_bert"
    train = _stratified_subset(pd.read_csv(C.TRAIN_CSV), subset)
    val = pd.read_csv(C.VAL_CSV)
    test = pd.read_csv(C.TEST_CSV)

    tok = AutoTokenizer.from_pretrained(C.BERT_MODEL_NAME)
    max_len = C.BERT_MAX_LEN[setting]

    def to_ds(df):
        ds = Dataset.from_dict({"text": df[col].fillna("").astype(str).tolist(),
                                "label": df["label"].astype(int).tolist()})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=max_len),
                      batched=True, remove_columns=["text"])

    ds_tr, ds_va, ds_te = to_ds(train), to_ds(val), to_ds(test)

    model = AutoModelForSequenceClassification.from_pretrained(
        C.BERT_MODEL_NAME, num_labels=2,
        id2label={0: "FAKE", 1: "REAL"}, label2id={"FAKE": 0, "REAL": 1})

    def hf_metrics(eval_pred):
        logits, labels = eval_pred
        return {"macro_f1": f1_score(labels, logits.argmax(-1), average="macro")}

    out_dir = C.MODELS_DIR / f"distilbert_{setting}"
    args = TrainingArguments(
        output_dir=str(C.MODELS_DIR / f"_ckpt_distilbert_{setting}"),
        num_train_epochs=epochs,
        learning_rate=C.BERT_LR,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch * 2,
        weight_decay=0.01,
        warmup_steps=int(0.06 * epochs * -(-len(ds_tr) // batch)),  # 6% warm-up
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to="none",
        seed=C.SEED,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=hf_metrics)
    trainer.train()
    val_f1 = trainer.evaluate()["eval_macro_f1"]

    logits = trainer.predict(ds_te).predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    y_pred = probs.argmax(-1)

    metrics = compute_metrics(test["label"].values, y_pred, probs[:, 1])
    save_experiment("distilbert", setting, metrics,
                    {"val_macro_f1": float(val_f1), "epochs": epochs, "max_len": max_len,
                     "train_size": int(len(train)),
                     "train_subset": subset if subset else "full training split"})
    save_predictions("distilbert", setting, test, y_pred, probs[:, 1])

    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    print(f"[{setting}] test macro-F1 = {metrics['macro_f1']:.4f}  -> saved to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=list(C.INPUT_SETTINGS), default=None)
    ap.add_argument("--subset", type=int, default=C.BERT_TRAIN_SUBSET)
    ap.add_argument("--epochs", type=int, default=C.BERT_EPOCHS)
    ap.add_argument("--batch", type=int, default=C.BERT_BATCH_SIZE, help="lower it if you run out of GPU memory")
    a = ap.parse_args()
    print("GPU available:", torch.cuda.is_available())
    for s in ([a.setting] if a.setting else C.INPUT_SETTINGS):
        run_setting(s, a.subset, a.epochs, a.batch)


if __name__ == "__main__":
    main()
