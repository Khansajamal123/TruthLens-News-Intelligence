"""Run the whole pipeline in order:  python run_all.py  [--skip-bert] [--bert-subset 20000]"""
import argparse
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--skip-bert", action="store_true", help="only run the TF-IDF experiments (no GPU needed)")
ap.add_argument("--bert-subset", type=int, default=None)
ap.add_argument("--skip-isot", action="store_true")
a = ap.parse_args()

steps = [["-m", "src.data_prep"], ["-m", "src.train_tfidf"]]
if not a.skip_bert:
    steps.append(["-m", "src.train_distilbert"] + (["--subset", str(a.bert_subset)] if a.bert_subset else []))
steps += [["-m", "src.evaluate"], ["-m", "src.error_analysis"]]
if not a.skip_isot:
    steps.append(["-m", "src.isot_check"])

for s in steps:
    print("\n" + "=" * 70 + f"\n>>> python {' '.join(s)}\n" + "=" * 70, flush=True)
    subprocess.run([sys.executable, *s], check=True)
print("\nAll done. Start the demo with:  streamlit run app/Home.py")
