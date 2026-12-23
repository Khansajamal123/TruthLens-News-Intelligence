"""Creates SMALL, RANDOM placeholder files shaped like WELFake and ISOT, only to check
that the code runs end to end without the real datasets.

The text is random word salad. Any scores you get on it mean nothing - never report them.

Run:  python tests/make_dummy_data.py --out tests/dummy_raw
"""
import argparse
import random
from pathlib import Path

import pandas as pd

COMMON = ("government official said report week state people year city president country public "
          "minister policy election vote meeting group plan law court police health market").split()
REALISH = "announced statement according spokesman percent quarter agency talks officials confirmed".split()
FAKEISH = "shocking truth exposed destroy outrage secret watch insane bombshell video wow".split()


def article(rng, real: bool, n):
    pool = COMMON * 3 + (REALISH if real else FAKEISH)
    return " ".join(rng.choice(pool) for _ in range(n))


def make(rng, n, reuters=True):
    rows = []
    for _ in range(n):
        real = rng.random() < 0.5
        title = article(rng, real, rng.randint(5, 14)).capitalize()
        text = article(rng, real, rng.randint(40, 400))
        if real and reuters:
            text = "WASHINGTON (Reuters) - " + text
        rows.append((title, text, real))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/dummy_raw")
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    rng = random.Random(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = make(rng, a.n)
    # Mimic the real file: 1 = fake in practice, with a few empties and duplicates
    wel = pd.DataFrame([(t, x, 0 if r else 1) for t, x, r in rows], columns=["title", "text", "label"])
    wel.loc[:20, "title"] = None
    wel = pd.concat([wel, wel.iloc[100:150]], ignore_index=True)
    wel.insert(0, "Unnamed: 0", range(len(wel)))
    wel.to_csv(out / "WELFake_Dataset.csv", index=False)

    iso = make(rng, 800)
    iso += [(t, x, r) for t, x, r in rows[:50]]          # some overlap with WELFake
    pd.DataFrame([(t, x, "politicsNews", "2017") for t, x, r in iso if r],
                 columns=["title", "text", "subject", "date"]).to_csv(out / "True.csv", index=False)
    pd.DataFrame([(t, x, "News", "2017") for t, x, r in iso if not r],
                 columns=["title", "text", "subject", "date"]).to_csv(out / "Fake.csv", index=False)
    print("Dummy files written to", out)


if __name__ == "__main__":
    main()
