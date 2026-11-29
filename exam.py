# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Code assessment: load 10,000 rows, pre-process, predict with the saved checkpoint, check and save.

    python exam.py        # train.csv in the current directory
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from final_inference import TARGETS, predict_frame  # noqa: E402


def main():
    t0 = time.time()

    df = pd.read_csv('train.csv', nrows=10000)

    t1 = time.time()
    
    out = predict_frame(df)
    t2 = time.time()
    assert len(out) == len(df) and not out.isna().any().any(), "missing rows or values"
    assert out[TARGETS].stack().between(0, 1).all(), "values outside [0, 1]"
    out.to_csv("preds_10k.csv", index=False)
    print(f"load {t1 - t0:.1f}s, pre-processing + inference {t2 - t1:.1f}s")
    print(f"{len(out):,} rows, no missing value, all values in [0, 1] -> preds_10k.csv")
    print(out[TARGETS].describe().loc[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
