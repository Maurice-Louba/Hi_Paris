# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Submission #38: reliability shrinkage of the valence of #32 (arousal unchanged, submit in valence only).

Short speeches give noisy predictions, yet in #32 they had the MOST extreme valences (sd 0.164 for speeches with
1-2 NRC words vs ~0.06 for long ones). Reliability of a speech (Spearman-Brown, no target used):
  N_i = s2w / n_i  (noise variance of the mean of n_i lexicon words, s2w = pooled within-speech word variance)
  S   = var(nrc_V_mean) - mean(N_i)   (signal variance across speeches)
  rel_i = S / (S + N_i)
Each prediction is shrunk toward the mean of its group (parliament x length class) by rel_i, then rescaled to the
target mean / sd (0.488 / 0.081). On raw NRC this raises the correlation with the speech content by x1.24.

    python src/build_38.py [--check]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
V = "valence_chunks_weighted_mean"
BASE = ROOT / "submissions" / "submission_32_groupopt.csv"
OUT = ROOT / "submissions" / "submission_38_reliabilityV.csv"


def build(template):
    t = pd.read_csv(template, dtype={"id": str})
    b = pd.read_csv(BASE, dtype={"id": str})
    f = pq.read_table(ROOT / "data" / "test.parquet", columns=["id", "source", "nrc_V_mean", "nrc_V_std", "nrc_hit_count_log"]).to_pandas()
    if not (b["id"].equals(t["id"]) and f["id"].astype(str).equals(t["id"])):
        raise ValueError("id order differs from the template")
    src = f["source"].astype(str).to_numpy()
    n = np.expm1(f["nrc_hit_count_log"].to_numpy()).clip(1, None)
    m = f["nrc_V_mean"].to_numpy()
    s2w = np.nanmean(f["nrc_V_std"].to_numpy()[n >= 10] ** 2)
    N = s2w / n
    S = m.var() - N.mean()
    rel = S / (S + N)
    x = b[V].to_numpy(float)
    cls = np.digitize(n, [3, 6, 21, 81])
    key = (pd.Series(src) + "_" + pd.Series(cls).astype(str)).to_numpy()
    gm = pd.Series(x).groupby(key).transform("mean").to_numpy()
    y = gm + rel * (x - gm)
    o = b.copy()
    o[V] = np.clip(0.488 + 0.081 * (y - y.mean()) / y.std(), 0, 1)
    if list(o.columns) != list(t.columns) or o.isna().any().any() or not o.iloc[:, 1:].stack().between(0, 1).all():
        raise ValueError("bad submission format")
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", type=Path, default=ROOT.parent / "y_test_zero.csv")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    o = build(a.template)
    if a.check and OUT.exists():
        old = pd.read_csv(OUT, dtype={"id": str})
        print(f"max difference with {OUT.name}: {np.abs(old[V].to_numpy() - o[V].to_numpy()).max():.2e}")
    else:
        o.to_csv(OUT, index=False)
        print(f"-> {OUT}")


if __name__ == "__main__":
    main()
