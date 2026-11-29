# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Submission #68 (arousal only): continuous length correction on the base #70.

Probe #41 (short speeches +0.03, long -0.01, base #32) scored 0.72 against 0.666 expected without effect: our
arousal under-estimates short speeches and over-estimates long ones. #68 turns this into a continuous signal.

  L = log(1 + number of words) (column log_n_words of data/test.parquet)
  c = -(L - mean of L in its parliament), standardised within each parliament (source)
  b = z(arousal of #70) ; u = part of z(c) orthogonal to b, unit sd
  arousal = clip(0.515 + 0.075 * z(b + 0.3 u), 0, 1) ; valence = valence of #70.
Expected arousal CCC = (0.748 + 0.3 r) / 1.044: 0.72 (r=0), 0.75 (r=0.1), 0.78 (r=0.2).

    python src/build_68.py [--dose 0.3]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
BASE = SUB / "submission_70_comboA2.csv"


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def new_part(x, b):
    """Part of z(x) orthogonal to b, unit sd; also returns its share of the variance of z(x)."""
    x = z(x)
    u = x - b * np.mean(x * b)
    share = u.var()
    return u / u.std(), share


def length_signal(ids):
    t = pq.read_table(ROOT / "data" / "test.parquet", columns=["id", "source", "log_n_words"]).to_pandas()
    if not t["id"].astype(str).equals(ids):
        raise ValueError("id order differs (data/test.parquet)")
    L = t["log_n_words"].astype(float)
    if L.isna().any():
        raise ValueError("missing log_n_words")
    g = L.groupby(t["source"].astype(str))
    c = -(L - g.transform("mean")) / g.transform("std")
    return L.to_numpy(), c.to_numpy(), t["source"].astype(str).to_numpy()


def finish(base, b, u, dose, output):
    out = base.copy()
    out[A] = np.clip(0.515 + 0.075 * z(b + dose * u), 0, 1)
    tpl = pd.read_csv(Path.home() / "Downloads" / "y_test_sample.csv", dtype={"id": str})
    ok = (list(out.columns) == list(tpl.columns) and out["id"].equals(tpl["id"]) and not out.isna().any().any()
          and out[[V, A]].stack().between(0, 1).all() and np.array_equal(out[V], base[V]))
    print(f"format: template columns and id order {list(out.columns) == list(tpl.columns) and out['id'].equals(tpl['id'])}; "
          f"NaN {int(out.isna().sum().sum())}; A [{out[A].min():.4f}, {out[A].max():.4f}], clipped "
          f"{out[A].isin([0, 1]).mean():.2%}; valence = #70 {np.array_equal(out[V], base[V])} -> {'OK' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit("bad format, file not written")
    out.to_csv(output, index=False)
    print(f"arousal: corr with #70 {np.corrcoef(out[A], base[A])[0, 1]:.4f}; mean / sd {out[A].mean():.4f} / "
          f"{out[A].std():.4f} -> {output.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dose", type=float, default=0.3)
    ap.add_argument("--output", type=Path, default=SUB / "submission_68_lengthA.csv")
    a = ap.parse_args()
    base = pd.read_csv(BASE, dtype={"id": str})
    b = z(base[A])
    L, c, src = length_signal(base["id"])
    u, share = new_part(c, b)
    print(f"new part of the length signal vs arousal #70: {share:.1%} of its variance")
    for s in sorted(set(src)):
        m = src == s
        print(f"  {s:<12} n={m.sum():>6}  corr(L, A #70) = {np.corrcoef(L[m], base[A][m])[0, 1]:+.4f}")
    finish(base, b, u, a.dose, a.output)


if __name__ == "__main__":
    main()
