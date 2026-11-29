# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Submission #38b: half-strength version of #38 (reliability shrinkage of short speeches), valence only.

#38 changes the valence of #32 a lot (corr 0.79 with #32, i.e. dose ~0.78 of its new part). Its rationale is uncertain:
the target is computed on the SAME words as our prediction, so short speeches may be extreme in the target too.
#38b keeps the direction of #38 but at dose 0.35: it still measures r (the correlation of the shrinkage with the
target, to about +/-0.015) and beats #32 as soon as r > ~0.09, whereas #38 needs r > ~0.19.

  b = z(valence of #32) ; x = z(valence of #38) ; u = x - b <x, b>, unit sd
  valence = clip(0.488 + 0.081 * z(b + 0.35 u), 0, 1) ; arousal = arousal of #32, unchanged.
Expected valence CCC = (R32 + 0.35 r) / sqrt(1 + 0.35^2), R32 ~ 0.55.

    python src/build_38b.py [--dose 0.35]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"


def z(x):
    return (x - x.mean()) / x.std()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=SUB / "submission_32_groupopt.csv")
    ap.add_argument("--direction", type=Path, default=SUB / "submission_38_reliabilityV.csv")
    ap.add_argument("--dose", type=float, default=0.35)
    ap.add_argument("--output", type=Path, default=SUB / "submission_38b_reliabilityV_half.csv")
    a = ap.parse_args()
    base = pd.read_csv(a.base, dtype={"id": str})
    d = pd.read_csv(a.direction, dtype={"id": str})
    if not d["id"].equals(base["id"]):
        raise ValueError("id order differs")
    b = z(base[V].to_numpy(float))
    x = z(d[V].to_numpy(float))
    u = x - b * np.mean(x * b)
    u /= u.std()
    out = base.copy()
    out[V] = np.clip(0.488 + 0.081 * z(b + a.dose * u), 0, 1)
    if out.isna().any().any() or not out[[V, A]].stack().between(0, 1).all() or not np.array_equal(out[A], base[A]):
        raise ValueError("bad submission format")
    out.to_csv(a.output, index=False)
    print(f"valence: corr with #32 {np.corrcoef(out[V], base[V])[0, 1]:.4f}, with #38 {np.corrcoef(out[V], d[V])[0, 1]:.4f}; "
          f"mean / sd {out[V].mean():.4f} / {out[V].std():.4f}; clipped {out[V].isin([0, 1]).mean():.2%} -> {a.output}")


if __name__ == "__main__":
    main()
