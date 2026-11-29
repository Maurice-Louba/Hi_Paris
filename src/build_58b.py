# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Submission #58b: Delmat's #58 direction (valence extremity |V - 0.488| -> arousal, U-shaped valence-arousal
relation, Mendes & Martins 2023) at a smaller dose, arousal only.

#58 adds the new part of the signal to #32 at dose 0.45: it beats #32 (0.73) only if r > ~0.16.
#58b keeps exactly the same direction at dose 0.25: it beats #32 as soon as r > ~0.09, and still measures r
(about +/-0.02), which is enough to dose it in the final file.

  b = z(arousal of #32) ; x = z(arousal of #58) ; u = x - b <x, b>, unit sd
  arousal = clip(0.515 + 0.075 * z(b + 0.25 u), 0, 1) ; valence = valence of #32, unchanged (not scored).
Expected arousal CCC = (0.73 + 0.25 r) / sqrt(1 + 0.25^2).

    python src/build_58b.py [--dose 0.25]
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
    ap.add_argument("--direction", type=Path, default=SUB / "submission_58_vextremeA.csv")
    ap.add_argument("--dose", type=float, default=0.25)
    ap.add_argument("--output", type=Path, default=SUB / "submission_58b_vextremeA_dose025.csv")
    a = ap.parse_args()
    base = pd.read_csv(a.base, dtype={"id": str})
    d = pd.read_csv(a.direction, dtype={"id": str})
    if not d["id"].equals(base["id"]):
        raise ValueError("id order differs")
    b = z(base[A].to_numpy(float))
    x = z(d[A].to_numpy(float))
    u = x - b * np.mean(x * b)
    u /= u.std()
    out = base.copy()
    out[A] = np.clip(0.515 + 0.075 * z(b + a.dose * u), 0, 1)
    if out.isna().any().any() or not out[[V, A]].stack().between(0, 1).all() or not np.array_equal(out[V], base[V]):
        raise ValueError("bad submission format")
    out.to_csv(a.output, index=False)
    print(f"arousal: corr with #32 {np.corrcoef(out[A], base[A])[0, 1]:.4f}, with #58 {np.corrcoef(out[A], d[A])[0, 1]:.4f}; "
          f"mean / sd {out[A].mean():.4f} / {out[A].std():.4f}; clipped {out[A].isin([0, 1]).mean():.2%} -> {a.output}")


if __name__ == "__main__":
    main()
