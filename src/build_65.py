# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Submission #65 (arousal only; first named #59, renamed: Maurice's #59 is the non-verbal cues file): a LINEAR valence term in the arousal prediction.

Our arousal (#32) never used the valence prediction itself. In our predictions arousal and valence are positively
correlated (corr(A #32, V #57) = 0.41; French 0.47, English 0.09), while in emotion lexicons and sentiment models
arousal tends to go with NEGATIVE valence (anger, indignation; NRC VAD word level: V-A corr ~ -0.3). #59 measures
the signed link: it adds to #32 the part of -valence(#57) not explained by the arousal of #32, at dose 0.3.
#58b tested the U-shaped link |V - mean| (r ~ +0.05); this file tests the linear one.

  b = z(arousal of #32) ; x = z(-valence of #57) ; u = x - b <x, b>, unit sd
  arousal = clip(0.515 + 0.075 * z(b + 0.3 u), 0, 1) ; valence = valence of #32 (not scored).
Expected arousal CCC = (0.73 + 0.3 r) / sqrt(1 + 0.3^2): 0.70 (r=0), 0.73 (r=0.1), 0.76 (r=0.2), 0.79 (r=0.3);
a NEGATIVE r (score below 0.70) is just as useful: the final file then uses +valence.

    python src/build_65.py [--dose 0.3] [--sign -1]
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
    ap.add_argument("--valence-from", type=Path, default=SUB / "submission_57_final_valence.csv")
    ap.add_argument("--dose", type=float, default=0.3)
    ap.add_argument("--sign", type=float, default=-1.0)
    ap.add_argument("--output", type=Path, default=SUB / "submission_65_negvalA.csv")
    a = ap.parse_args()
    base = pd.read_csv(a.base, dtype={"id": str})
    vf = pd.read_csv(a.valence_from, dtype={"id": str})
    if not vf["id"].equals(base["id"]):
        raise ValueError("id order differs")
    b = z(base[A].to_numpy(float))
    x = z(a.sign * vf[V].to_numpy(float))
    u = x - b * np.mean(x * b)
    print(f"new part of the signal vs arousal #32: {u.var():.0%} of its variance")
    u /= u.std()
    out = base.copy()
    out[A] = np.clip(0.515 + 0.075 * z(b + a.dose * u), 0, 1)
    if out.isna().any().any() or not out[[V, A]].stack().between(0, 1).all() or not np.array_equal(out[V], base[V]):
        raise ValueError("bad submission format")
    out.to_csv(a.output, index=False)
    print(f"arousal: corr with #32 {np.corrcoef(out[A], base[A])[0, 1]:.4f}; mean / sd {out[A].mean():.4f} / "
          f"{out[A].std():.4f}; clipped {out[A].isin([0, 1]).mean():.2%} -> {a.output}")


if __name__ == "__main__":
    main()
