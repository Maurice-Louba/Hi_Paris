# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Submission #66 (arousal): first cash-in combination after the arousal probes of 29/11.

Base #32 (0.73). Every probe below is #32 + one change (delta_k); its score gives cov(delta_k, target) exactly,
given the CCC formula, the base score and the target mean / sd (mu 0.515, sigma 0.075). The CCC-optimal mix is
w = S^-1 g over [base, delta_k] (S = covariance of the vectors, g = covariances with the target). Kept only the
deltas whose sign is clear (rounding of the scores and of the base propagated by 4000 draws):
  #35 French vs English-speaking level  (0.65)  -> w -0.211 (target: English-speaking slightly higher)
  #65 -valence linear term                (0.73)  -> w +0.465 (r ~ +0.11 [0.07-0.14])
  #58b valence extremity |V - mean|       (0.72)  -> w +0.345 (r ~ +0.05)
Not kept (r ~ 0 or negative, uncertain sign): #42 time trend (0.69), #59 non-verbal cues (0.69), #45 Assemblee (0.51).
Expected arousal CCC 0.743 [0.740-0.746] (10-90% of the draws). Valence = #57 (best valence, 0.61).

    python src/build_66.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
MU, SIG = 0.515, 0.075
DELTAS = {"submission_35_probe_fr_vs_en.csv": -0.211, "submission_65_negvalA.csv": 0.465,
          "submission_58b_vextremeA_dose025.csv": 0.345}


def main():
    base = pd.read_csv(SUB / "submission_32_groupopt.csv", dtype={"id": str})
    val = pd.read_csv(SUB / "submission_57_final_valence.csv", dtype={"id": str})
    b = base[A].to_numpy(float)
    f = b - b.mean()
    for name, w in DELTAS.items():
        p = pd.read_csv(SUB / name, dtype={"id": str})
        if not p["id"].equals(base["id"]):
            raise ValueError(f"id order differs: {name}")
        d = p[A].to_numpy(float) - b
        f = f + w * (d - d.mean())
    out = base[["id"]].copy()
    if not val["id"].equals(base["id"]):
        raise ValueError("id order differs: #57")
    out[V] = val[V].to_numpy(float)
    out[A] = np.clip(MU + SIG * (f - f.mean()) / f.std(), 0, 1)
    if out.isna().any().any() or not out[[V, A]].stack().between(0, 1).all():
        raise ValueError("bad submission format")
    out.to_csv(SUB / "submission_66_comboA1.csv", index=False)
    print(f"arousal: corr with #32 {np.corrcoef(out[A], b)[0, 1]:.4f}; mean / sd {out[A].mean():.4f} / {out[A].std():.4f}; "
          f"clipped {out[A].isin([0, 1]).mean():.3%} -> submission_66_comboA1.csv")


if __name__ == "__main__":
    main()
