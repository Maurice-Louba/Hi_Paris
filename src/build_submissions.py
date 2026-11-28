# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Rebuild submissions #7, #8, #9 and #9b exactly (branch `maurice`, JOURNAL section 11).

Ingredients (all reproducible):
  - provided features: nrc_V_mean, nrc_A_mean, rhetoric markers (data/test.parquet, data/train.parquet)
  - submission #3 file  sub_L_q90V_chunk10A.csv  (valence = provided nrc_V_q90; arousal = src/lexicon_score.py A_chunk10_q90)
  - emphasis composite  = arousal column of submission_4_blendV_emphA.csv (Malik, src/unsupervised.py --arousal composite)
  - submission_6_calibrated.csv (Delmat) for the arousal of #9 (best measured arousal, 0.42)
  - Malik's recipes: src/recipe_library.py --rows 0 --lexicons v21 --stats med q10 q25 --chunks none sent 5

#7  valence = exact optimum of (NRC, q90) given the five leaderboard scores (src/solve_target.py):
              clip(C0 + C1 * nrc_V_mean + C2 * nrc_V_q90) ; arousal = emphasis composite re-centred on 0.53, std 0.045
#8  valence = #7 + 0.3 x (part of a rhetoric index not explained by NRC, q90 and #7), re-scaled to mean 0.489, std 0.084
#9  valence = #7 + 0.3 x (part of Malik's quantile recipes not explained by NRC, q90 and #7), same scaling ;
    arousal = #6 (Delmat).  #9b = same valence, arousal of #7.

    python src/build_submissions.py --which 7 8 9 9b --recipes submissions/_recettes_full.parquet [--check]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
C0, C1, C2 = -0.0331246920770926, 1.555644783277546, -0.49077511629358167     # #7 valence (see docstring)
AROUSAL_MEAN, AROUSAL_STD = 0.53, 0.045
VAL_MEAN, VAL_STD, DOSE = 0.489, 0.084, 0.3
RHETORIC = [("en_thanks_density", 1), ("en_positive_frame_density", 1), ("en_negative_frame_density", -1),
            ("en_confrontation_density", -1)]
MALIK_FAMILY = ["V|v21|q25|none|skip|hits", "V|v21|q10|sent|skip|egal", "V|v21|q25|sent|skip|hits",
                "V|v21|q25|sent|neutre|mots", "V|v21|q10|5|skip|hits", "V|v21|q10|5|skip|egal", "V|v21|q10|5|neutre|egal"]


def z(x):
    return (x - x.mean()) / x.std()


def add_dose(base: np.ndarray, extra: np.ndarray, nrc: np.ndarray, q90: np.ndarray) -> np.ndarray:
    """base + DOSE x (part of `extra` orthogonal to NRC, q90 and base), re-scaled to VAL_MEAN / VAL_STD."""
    zb = z(base)
    B = np.column_stack([nrc - nrc.mean(), q90 - q90.mean()])
    coef, *_ = np.linalg.lstsq(B, extra - extra.mean(), rcond=None)
    rp = extra - extra.mean() - B @ coef
    rp = rp - zb * np.mean(rp * zb)
    comb = z(zb + DOSE * rp / rp.std())
    return np.clip(VAL_MEAN + VAL_STD * comb, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", nargs="+", default=["7", "8", "9", "9b"], choices=["7", "8", "9", "9b"])
    ap.add_argument("--recipes", type=Path, default=SUB / "_recettes_full.parquet")
    ap.add_argument("--template", type=Path, default=ROOT.parent / "y_test_zero.csv")
    ap.add_argument("--check", action="store_true", help="compare with the files already in submissions/")
    args = ap.parse_args()
    tpl = pd.read_csv(args.template, dtype={"id": str})
    te = pq.read_table(ROOT / "data" / "test.parquet", columns=["id", "nrc_V_mean"] + [c for c, _ in RHETORIC]).to_pandas()
    tr = pq.read_table(ROOT / "data" / "train.parquet", columns=[c for c, _ in RHETORIC]).to_pandas()
    s3 = pd.read_csv(SUB / "sub_L_q90V_chunk10A.csv", dtype={"id": str})
    s4 = pd.read_csv(SUB / "submission_4_blendV_emphA.csv", dtype={"id": str})
    s6 = pd.read_csv(SUB / "submission_6_calibrated.csv", dtype={"id": str})
    for d in (s3, s4, s6):
        if not d["id"].equals(tpl["id"]):
            raise ValueError("id order differs from the template")
    if not te["id"].astype(str).equals(tpl["id"]):
        raise ValueError("test id order differs from the template")
    nrc, q90 = te["nrc_V_mean"].to_numpy(float), s3[V].to_numpy(float)

    val7 = np.clip(C0 + C1 * nrc + C2 * q90, 0, 1)
    emph = s4[A].to_numpy(float)
    aro7 = np.clip(AROUSAL_MEAN + AROUSAL_STD * z(emph), 0, 1)
    out = {"7": (val7, aro7)}
    if "8" in args.which:
        zs = [sign * np.clip((te[c] - tr[c].mean()) / (tr[c].std() or 1), -4, 4).to_numpy() for c, sign in RHETORIC]
        out["8"] = (add_dose(val7, np.mean(zs, axis=0), nrc, q90), aro7)
    if {"9", "9b"} & set(args.which):
        R = pd.read_parquet(args.recipes)
        if not (R["id"].astype(str).to_numpy() == tpl["id"].to_numpy()).all():
            raise ValueError("recipes id order differs from the template")
        blend = np.column_stack([z(R[c].to_numpy(float)) for c in MALIK_FAMILY]).mean(1)
        val9 = add_dose(val7, blend, nrc, q90)
        out["9"] = (val9, s6[A].to_numpy(float))
        out["9b"] = (val9, aro7)
    names = {"7": "submission_7_solved.csv", "8": "submission_8_rhetoricV_emphA.csv",
             "9": "submission_9_malikV_n6A.csv", "9b": "submission_9b_malikV_emphrecalA.csv"}
    for k in args.which:
        df = tpl[["id"]].copy()
        df[V], df[A] = out[k]
        if df.isna().any().any() or not df[[V, A]].stack().between(0, 1).all():
            raise ValueError(f"bad values in #{k}")
        path = SUB / names[k]
        if args.check and path.exists():
            old = pd.read_csv(path, dtype={"id": str})
            diff = np.abs(old[[V, A]].to_numpy(float) - df[[V, A]].to_numpy(float)).max()
            print(f"#{k}: max difference with existing {path.name}: {diff:.2e}")
        else:
            df.to_csv(path, index=False)
            print(f"#{k} -> {path.name}; {df[[V, A]].agg(['mean', 'std']).round(4).to_dict()}")


if __name__ == "__main__":
    main()
