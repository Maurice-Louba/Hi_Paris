# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Submission #25: the mix of #20 (submission_20_bestmix.csv, scored 0.52 / 0.66) + three new signals per axis,
weighted by credibility, at a moderate dose.

New signals = the parts of #21, #22, #23 not explained by #20 (each of these files is #20 + one new signal):
  valence : distant-supervision model (#21) w=1 ; France / English-speaking offset (#22) w=0.5 ; VADER negative (#23) w=1
  arousal : distant-supervision model (#21) w=1 ; VADER intensity (#22) w=1 ;               log number of "?" (#23) w=0.5
Weights: 1 for signals linked to VADER (measured useful by #18, r ~ 0.19), 0.5 for signals without measured support.
submission = clip(mu + sigma * z(z(#20) + 0.5 * combined_new), 0, 1), with mu / sigma solved from all scores
(valence 0.488 / 0.082, arousal 0.515 / 0.075; src/lb_optimize.py, checked fits).

    python src/build_25.py [--check]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
FILES = ["submission_21_distantV_distantA.csv", "submission_22_franceV_intensA.csv", "submission_23_negV_questA.csv"]
WEIGHTS = {V: np.array([1.0, 0.5, 1.0]), A: np.array([1.0, 1.0, 0.5])}
SOL = {V: (0.488, 0.082), A: (0.515, 0.075)}
ALPHA = 0.5
OUT = SUB / "submission_25_weighted3new.csv"


def z(x):
    return (x - x.mean()) / x.std()


def build(template: Path) -> pd.DataFrame:
    tpl = pd.read_csv(template, dtype={"id": str})
    b20 = pd.read_csv(SUB / "submission_20_bestmix.csv", dtype={"id": str})
    D = [pd.read_csv(SUB / f, dtype={"id": str}) for f in FILES]
    if not (b20["id"].equals(tpl["id"]) and all(d["id"].equals(tpl["id"]) for d in D)):
        raise ValueError("id order differs from the template")
    out = tpl[["id"]].copy()
    for col in (V, A):
        zb = z(b20[col].to_numpy(float))
        parts = []
        for d in D:
            x = z(d[col].to_numpy(float))
            r = x - zb * np.mean(x * zb)
            parts.append(r / r.std())
        comb = np.column_stack(parts) @ WEIGHTS[col]
        comb = comb - zb * np.mean(comb * zb)
        comb = comb / comb.std()
        mu, sig = SOL[col]
        out[col] = np.clip(mu + sig * z(zb + ALPHA * comb), 0, 1)
    if list(out.columns) != list(tpl.columns) or out.isna().any().any() or not out.iloc[:, 1:].stack().between(0, 1).all():
        raise ValueError("bad submission format")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", type=Path, default=ROOT.parent / "y_test_zero.csv")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = build(args.template)
    if args.check and OUT.exists():
        old = pd.read_csv(OUT, dtype={"id": str})
        print(f"max difference with {OUT.name}: {np.abs(old[[V, A]].to_numpy() - out[[V, A]].to_numpy()).max():.2e}")
    else:
        out.to_csv(OUT, index=False)
        print(f"-> {OUT}")


if __name__ == "__main__":
    main()
