# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Submission #69 (arousal only): valence-arousal link on English-speaking speeches only, base #70.

#65 (-valence of #57 added to the arousal of #32) showed a positive link, r ~ 0.11. Our French arousal already
goes with valence; #69 adds -valence on the English-speaking half only.

  x = -valence of #57, set to 0 on French speeches (source in {assemblee, senat}), centred on English-speaking ones
  b = z(arousal of #70) ; u = part of z(x) orthogonal to b, unit sd
  arousal = clip(0.515 + 0.075 * z(b + 0.3 u), 0, 1) ; valence = valence of #70.
Expected arousal CCC = (0.748 + 0.3 r) / 1.044: 0.72 (r=0), 0.75 (r=0.1), 0.78 (r=0.2).

    python src/build_69.py [--dose 0.3]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build_68 import BASE, SUB, A, V, finish, new_part, z

ROOT = Path(__file__).resolve().parents[1]


def negval_en_signal(ids):
    vf = pd.read_csv(SUB / "submission_57_final_valence.csv", dtype={"id": str})
    if not vf["id"].equals(ids):
        raise ValueError("id order differs (#57)")
    t = pq.read_table(ROOT / "data" / "test.parquet", columns=["id", "source"]).to_pandas()
    if not t["id"].astype(str).equals(ids):
        raise ValueError("id order differs (data/test.parquet)")
    fr = t["source"].astype(str).isin(["assemblee", "senat"]).to_numpy()
    x = -vf[V].to_numpy(float)
    x[~fr] -= x[~fr].mean()
    x[fr] = 0.0
    return x, fr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dose", type=float, default=0.3)
    ap.add_argument("--output", type=Path, default=SUB / "submission_69_negvalEN.csv")
    a = ap.parse_args()
    base = pd.read_csv(BASE, dtype={"id": str})
    b = z(base[A])
    x, fr = negval_en_signal(base["id"])
    u, share = new_part(x, b)
    print(f"French rows {fr.mean():.1%}; new part of -valence(EN) vs arousal #70: {share:.1%} of its variance")
    finish(base, b, u, a.dose, a.output)


if __name__ == "__main__":
    main()
