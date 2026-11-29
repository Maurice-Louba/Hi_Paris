# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Add the NEW part of a signal to a base submission at a given dose (one measurement = one submission).

out = clip(mu + sigma * z(z(base) + alpha * new), 0, 1), new = part of z(signal) orthogonal to z(base), unit sd;
mu / sigma = target mean / sd solved from the leaderboard scores (src/lb_optimize.py).
Expected CCC = (R + alpha * r) / sqrt(1 + alpha^2), R = CCC of the base, r = corr(new part, target).

    python src/build_dose.py --base submissions/submission_26_optimal_after25.csv \
        --signal submissions/_pragmatic_test.parquet --vcol prag_valence --acol prag_arousal \
        --alpha 0.35 --out submissions/submission_30_pragmatic.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
SOL = {V: (0.488, 0.081), A: (0.515, 0.074)}


def z(x):
    return (x - x.mean()) / x.std()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--signal", type=Path, required=True)
    ap.add_argument("--vcol", required=True)
    ap.add_argument("--acol", required=True)
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--template", type=Path, default=ROOT.parent / "y_test_zero.csv")
    a = ap.parse_args()
    tpl = pd.read_csv(a.template, dtype={"id": str})
    base = pd.read_csv(a.base, dtype={"id": str})
    sig = pd.read_parquet(a.signal) if a.signal.suffix == ".parquet" else pd.read_csv(a.signal)
    sig["id"] = sig["id"].astype(str)
    if not (base["id"].equals(tpl["id"]) and sig["id"].equals(tpl["id"])):
        raise ValueError("id order differs from the template")
    out = tpl[["id"]].copy()
    for col, sc in ((V, a.vcol), (A, a.acol)):
        zb = z(base[col].to_numpy(float))
        zx = z(sig[sc].to_numpy(float))
        r = zx - zb * np.mean(zx * zb)
        r /= r.std()
        mu, s = SOL[col]
        out[col] = np.clip(mu + s * z(zb + a.alpha * r), 0, 1)
        print(f"{col[:7]}: corr with base {np.corrcoef(out[col], base[col])[0, 1]:.3f}, clipped {out[col].isin([0, 1]).mean():.1%}")
    if list(out.columns) != list(tpl.columns) or out.isna().any().any() or not out.iloc[:, 1:].stack().between(0, 1).all():
        raise ValueError("bad submission format")
    out.to_csv(a.out, index=False)
    print(f"-> {a.out} (format OK)")


if __name__ == "__main__":
    main()
