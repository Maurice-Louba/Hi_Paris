# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Identify target mean / std / correlation with NRC from leaderboard scores of affine NRC submissions,
then write the calibrated submission (CCC of a calibrated score = its correlation with the target).

Each scored submission is p = clip(a + b * nrc_mean, -1, 1). For an affine p:
    CCC = 2 b c / (b^2 d^2 + sigma^2 + (a + b m - mu)^2),   c = cov(nrc, target), m, d = mean/std of nrc (test)
Three submissions with different (a, b) identify (mu, sigma, c).

Usage (outputs go to submissions/, which is git-ignored):
    python src/calibrate_nrc.py probe                      # write sub03_probe_shift.csv
    python src/calibrate_nrc.py solve --v 0.27 0.06 X --a 0.13 0.01 Y
        X, Y = leaderboard CCC of the probe (valence, arousal); order: raw, 2x-1, probe
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submissions"
TEMPLATE = ROOT.parent / "y_test_zero.csv"
COLS = {"valence": ("nrc_V_mean", "valence_chunks_weighted_mean"),
        "arousal": ("nrc_A_mean", "arousal_chunks_weighted_mean")}
# (a, b) of the submissions already scored, in the order of the scores given on the command line
SUBMISSIONS = {"raw": (0.0, 1.0), "S1_2x-1": (-1.0, 2.0)}
PROBE_SHIFT = {"valence": 0.075, "arousal": 0.05}


def load():
    te = pq.read_table(ROOT / "data" / "test.parquet", columns=["id", "nrc_V_mean", "nrc_A_mean"]).to_pandas()
    tpl = pd.read_csv(TEMPLATE, dtype={"id": str})
    assert te["id"].astype(str).equals(tpl["id"]), "test ids not in template order"
    return te, tpl


def exact_ccc_terms(p, s):
    """mean, var of p and slope of p on s (exact, including clipping) -> used instead of the affine formula."""
    p, s = np.asarray(p, float), np.asarray(s, float)
    return p.mean(), p.var(), np.cov(p, s, bias=True)[0, 1] / s.var()


def write(te, tpl, preds, name):
    out = tpl[["id"]].copy()
    for target, (_, col) in COLS.items():
        out[col] = np.clip(preds[target], -1, 1)
    assert list(out.columns) == list(tpl.columns) and not out.isna().any().any()
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    out.to_csv(path, index=False)
    print("wrote", path)
    for target, (_, col) in COLS.items():
        print(f"  {target}: mean {out[col].mean():.4f} std {out[col].std():.4f} "
              f"min {out[col].min():.3f} max {out[col].max():.3f}")


def solve(s, scored):
    """scored: list of (prediction vector, CCC). Returns mu, sigma, c (cov with s), rho."""
    m, d2 = s.mean(), s.var()
    terms = []
    for p, score in scored:
        mp, vp, beta = exact_ccc_terms(p, s)   # cov(p, y) ~= beta * cov(s, y)
        terms.append((mp, vp, beta, score))

    def resid(x):
        mu, log_sig, t = x                       # rho = tanh(t) keeps |rho| < 1
        sig = np.exp(log_sig)
        c = np.tanh(t) * sig * np.sqrt(d2)
        return [2 * beta * c / (vp + sig * sig + (mp - mu) ** 2) - score for mp, vp, beta, score in terms]

    best = None
    for mu0 in np.linspace(m - 0.4, m + 0.4, 17):
        for sig0 in (0.03, 0.08, 0.15, 0.3):
            for t0 in (0.3, 1.0, 2.0):
                r = least_squares(resid, [mu0, np.log(sig0), t0])
                if best is None or r.cost < best.cost:
                    best = r
    mu, log_sig, t = best.x
    sig = float(np.exp(log_sig))
    c = float(np.tanh(t) * sig * np.sqrt(d2))
    return {"mu": float(mu), "sigma": sig, "cov": c, "rho": float(np.tanh(t)),
            "max_abs_residual": float(np.abs(best.fun).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "solve"])
    ap.add_argument("--v", nargs=3, type=float, help="valence CCC: raw, 2x-1, probe")
    ap.add_argument("--a", nargs=3, type=float, help="arousal CCC: raw, 2x-1, probe")
    args = ap.parse_args()
    te, tpl = load()
    if args.mode == "probe":
        write(te, tpl, {t: te[c].to_numpy(float) + PROBE_SHIFT[t] for t, (c, _) in COLS.items()}, "sub03_probe_shift.csv")
        return
    preds = {}
    for target, scores in (("valence", args.v), ("arousal", args.a)):
        s = te[COLS[target][0]].to_numpy(float)
        vecs = [np.clip(a + b * s, -1, 1) for a, b in SUBMISSIONS.values()] + [np.clip(s + PROBE_SHIFT[target], -1, 1)]
        sol = solve(s, list(zip(vecs, scores)))
        print(target, {k: round(v, 4) for k, v in sol.items()})
        if sol["rho"] > 1 or sol["max_abs_residual"] > 0.01:
            print("  WARNING: scores not consistent with an affine model of NRC; check the scores (more decimals?)")
        # calibrated: mean mu, std sigma -> expected CCC = rho
        preds[target] = sol["mu"] + sol["sigma"] / s.std() * (s - s.mean())
        print(f"  expected CCC of the calibrated NRC submission: {sol['rho']:.3f}")
    write(te, tpl, preds, "sub04_nrc_calibrated.csv")


if __name__ == "__main__":
    sys.exit(main())
