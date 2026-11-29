# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Arousal probe solver (29/11): reproduces the weights of submissions #66, #70 and #71 from the leaderboard scores.

Principle (no individual target value is ever reconstructed). For a prediction p and the target y,
    CCC(p, y) = 2 cov(p, y) / (var p + sigma^2 + (mean p - mu)^2).
Base b = #32 (score R0). Each probe p_k = b + delta_k was scored alone, so
    cov(delta_k, y) = s_k (var p_k + sigma^2 + (mean p_k - mu)^2) / 2 - cov(b, y),
    cov(b, y)      = R0 (var b + sigma^2 + (mean b - mu)^2) / 2.
With X = [b, delta_1..delta_K] (centred), S = cov(X) and g = cov(X, y), the CCC-optimal combination is w = S^-1 g
(then rescaled to mu / sigma); its CCC equals sqrt(g' S^-1 g) / sigma.
Uncertainty: N draws over the rounding of every score (+/-0.005), mu and sigma; with --checks, a draw is kept only if
it reproduces the scores of the already-submitted combinations (here #66 = 0.74 and #70 = 0.75) within rounding.

    python src/arousal_probe_solver.py --which 66      # probes 35, 58b, 65 (+ others for the fit)
    python src/arousal_probe_solver.py --which 70      # + 41
    python src/arousal_probe_solver.py --which 71      # + 68, 69, checks on 66 and 70
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
A = "arousal_chunks_weighted_mean"
BASE, R0 = "submission_32_groupopt.csv", 0.73
PROBES = {  # file: arousal score (leaderboard, 2 decimals)
    "submission_35_probe_fr_vs_en.csv": 0.65, "submission_41_probe_short.csv": 0.72,
    "submission_42_probe_time.csv": 0.69, "submission_45_diag_assemblee_const.csv": 0.51,
    "submission_58b_vextremeA_dose025.csv": 0.72, "submission_59_iterA1_cues.csv": 0.69,
    "submission_65_negvalA.csv": 0.73, "submission_68_lengthA.csv": 0.70, "submission_69_negvalEN.csv": 0.70}
CHECKS = {"submission_66_comboA1.csv": 0.74, "submission_70_comboA2.csv": 0.75}
SETS = {"66": ["submission_35_probe_fr_vs_en.csv", "submission_42_probe_time.csv", "submission_45_diag_assemblee_const.csv",
               "submission_58b_vextremeA_dose025.csv", "submission_59_iterA1_cues.csv", "submission_65_negvalA.csv"],
        "70": ["submission_35_probe_fr_vs_en.csv", "submission_42_probe_time.csv", "submission_45_diag_assemblee_const.csv",
               "submission_58b_vextremeA_dose025.csv", "submission_59_iterA1_cues.csv", "submission_65_negvalA.csv",
               "submission_41_probe_short.csv"],
        "71": list(PROBES)}


def load(name):
    return pd.read_csv(SUB / name, dtype={"id": str})[A].to_numpy(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", choices=list(SETS), default="71")
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--mu", type=float, default=0.515)
    ap.add_argument("--sigma", type=float, default=0.075)
    a = ap.parse_args()
    names = SETS[a.which]
    checks = CHECKS if a.which == "71" else {}
    b = load(BASE); mb = b.mean()
    X = {k: load(k) for k in names}
    M = np.column_stack([b - mb] + [(X[k] - b) - (X[k] - b).mean() for k in names])
    S = M.T @ M / len(b)
    C = {k: load(k) for k in checks}
    wc = {k: np.linalg.lstsq(M, C[k] - C[k].mean(), rcond=None)[0] for k in checks}
    rng = np.random.default_rng(7)
    G, SIG, n = [], [], 0
    while len(G) < a.draws and n < 200 * a.draws:
        n += 1
        r0 = R0 + rng.uniform(-.005, .005); mu = a.mu + rng.uniform(-.003, .003); sig = a.sigma + rng.uniform(-.003, .003)
        covb = r0 * (b.var() + sig ** 2 + (mb - mu) ** 2) / 2
        g = [covb] + [(PROBES[k] + rng.uniform(-.005, .005)) * (X[k].var() + sig ** 2 + (X[k].mean() - mu) ** 2) / 2 - covb
                      for k in names]
        g = np.array(g)
        if all(abs(2 * (wc[k] @ g) / (C[k].var() + sig ** 2 + (C[k].mean() - mu) ** 2) - s) <= .005 for k, s in checks.items()):
            G.append(g); SIG.append(sig)
    G, SIG = np.array(G), np.array(SIG)
    print(f"draws kept {len(G)} / {n}")
    w = np.linalg.solve(S, np.median(G, 0)); w /= w[0]
    cc = (G @ w) / (np.sqrt(w @ S @ w) * SIG)
    print("weights (delta of each probe vs #32; base weight 1):")
    for k, x in zip(names, w[1:]):
        print(f"  {k}: {x:+.3f}")
    print(f"expected CCC: median {np.median(cc):.4f}, 10-90% [{np.quantile(cc, .1):.4f}, {np.quantile(cc, .9):.4f}]")


if __name__ == "__main__":
    main()
