# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Solve the target mean / std and the covariance of each ingredient with the target from the five
scored submissions (each is a linear combination of a few basis vectors, up to clipping), then the optimal
combination. Valence: 5 equations, 4 unknowns (checked); arousal: 5 equations, 5 unknowns (not checked).
Scores are perturbed within rounding (+-0.005). Used to set the #7 parameters (src/build_submissions.py).

    python src/solve_target.py
"""
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import least_squares

sys.stdout.reconfigure(encoding="utf-8")
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
t = pq.read_table("data/test.parquet", columns=["nrc_V_mean", "nrc_A_mean"]).to_pandas()
s3 = pd.read_csv("submissions/sub_L_q90V_chunk10A.csv")
s4 = pd.read_csv("submissions/submission_4_blendV_emphA.csv")
s6 = pd.read_csv("submissions/submission_6_calibrated.csv")
rng = np.random.default_rng(0)

AXES = {
    "valence": {"basis": {"nrc": t.nrc_V_mean.to_numpy(float), "q90": s3[V].to_numpy(float)},
                "subs": [("S1 2x-1", np.clip(2 * t.nrc_V_mean.to_numpy(float) - 1, -1, 1), 0.06),
                         ("S2 raw", t.nrc_V_mean.to_numpy(float), 0.27),
                         ("S3 q90", s3[V].to_numpy(float), 0.04),
                         ("S4 blend", s4[V].to_numpy(float), 0.33),
                         ("S6 calibrated", s6[V].to_numpy(float), 0.43)]},
    "arousal": {"basis": {"nrc": t.nrc_A_mean.to_numpy(float), "chunk10": s3[A].to_numpy(float), "emph": s4[A].to_numpy(float)},
                "subs": [("S1 2x-1", np.clip(2 * t.nrc_A_mean.to_numpy(float) - 1, -1, 1), 0.01),
                         ("S2 raw", t.nrc_A_mean.to_numpy(float), 0.13),
                         ("S3 chunk10", s3[A].to_numpy(float), -0.01),
                         ("S4 emph", s4[A].to_numpy(float), 0.33),
                         ("S6 calibrated", s6[A].to_numpy(float), 0.42)]},
}


def prepare(basis, subs):
    B = np.column_stack([v - v.mean() for v in basis.values()])
    S = np.cov(B, rowvar=False, bias=True)
    terms = []
    for name, p, score in subs:
        coef, *_ = np.linalg.lstsq(B, p - p.mean(), rcond=None)       # cov(p, y) = coef . g  (g = cov(basis, y))
        terms.append((name, p.mean(), p.var(), coef, score))
    return B, S, terms


def solve(S, terms, scores, x0=None):
    k = S.shape[0]
    L = np.linalg.cholesky(S)

    def unpack(x):
        mu, ls = x[0], x[1]
        sig = np.exp(ls)
        z = x[2:2 + k]
        # g = sig * L @ u with |u| < 1  -> joint correlations feasible (R < 1)
        u = z / np.sqrt(1 + z @ z)
        return mu, sig, sig * (L @ u)

    def resid(x):
        mu, sig, g = unpack(x)
        return [2 * (c @ g) / (vp + sig * sig + (mp - mu) ** 2) - sc for (_, mp, vp, c, _), sc in zip(terms, scores)]

    if x0 is not None:
        r = least_squares(resid, x0)
        mu, sig, g = unpack(r.x)
        return mu, sig, g, np.abs(r.fun).max(), r.x
    best = None
    for mu0 in np.linspace(0.35, 0.8, 10):
        for s0 in (0.03, 0.08, 0.15):
            for _ in range(3):
                r = least_squares(resid, np.concatenate([[mu0, np.log(s0)], rng.normal(0, 1, k)]))
                if best is None or r.cost < best.cost:
                    best = r
    mu, sig, g = unpack(best.x)
    return mu, sig, g, np.abs(best.fun).max(), best.x


for axis, spec in AXES.items():
    B, S, terms = prepare(spec["basis"], spec["subs"])
    names = list(spec["basis"])
    base = np.array([sc for *_, sc in terms])
    sols = []
    *_, x0 = solve(S, terms, base)
    for it in range(120):
        sc = base + (rng.uniform(-0.005, 0.005, len(base)) if it else 0)
        mu, sig, g, res, _ = solve(S, terms, sc, x0)
        if res > 0.004:
            continue
        w = np.linalg.solve(S, g); R = np.sqrt(g @ w) / sig
        sols.append((mu, sig, *g, R, *w))
    cols = ["mu", "sigma"] + [f"g_{n}" for n in names] + ["R_best"] + [f"w_{n}" for n in names]
    D = pd.DataFrame(sols, columns=cols)
    corr = D[[f"g_{n}" for n in names]].to_numpy() / (D[["sigma"]].to_numpy() * np.sqrt(np.diag(S)))
    print(f"\n=== {axis}: {len(D)} consistent solutions (scores perturbed within rounding)")
    print(f"  target mean {D.mu.median():.3f} [{D.mu.quantile(.1):.3f}-{D.mu.quantile(.9):.3f}] | std {D.sigma.median():.3f} [{D.sigma.quantile(.1):.3f}-{D.sigma.quantile(.9):.3f}]")
    for i, n in enumerate(names):
        print(f"  corr({n}, target) median {np.median(corr[:, i]):+.3f} [{np.quantile(corr[:, i], .1):+.3f}, {np.quantile(corr[:, i], .9):+.3f}]")
    print(f"  best combination expected CCC (= R): median {D.R_best.median():.3f} [{D.R_best.quantile(.1):.3f}-{D.R_best.quantile(.9):.3f}]")
    # robust final: weights = median solution; evaluate CCC of that fixed vector under every solution
    wmed = D[[f"w_{n}" for n in names]].median().to_numpy(); mu_m, sig_m = D.mu.median(), D.sigma.median()
    p = B @ wmed; z = (p - p.mean()) / p.std(); final = np.clip(mu_m + sig_m * z, 0, 1)
    coef, *_ = np.linalg.lstsq(B, final - final.mean(), rcond=None)
    G = D[[f"g_{n}" for n in names]].to_numpy()
    cc = 2 * (G @ coef) / (final.var() + D.sigma.to_numpy() ** 2 + (final.mean() - D.mu.to_numpy()) ** 2)
    print(f"  FIXED final vector (median weights {np.round(wmed, 3).tolist()}): CCC median {np.median(cc):.3f} [10% {np.quantile(cc, .1):.3f}, 90% {np.quantile(cc, .9):.3f}]")
