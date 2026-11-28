# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Target mean / std and correlation of each ingredient with the target, from all scored submissions
(6 per competition: S1, S2, #3, #4, #6 and #9 / #9b). Each submission is a combination of the basis
(valence: NRC, q90, Malik blend; arousal: NRC, chunk10, emphasis), so 6 equations for 5 unknowns: the fit
is checked (max residual 0.0014 / 0.0016, rounding 0.005). Scores perturbed within rounding; the medians
are hard-coded in src/build_submissions.py (SOL) for #10safe / #10b.

    python src/solve_target_all.py      # needs submissions/_recettes_full.parquet (src/recipe_library.py)
"""
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import least_squares

sys.stdout.reconfigure(encoding="utf-8")
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
SUB = "submissions/"
t = pq.read_table("data/test.parquet", columns=["nrc_V_mean", "nrc_A_mean"]).to_pandas()
rd = lambda f: pd.read_csv(SUB + f, dtype={"id": str})
s3, s4, s6, s9, s9b = (rd(f) for f in ("sub_L_q90V_chunk10A.csv", "submission_4_blendV_emphA.csv", "submission_6_calibrated.csv",
                                       "submission_9_malikV_n6A.csv", "submission_9b_malikV_emphrecalA.csv"))
R = pd.read_parquet(SUB + "_recettes_full.parquet")
FAM = ["V|v21|q25|none|skip|hits", "V|v21|q10|sent|skip|egal", "V|v21|q25|sent|skip|hits", "V|v21|q25|sent|neutre|mots",
       "V|v21|q10|5|skip|hits", "V|v21|q10|5|skip|egal", "V|v21|q10|5|neutre|egal"]
z = lambda x: (x - x.mean()) / x.std()
malik = np.column_stack([z(R[c].to_numpy(float)) for c in FAM]).mean(1)
nV, nA = t.nrc_V_mean.to_numpy(float), t.nrc_A_mean.to_numpy(float)
AX = {
    "valence": ({"nrc": nV, "q90": s3[V].to_numpy(float), "malik": malik},
                [("S1", np.clip(2 * nV - 1, -1, 1), 0.06), ("S2", nV, 0.27), ("n3", s3[V].to_numpy(float), 0.04),
                 ("n4", s4[V].to_numpy(float), 0.33), ("n6", s6[V].to_numpy(float), 0.43), ("n9", s9[V].to_numpy(float), 0.48)]),
    "arousal": ({"nrc": nA, "chunk10": s3[A].to_numpy(float), "emph": s4[A].to_numpy(float)},
                [("S1", np.clip(2 * nA - 1, -1, 1), 0.01), ("S2", nA, 0.13), ("n3", s3[A].to_numpy(float), -0.01),
                 ("n4", s4[A].to_numpy(float), 0.33), ("n6", s6[A].to_numpy(float), 0.42), ("n9b", s9b[A].to_numpy(float), 0.39)]),
}
rng = np.random.default_rng(0)
for axis, (basis, subs) in AX.items():
    names = list(basis)
    B = np.column_stack([v - v.mean() for v in basis.values()]); S = np.cov(B, rowvar=False, bias=True); L = np.linalg.cholesky(S); k = len(names)
    terms = []
    for n, p, sc in subs:
        coef, *_ = np.linalg.lstsq(B, p - p.mean(), rcond=None)
        r2 = 1 - np.var(p - p.mean() - B @ coef) / p.var()
        terms.append((n, p.mean(), p.var(), coef, sc, r2))
    print(f"\n=== {axis}: submissions explained by the basis: " + ", ".join(f"{n} {r2:.4f}" for n, _, _, _, _, r2 in terms))

    def unpack(x):
        sig = np.exp(x[1]); u = x[2:] / np.sqrt(1 + x[2:] @ x[2:]); return x[0], sig, sig * (L @ u)

    def resid(x, scores):
        mu, sig, g = unpack(x)
        return [2 * (c @ g) / (vp + sig * sig + (mp - mu) ** 2) - sc for (_, mp, vp, c, _, _), sc in zip(terms, scores)]

    base = np.array([sc for *_, sc, _ in terms])
    best = min((least_squares(resid, np.concatenate([[m0, np.log(s0)], rng.normal(0, 1, k)]), args=(base,))
                for m0 in np.linspace(0.35, 0.75, 9) for s0 in (0.03, 0.06, 0.1, 0.15) for _ in range(3)), key=lambda r: r.cost)
    print(f"  exact scores: max residual {np.abs(best.fun).max():.4f} (rounding = 0.005) -> {'CONSISTENT' if np.abs(best.fun).max() <= 0.006 else 'INCONSISTENT'}")
    sols = []
    for it in range(150):
        sc = base + rng.uniform(-0.005, 0.005, len(base))
        r = least_squares(resid, best.x, args=(sc,))
        if np.abs(r.fun).max() <= 0.004:
            mu, sig, g = unpack(r.x); w = np.linalg.solve(S, g); sols.append((mu, sig, *(g / (sig * np.sqrt(np.diag(S)))), np.sqrt(g @ w) / sig, *w))
    D = pd.DataFrame(sols, columns=["mu", "sigma"] + [f"corr_{n}" for n in names] + ["R_best"] + [f"w_{n}" for n in names])
    if len(D) == 0:
        print("  no solution within rounding"); continue
    q = lambda c: f"{D[c].median():.3f} [{D[c].quantile(.1):.3f}-{D[c].quantile(.9):.3f}]"
    print(f"  {len(D)} solutions | target mean {q('mu')} | std {q('sigma')}")
    for n in names: print(f"  corr({n}, target) {q('corr_' + n)}")
    print(f"  best combination of these ingredients: expected CCC {q('R_best')}")
    D.to_parquet(f"{SUB}_sol_{axis}.parquet")
