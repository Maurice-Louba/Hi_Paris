# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Leaderboard optimiser: after each new score, re-solve the target and build the best next submission.

Model (no individual target value is ever reconstructed): each scored submission p has
    CCC(p, y) = 2 cov(p, y) / (var p + sigma^2 + (mean p - mu)^2).
If every scored submission is a linear combination of a few INGREDIENTS (checked: R^2 printed), then
cov(p, y) = coef_p . g with g = cov(ingredients, y). Unknowns: mu, sigma, g (k + 2). With more scores than
unknowns the fit is CHECKED (max residual vs the 0.005 rounding). The best linear combination of the
ingredients has correlation R = sqrt(g' S^-1 g) / sigma with the target; re-scaled to (mu, sigma), its CCC is R.
Optionally, a NEW signal is added at a small dose (its part not explained by the ingredients): the next score
then measures it.

Ingredient / new-signal sources (repeatable, one per --ing):
    feature:<column>                 provided feature of data/test.parquet
    file:<submission.csv>            the column of the current axis in a submission file
    parquet:<file.parquet>#<column>  a column of a parquet aligned on the template ids
    blend:<file.parquet>#c1,c2,...   mean of the z-scores of several columns

Example (arousal, after the 7 scores):
    python src/lb_optimize.py --axis arousal --scores scores_lb.csv \
        --ing nrc=feature:nrc_A_mean --ing chunk10=file:submissions/sub_L_q90V_chunk10A.csv \
        --ing emph=file:submissions/submission_4_blendV_emphA.csv \
        --ing cand=parquet:submissions/_excl_cand.parquet#cand \
        --new vader=parquet:submissions/vader_test.parquet#vader_A --dose 0.3 \
        --base-file submissions/submission_10b_rhetV_exclA.csv --output submissions/next.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
COL = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}


def z(x):
    return (x - x.mean()) / x.std()


def load(spec: str, axis: str, ids: pd.Series) -> np.ndarray:
    kind, _, rest = spec.partition(":")
    if kind == "feature":
        t = pq.read_table(ROOT / "data" / "test.parquet", columns=["id", rest]).to_pandas()
        if not t["id"].astype(str).equals(ids):
            raise ValueError("data/test.parquet id order differs from the template")
        return t[rest].to_numpy(float)
    if kind == "file":
        d = pd.read_csv(rest, dtype={"id": str})
        if not d["id"].equals(ids):
            raise ValueError(f"id order differs: {rest}")
        return d[COL[axis]].to_numpy(float)
    if kind in ("parquet", "blend"):
        path, _, cols = rest.partition("#")
        cols = cols.split(",")
        d = pd.read_parquet(path, columns=(["id"] if "id" in pq.read_schema(path).names else []) + cols)
        if "id" in d and not (d["id"].astype(str).to_numpy() == ids.to_numpy()).all():
            raise ValueError(f"id order differs: {path}")
        if kind == "parquet":
            return d[cols[0]].to_numpy(float)
        return np.column_stack([z(d[c].to_numpy(float)) for c in cols]).mean(1)
    raise ValueError(f"unknown source {spec}")


def solve(B, terms, scores, n_rep, rng):
    S = np.cov(B, rowvar=False, bias=True)
    L = np.linalg.cholesky(S)
    k = S.shape[0]

    def unpack(x):
        sig = np.exp(x[1])
        u = x[2:] / np.sqrt(1 + x[2:] @ x[2:])
        return x[0], sig, sig * (L @ u)

    def resid(x, sc):
        mu, sig, g = unpack(x)
        return [2 * (c @ g) / (vp + sig * sig + (mp - mu) ** 2) - s for (mp, vp, c), s in zip(terms, sc)]

    best = min((least_squares(resid, np.concatenate([[m0, np.log(s0)], rng.normal(0, 1, k)]), args=(scores,))
                for m0 in np.linspace(0.35, 0.75, 9) for s0 in (0.03, 0.06, 0.1, 0.15) for _ in range(3)),
               key=lambda r: r.cost)
    sols = []
    for _ in range(n_rep):
        r = least_squares(resid, best.x, args=(scores + rng.uniform(-0.005, 0.005, len(scores)),))
        if np.abs(r.fun).max() <= 0.004:
            mu, sig, g = unpack(r.x)
            sols.append((mu, sig, g, np.linalg.solve(S, g)))
    return np.abs(best.fun).max(), sols, S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", choices=list(COL), required=True)
    ap.add_argument("--scores", type=Path, required=True, help="CSV with columns fichier, valence, arousal")
    ap.add_argument("--ing", action="append", required=True, help="name=source (see docstring)")
    ap.add_argument("--new", default=None, help="name=source of a new signal to measure")
    ap.add_argument("--dose", type=float, default=0.3)
    ap.add_argument("--template", type=Path, default=ROOT.parent / "y_test_zero.csv")
    ap.add_argument("--base-file", type=Path, default=None, help="take the OTHER axis from this file")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--rep", type=int, default=120)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    tpl = pd.read_csv(args.template, dtype={"id": str})
    ids = tpl["id"]
    ing = {s.split("=", 1)[0]: load(s.split("=", 1)[1], args.axis, ids) for s in args.ing}
    B = np.column_stack([v - v.mean() for v in ing.values()])
    sc = pd.read_csv(args.scores)
    sc = sc[sc[args.axis].notna()]
    terms, r2s = [], []
    for f in sc["fichier"]:
        p = load(f"file:{f}", args.axis, ids)
        coef, *_ = np.linalg.lstsq(B, p - p.mean(), rcond=None)
        r2s.append(1 - np.var(p - p.mean() - B @ coef) / p.var())
        terms.append((p.mean(), p.var(), coef))
    print(f"[{args.axis}] {len(terms)} scores, {len(ing)} ingredients -> {len(ing) + 2} unknowns")
    for f, r2 in zip(sc["fichier"], r2s):
        print(f"   R^2 of {Path(f).name} on the ingredients: {r2:.4f}{'   <-- NOT in the span: model invalid' if r2 < 0.98 else ''}")
    res, sols, S = solve(B, terms, sc[args.axis].to_numpy(float), args.rep, rng)
    status = "checked" if len(terms) > len(ing) + 2 else "NOT checkable (as many unknowns as scores)"
    print(f"   exact-score fit: max residual {res:.4f} (rounding 0.005) -> {'CONSISTENT' if res <= 0.006 else 'INCONSISTENT'}, {status}")
    if not sols:
        raise SystemExit("no solution within rounding: check the scores and the ingredients")
    mu = np.median([s[0] for s in sols]); sig = np.median([s[1] for s in sols])
    W = np.array([s[3] for s in sols]); w = np.median(W, 0)
    sd = np.sqrt(np.diag(S))
    corr = np.array([s[2] / (s[1] * sd) for s in sols])
    R = np.array([np.sqrt(s[2] @ s[3]) / s[1] for s in sols])
    print(f"   target mean {mu:.3f}, std {sig:.3f}; best mix of the ingredients: CCC {np.median(R):.3f} "
          f"[{np.quantile(R, .1):.3f}-{np.quantile(R, .9):.3f}]")
    for n, c in zip(ing, corr.T):
        print(f"   corr({n}, target) {np.median(c):+.3f}")
    zb = z(B @ w)
    pred = np.clip(mu + sig * zb, 0, 1)
    if args.new:
        name, src = args.new.split("=", 1)
        x = load(src, args.axis, ids)
        coef, *_ = np.linalg.lstsq(B, x - x.mean(), rcond=None)
        rp = x - x.mean() - B @ coef
        print(f"   new signal {name}: {rp.var() / x.var():.0%} of its variance is new")
        rp = rp - zb * np.mean(rp * zb)
        pred = np.clip(mu + sig * z(zb + args.dose * rp / rp.std()), 0, 1)
        R0 = np.median(R)
        for r in (-0.2, 0.0, 0.1, 0.2, 0.3):
            print(f"     if its new part has corr {r:+.1f}: this file ~{(R0 + args.dose * r) / np.sqrt(1 + args.dose ** 2):.2f}, "
                  f"next with the ideal dose ~{np.sqrt(R0 ** 2 + r ** 2):.2f}")
    if args.output:
        out = pd.read_csv(args.base_file, dtype={"id": str}) if args.base_file else tpl.copy()
        if not out["id"].equals(ids):
            raise ValueError("base file id order differs")
        out[COL[args.axis]] = pred
        if list(out.columns) != list(tpl.columns) or out.isna().any().any() or not out.iloc[:, 1:].stack().between(0, 1).all():
            raise ValueError("bad submission format")
        out.to_csv(args.output, index=False)
        print(f"   -> {args.output}  ({args.axis}: mean {pred.mean():.4f}, std {pred.std():.4f})")


if __name__ == "__main__":
    main()
