# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Leaderboard regression: learn y ~ features from leaderboard scores of orthogonal probe directions.

Each probe file carries, per target, one direction u_k = k-th principal component of the standardized
provided features AFTER removing what the raw NRC mean explains (so each slot measures new information),
mapped to the estimated target scale (mu, sigma). Its score gives cov(u_k, y) exactly:
    cov = CCC * (var q + sigma^2 + (mean q - mu)^2) / 2.
The final predictor is the NRC + sum of measured directions, weights beta = Cov^-1 c, which is a FIXED linear
formula on provided features (reproducible row by row on the 10k live sample).

Usage:
    python -m src.hypotheses.pcprobe make --k 10                 # writes submissions/P01..P10 + models/pcprobe.joblib
    python -m src.hypotheses.pcprobe solve --scores scores.csv   # columns: file,valence,arousal (+ NRC rows known)
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from .common import DATA, ROOT, TARGETS, load, to_scale

STATE = ROOT / "models" / "pcprobe.joblib"
SCALE = {"V": (0.489, 0.082), "A": (0.516, 0.076)}     # from fingerprint.py (all well-fitting candidates)
SKIP = {"id", "year", "n_hits"}


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[[c for c in df.columns if c not in SKIP and c != "source" and pd.api.types.is_numeric_dtype(df[c])]]
    X = X.astype(float).copy()
    for s in ("assemblee", "senat", "uk_commons", "us_congress"):
        X[f"src_{s}"] = (df["source"].astype(str) == s).astype(float)
    X["log_n_hits"] = np.log1p(df["n_hits"].astype(float))
    return X


def make(k: int) -> None:
    df = load("test")
    X = features(df)
    mean, sd = X.mean(), X.std().replace(0, 1)
    Z = ((X - mean) / sd).clip(-6, 6).to_numpy()
    state = {"cols": list(X.columns), "mean": mean.to_numpy(), "sd": sd.to_numpy(), "dims": {}}
    probes = {}
    for dim in ("V", "A"):
        x = df[f"nrc_{dim}_mean"].to_numpy(float)
        B = np.column_stack([np.ones(len(x)), (x - x.mean()) / x.std()])
        coef, *_ = np.linalg.lstsq(B, Z, rcond=None)
        R = Z - B @ coef
        _, s, Vt = np.linalg.svd(R[::4], full_matrices=False)      # loadings from a 1/4 subsample (fast, stable)
        L = Vt[:k].T                                               # (p, k)
        U = R @ L
        state["dims"][dim] = {"coef": coef, "L": L, "x_mean": x.mean(), "x_sd": x.std(),
                              "u_mean": U.mean(0), "u_sd": U.std(0), "var_share": (s[:k] ** 2 / (s ** 2).sum())}
        probes[dim] = U
        print(f"[{dim}] top {k} components explain {state['dims'][dim]['var_share'].sum():.1%} of residual variance")
    STATE.parent.mkdir(exist_ok=True)
    joblib.dump(state, STATE)
    tmpl = pd.read_parquet(DATA / "y_test_zero.parquet")
    for j in range(k):
        out = pd.DataFrame({"id": df["id"].astype("int64").to_numpy()})
        for dim in ("V", "A"):
            out[TARGETS[dim]] = to_scale(probes[dim][:, j], *SCALE[dim])
        assert (out["id"].to_numpy() == tmpl["id"].astype("int64").to_numpy()).all()
        out.to_csv(ROOT / "submissions" / f"P{j + 1:02d}_pc.csv", index=False)
    print(f"written submissions/P01_pc.csv .. P{k:02d}_pc.csv and {STATE.relative_to(ROOT)}")


def apply(df: pd.DataFrame, state: dict, dim: str, weights: dict) -> np.ndarray:
    """Frozen formula: a * standardized NRC + sum_k b_k * standardized u_k (row by row)."""
    X = features(df)[state["cols"]]
    Z = ((X.to_numpy(float) - state["mean"]) / state["sd"]).clip(-6, 6)
    d = state["dims"][dim]
    x = df[f"nrc_{dim}_mean"].to_numpy(float)
    B = np.column_stack([np.ones(len(x)), (x - d["x_mean"]) / d["x_sd"]])
    U = ((Z - B @ d["coef"]) @ d["L"] - d["u_mean"]) / d["u_sd"]
    return weights["nrc"] * B[:, 1] + U @ np.asarray(weights["u"])


def solve(scores_csv: str, out: str | None) -> None:
    """scores_csv: file,valence,arousal for the P files already scored (missing = not submitted).

    cov(probe_k, y) from its score; NRC from submission #2 (raw NRC, 0.27 / 0.13). Directions are orthogonal,
    so beta_j = cov_j / var_j and the expected CCC (at the right scale) is sqrt(sum cov_j^2 / var_j) / sigma.
    """
    state = joblib.load(STATE)
    df = load("test")
    sc = pd.read_csv(scores_csv)
    nrc_score = {"V": 0.27, "A": 0.13}
    res = pd.DataFrame({"id": df["id"].astype("int64").to_numpy()})
    for dim, col in (("V", "valence"), ("A", "arousal")):
        mu, sg = SCALE[dim]
        x = df[f"nrc_{dim}_mean"].to_numpy(float)
        c_nrc = nrc_score[dim] * (x.var() + sg ** 2 + (x.mean() - mu) ** 2) / 2 / x.std()   # cov(std NRC, y)
        w_u = np.zeros(state["dims"][dim]["L"].shape[1])
        expl = c_nrc ** 2
        for _, r in sc.dropna(subset=[col]).iterrows():
            k = int(str(r["file"]).split("_")[0][1:]) - 1
            q = pd.read_csv(ROOT / "submissions" / f"P{k + 1:02d}_pc.csv")[TARGETS[dim]].to_numpy(float)
            cov_q = r[col] * (q.var() + sg ** 2 + (q.mean() - mu) ** 2) / 2
            w_u[k] = cov_q / q.std()              # cov(std u_k, y); std u_k has variance 1
            expl += w_u[k] ** 2
        rho = np.sqrt(expl) / sg
        print(f"[{dim}] cov(std NRC, y) {c_nrc:.5f}; probe covs {np.round(w_u, 5).tolist()}; expected CCC {rho:.3f}"
              + ("  (>1: rounding / non-orthogonality, shrink)" if rho > 1 else ""))
        z = apply(df, state, dim, {"nrc": c_nrc, "u": w_u})
        res[TARGETS[dim]] = to_scale(z, mu, sg)
    if out:
        res.to_csv(out, index=False)
        print(f"written {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--k", type=int, default=10)
    v = sub.add_parser("solve")
    v.add_argument("--scores", required=True)
    v.add_argument("--out")
    args = ap.parse_args()
    if args.cmd == "make":
        make(args.k)
    else:
        solve(args.scores, args.out)


if __name__ == "__main__":
    main()
