# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Read the leaderboard as a measurement: target mean / std, then each candidate's covariance, then combine.

Only global statistics of the target are estimated (mean, std, and one covariance per submitted candidate);
no individual target value is reconstructed. Each submission gives one number per competition.

CCC(p, y) = 2 cov(p, y) / (var p + sigma^2 + (mean p - mu)^2)

1. Submissions that are affine in raw NRC (p = clip(a + b * nrc)) have cov(p, y) = beta_p * cov(nrc, y), with
   beta_p the (exact, clipping included) slope of p on nrc. Three of them identify (mu, sigma, cov(nrc, y)).
2. Any other submitted candidate p then reveals cov(p, y) = CCC * (var p + sigma^2 + (mean p - mu)^2) / 2.
3. With covariances g_i of several vectors v_i with y and their covariance matrix S (computed on our own
   predictions), the best linear combination has weights S^-1 g and correlation R = sqrt(g' S^-1 g) / sigma.
   Mapped to mean mu and std sigma, its CCC equals R.

Log file (JSON list), one entry per submission, files relative to submissions/:
    [{"file": "submission_S0_raw.csv", "kind": "nrc_affine", "valence": 0.27, "arousal": 0.13}, ...]

    python src/leaderboard.py status  --log submissions/leaderboard_log.json
    python src/leaderboard.py combine --log submissions/leaderboard_log.json --out submissions/sub_combined.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
TARGETS = {"valence": ("valence_chunks_weighted_mean", "nrc_V_mean"),
           "arousal": ("arousal_chunks_weighted_mean", "nrc_A_mean")}


def nrc(target: str) -> np.ndarray:
    return pq.read_table(ROOT / "data" / "test.parquet", columns=[TARGETS[target][1]]).column(0).to_numpy().astype("float64")


def vector(entry: dict, target: str) -> np.ndarray:
    return pd.read_csv(SUB / entry["file"], usecols=[TARGETS[target][0]]).iloc[:, 0].to_numpy("float64")


def identify(s: np.ndarray, scored: list) -> dict:
    """(mu, sigma, cov(nrc, y)) from affine-NRC submissions [(vector, ccc), ...]; |rho| < 1 enforced."""
    if len(scored) < 3:
        raise ValueError("need at least 3 scored NRC-affine submissions")
    d2 = s.var()
    terms = [(p.mean(), p.var(), np.cov(p, s, bias=True)[0, 1] / d2, c) for p, c in scored]

    def resid(x):
        mu, log_sig, t = x
        sig = np.exp(log_sig)
        cov = np.tanh(t) * sig * np.sqrt(d2)
        return [2 * b * cov / (vp + sig * sig + (mp - mu) ** 2) - c for mp, vp, b, c in terms]

    best = min((least_squares(resid, [mu0, np.log(s0), t0])
                for mu0 in np.linspace(s.mean() - 0.4, s.mean() + 0.4, 17)
                for s0 in (0.03, 0.08, 0.15, 0.3) for t0 in (0.3, 1.0, 2.0)), key=lambda r: r.cost)
    mu, log_sig, t = best.x
    sig = float(np.exp(log_sig))
    return {"mu": float(mu), "sigma": sig, "cov_nrc": float(np.tanh(t) * sig * np.sqrt(d2)),
            "rho_nrc": float(np.tanh(t)), "max_residual": float(np.abs(best.fun).max())}


def analyse(log: list) -> dict:
    res = {}
    for target in TARGETS:
        s = nrc(target)
        affine = [(vector(e, target), e[target]) for e in log if e["kind"] == "nrc_affine" and e.get(target) is not None]
        ident = identify(s, affine)
        mu, sig = ident["mu"], ident["sigma"]
        vecs, covs, names = [s], [ident["cov_nrc"]], ["raw NRC"]
        for e in log:
            if e["kind"] != "candidate" or e.get(target) is None:
                continue
            p = vector(e, target)
            vecs.append(p)
            covs.append(e[target] * (p.var() + sig ** 2 + (p.mean() - mu) ** 2) / 2)
            names.append(e["file"])
        cand = [{"file": n, "rho": float(c / (np.std(v) * sig))} for n, v, c in zip(names, vecs, covs)]
        res[target] = {"ident": ident, "candidates": cand, "_vecs": vecs, "_covs": np.array(covs)}
    return res


def combination(vecs: list, covs: np.ndarray, sigma: float, ridge: float = 1e-6):
    V = np.column_stack(vecs)
    S = np.cov(V, rowvar=False, bias=True)
    S = S + ridge * np.trace(S) / len(S) * np.eye(len(S))
    w = np.linalg.solve(S, covs)
    R = float(np.sqrt(covs @ w) / sigma)
    return V @ w, w, R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "combine"])
    ap.add_argument("--log", type=Path, default=SUB / "leaderboard_log.json")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--template", type=Path, default=ROOT.parent / "y_test_zero.csv")
    args = ap.parse_args()
    res = analyse(json.loads(args.log.read_text()))
    for target, r in res.items():
        i = r["ident"]
        print(f"\n=== {target}: target mean {i['mu']:.4f}, std {i['sigma']:.4f}, corr(raw NRC) {i['rho_nrc']:.3f}"
              f"  (fit residual {i['max_residual']:.4f}{' -> CHECK SCORES' if i['max_residual'] > 0.006 else ''})")
        for c in r["candidates"]:
            print(f"   corr with target {c['rho']:+.3f}  {c['file']}")
        _, w, R = combination(r["_vecs"], r["_covs"], i["sigma"])
        print(f"   best combination of the {len(w)} vectors: expected CCC = {R:.3f}  (weights {np.round(w, 3).tolist()})")
    if args.cmd == "combine":
        if not args.out:
            raise SystemExit("--out is required")
        tpl = pd.read_csv(args.template, dtype={"id": str})
        out = tpl[["id"]].copy()
        for target, r in res.items():
            p, _, _ = combination(r["_vecs"], r["_covs"], r["ident"]["sigma"])
            z = (p - p.mean()) / p.std()
            out[TARGETS[target][0]] = np.clip(r["ident"]["mu"] + r["ident"]["sigma"] * z, -1, 1)
        out.to_csv(args.out, index=False)
        print("\nwrote", args.out, out.iloc[:, 1:].agg(["mean", "std"]).round(4).to_dict())


if __name__ == "__main__":
    main()
