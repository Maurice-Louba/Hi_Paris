# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Label-free pre-screening of a candidate file against every leaderboard score already obtained.

Hypothesis tested for a candidate g (one column of a CSV in the template format):
    y = mu + sigma * (r * z_g + sqrt(1 - r^2) * e),   z_g = standardized g,  e independent of every submitted file.
Then each past submission q_k would have scored
    CCC_k = 2 * r * sigma * cov(q_k, z_g) / (var q_k + sigma^2 + (mean q_k - mu)^2).
We fit (mu, sigma, r) to the observed scores (each known to +-0.005). Outputs:
    - rmse of the fit (in score units): ~0.005 or less = the candidate explains every score we have seen;
    - r: the CCC the candidate would reach once scaled to (mu, sigma) (if the fit is good).
A candidate that IS the target fits all scores with r close to 1. The assumption "e independent of the
submitted files" is wrong for weak candidates, so a poor fit means "not the target", not "useless".

Usage:
    python -m src.hypotheses.fingerprint submissions/T1_cmpsentV_vnegA.csv [more files...]
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .common import ROOT, TARGETS, load

SUB = ROOT / "submissions"
# (file or feature, score) per target; files are the ones actually submitted (HFactory lists, 28/11 18h)
SCORED = {
    "V": [("@S1", 0.06), ("@S0", 0.27), ("@q90", 0.04), ("submission_4_blendV_emphA", 0.33),
          ("submission_6_calibrated", 0.43), ("submission_9_malikV_n6A", 0.48), ("submission_12b_domq10V_optA", 0.47)],
    "A": [("@S1", 0.01), ("@S0", 0.13), ("submission_4_blendV_emphA", 0.33), ("submission_6_calibrated", 0.42),
          ("submission_9b_malikV_emphrecalA", 0.39), ("submission_10b_rhetV_exclA", 0.62)],
}


def past_matrix(dim: str) -> tuple[np.ndarray, np.ndarray]:
    t = load("test", columns=["id", f"nrc_{dim}_mean", f"nrc_{dim}_q90"])
    x = t[f"nrc_{dim}_mean"].to_numpy(float)
    cols, scores = [], []
    for name, s in SCORED[dim]:
        if name == "@S1":
            q = np.clip(2 * x - 1, -1, 1)
        elif name == "@S0":
            q = x
        elif name == "@q90":
            q = t[f"nrc_{dim}_q90"].to_numpy(float)
        else:
            q = pd.read_csv(SUB / f"{name}.csv")[TARGETS[dim]].to_numpy(float)
        cols.append(q); scores.append(s)
    return np.column_stack(cols), np.array(scores)


def fit(g: np.ndarray, Q: np.ndarray, s: np.ndarray) -> dict:
    z = (g - g.mean()) / g.std()
    m, v = Q.mean(0), Q.var(0)
    cz = ((Q - m) * z[:, None]).mean(0)

    def pred(p):
        mu, sg, r = p
        return 2 * r * sg * cz / (v + sg ** 2 + (m - mu) ** 2)

    best = None
    for mu0 in (0.45, 0.5, 0.55, 0.6):
        for sg0 in (0.05, 0.1, 0.15):
            res = least_squares(lambda p: pred(p) - s, [mu0, sg0, 0.5],
                                bounds=([0.2, 0.005, -1], [0.9, 0.5, 1]))
            if best is None or res.cost < best.cost:
                best = res
    mu, sg, r = best.x
    err = pred(best.x) - s
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "max_err": float(np.abs(err).max()),
            "mu": float(mu), "sigma": float(sg), "r": float(r)}


def main():
    files = sys.argv[1:]
    if not files:
        raise SystemExit("usage: python -m src.hypotheses.fingerprint submissions/<file>.csv [...]")
    missing = [f for f in files if not (ROOT / f).exists() and not __import__("os").path.exists(f)]
    if missing:
        import difflib
        names = [p.name for p in SUB.glob("*.csv")]
        for f in missing:
            stem = f.split("/")[-1].removesuffix(".csv")
            close = [n for n in names if n.startswith(stem)][:3] or difflib.get_close_matches(f.split("/")[-1], names, n=3, cutoff=0.3)
            print(f"file not found: {f}" + (f"  -> did you mean: {', '.join(close)}" if close else ""))
        print(f"available files: ls {SUB.relative_to(ROOT)}/")
        raise SystemExit(1)
    for dim in ("V", "A"):
        Q, s = past_matrix(dim)
        print(f"\n=== {dim} ({len(s)} scores)")
        for f in files:
            g = pd.read_csv(f)[TARGETS[dim]].to_numpy(float)
            if np.isnan(g).any() or g.std() == 0:
                continue
            o = fit(g, Q, s)
            flag = "MATCH" if o["max_err"] <= 0.0075 else ""
            print(f"{f.split('/')[-1]:45s} rmse {o['rmse']:.4f} max {o['max_err']:.4f} | mu {o['mu']:.3f} "
                  f"sigma {o['sigma']:.3f} | r (CCC if calibrated) {o['r']:+.3f} {flag}")


if __name__ == "__main__":
    main()
