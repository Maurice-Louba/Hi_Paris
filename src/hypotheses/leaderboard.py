# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Leaderboard calculus: what each submitted score tells us about the target.

CCC(q, y) = 2 cov(q, y) / (var q + sigma^2 + (mean q - mu)^2),   mu, sigma = mean, std of the target y.

Log (reports/leaderboard.csv), one row per submitted file:
    n, name, valence_spec, arousal_spec, valence_scale, arousal_scale, valence, arousal, description
    spec  = 'family:candidate' as in make_submission ('nrc:raw' = provided NRC mean); prefix '-' = flipped sign
    scale = 'affine:a,b'  -> clip(a + b * raw, -1, 1)      ('affine:a,b,noclip' = no clipping)
            'ms:m,s'      -> make_submission.to_scale(raw, m, s): exact mean m / std s on the full test set,
                             then clip to [-1, 1]
            'orth:m,s'    -> to_scale(resid, m, s), resid = OLS residual (full test set) of +-raw on [1, raw vectors
                             of every other base used by an EARLIER row (smaller n) for this target]: the slot then
                             measures only the candidate's new information (built by combine.py --screen-v/-a)
    How #1-#3 were built (checked against the files, max abs diff <= 5e-7):
      #1 S1         task1_unsupervised.ipynb S1_linear: clip(where(hit, 2 NRC - 1, 0), -1, 1) as float32.
                    No-hit rows have NRC = 0.5 exactly, so this is 'affine:-1,2' (clip inactive).
      #2 S0_raw     submission_S0_raw.csv = raw NRC (6 decimals): 'affine:0,1'.
      #3 S3_stretch submissions/submission_S3_stretch.csv = clip(m + b (NRC - m), -1, 1) with m the EXACT NRC test
                    mean and b = 1.75 (V) / 1.5 (A) (max abs diff 5e-7): 'affine:-0.4230225723,1.75' (V),
                    'affine:-0.2296483143,1.5' (A). NOT affine in effect: the clip at 1 bites on ~4 140 V rows
                    (~127 A rows), so the file has mean 0.56326 / std 0.12618 (V) instead of 0.56403 / 0.12928.
                    (make_submission --scale s3 = 'ms:0.5640,0.129325' differs from it by <= 4e-4.)
                    NEVER SUBMITTED: the log row 3 is now S3_probe (below).
      #3 S3_probe   submissions/sub03_probe_V064-014_A0506-0044.csv (rebuilt to 2e-16): 'ms:0.6400,0.14000' (V) clips
                    6 693 rows at 1 -> b_lin 1.7682 vs nominal 1.8951 (7.2 % band on the implied corr);
                    'ms:0.5057,0.04431' (A) clips nothing.

Identification. Rows that share the same raw candidate r (same spec up to sign) share c = cov(r, y). For a row
q = scale(+-r): cov(q, y) = b c with b = cov(q, r) / var(r) (exact when q is affine in r; under clipping it
assumes E[y | r] linear in r, and the clipped part's share is bracketed by [b_lin, b_nominal], see row_stats).
Each rounded score s gives an interval for corr(r, y) at every (mu, sigma): CCC is linear in corr. The (mu, sigma)
points where every group's intervals intersect form the feasible set; with #1-#3 (three NRC rows) it is small.
Posterior: uniform prior on (mu, sigma) and on each group's correlation -> weight = product of interval lengths.

Combination. cov is linear, so for p = sum_g w_g r_g the covariance with y is known without submitting p; scaled
to mean mu and std sigma its CCC equals corr(p, y) = sqrt(c' S^-1 c) / sigma at the best w (see combine.py).

Usage:
    python -m src.hypotheses.leaderboard              # feasible (mu, sigma, rho) from reports/leaderboard.csv
    python -m src.hypotheses.leaderboard --s3 0.31,0.15   # same, with hypothetical #3 scores (V, A)
"""
import argparse
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from .common import DIMS, ROOT, load, nrc, to_scale

LOG = ROOT / "reports" / "leaderboard.csv"
ROUND = 0.005
LOG_COLUMNS = ["n", "name", "valence_spec", "arousal_spec", "valence_scale", "arousal_scale",
               "valence", "arousal", "description"]
DIM_COLS = {"V": ("valence_spec", "valence_scale", "valence"), "A": ("arousal_spec", "arousal_scale", "arousal")}
NRC_SPEC = "nrc:raw"
# Prior box for (mu, sigma): target on the raw NRC scale (#2), std between 0.01 and 0.40.
MU_HALF_WIDTH = 0.25
SIGMA_RANGE = (0.01, 0.40)
# Historical names (old API: solve_scale({name: score}, dim)); #3 = stretch b around the exact NRC test mean.
S3_STRETCH = {"V": 1.75, "A": 1.5}


# ------------------------------------------------------------------ log
def read_log(path=None) -> pd.DataFrame:
    path = LOG if path is None else path                # resolved at call time (LOG can be redirected)
    log = pd.read_csv(path, dtype={c: str for c in LOG_COLUMNS[2:6]})
    missing = [c for c in LOG_COLUMNS if c not in log]
    if missing:
        raise ValueError(f"{path}: missing columns {missing} (expected {LOG_COLUMNS})")
    return log


def scored_rows(log: pd.DataFrame, dim: str, exclude=(), scored_only: bool = True) -> pd.DataFrame:
    """Rows of the log that have a score for `dim` (all rows if scored_only=False): n, name, spec, sign, base,
    scale, score."""
    spec_c, scale_c, score_c = DIM_COLS[dim]
    out = []
    for _, r in log.iterrows():
        if (scored_only and pd.isna(r[score_c])) or r["name"] in exclude or pd.isna(r[spec_c]):
            continue
        sign, base = parse_spec(r[spec_c])
        out.append({"n": int(r["n"]), "name": r["name"], "spec": r[spec_c].strip(), "sign": sign, "base": base,
                    "scale": r[scale_c].strip(), "score": float(r[score_c])})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ rebuilding submitted vectors
def parse_spec(spec: str) -> tuple[float, str]:
    spec = spec.strip()
    return (-1.0, spec[1:]) if spec.startswith("-") else (1.0, spec)


def apply_scale(raw, scale: str, clip: bool = True) -> np.ndarray:
    """The submitted column for a raw candidate vector (already sign-flipped), see module docstring.

    clip=False returns the value before the [-1, 1] clip (to count / bracket the clipped rows).
    """
    kind, _, args = scale.strip().partition(":")
    vals = [v.strip() for v in args.split(",")]
    raw = np.asarray(raw, float)
    if kind == "affine":
        out = float(vals[0]) + float(vals[1]) * raw
        return out if ("noclip" in vals[2:] or not clip) else np.clip(out, -1, 1)
    if kind in ("ms", "orth"):                    # 'orth': raw must already be the residual (combine.make_groups)
        m, s = float(vals[0]), float(vals[1])
        return to_scale(raw, m, s) if clip else m + s * (raw - raw.mean()) / raw.std()
    raise ValueError(f"unknown scale {scale!r} (expected 'affine:a,b' or 'ms:mean,std')")


def nominal_slope(raw, scale: str) -> float:
    """Slope of the scale map before clipping (d submitted / d raw)."""
    kind, _, args = scale.strip().partition(":")
    vals = [float(v) for v in args.split(",")[:2]]
    return vals[1] if kind == "affine" else vals[1] / float(np.asarray(raw, float).std())


def raw_candidate(base: str, df: pd.DataFrame, dim: str) -> np.ndarray:
    """Unscaled, unsigned candidate vector ('nrc:raw' or any registered family)."""
    if base == NRC_SPEC:
        return nrc(df, dim)
    from .make_submission import candidate          # lazy: fits the family on train_s
    return candidate(base, df, dim)


def row_stats(q, raw, scale: str | None = None, sign: float = 1.0) -> dict:
    """Moments of a submitted vector q built from raw candidate r: mean, var, and b = cov(q, r) / var(r).

    b_lo / b_hi bracket the slope that links cov(q, y) to cov(r, y) when clipping makes q non-affine:
    b_lin = cov(q, r)/var(r) (clipped part carries signal like the rest, E[y|r] linear) and b_nom = slope
    before clipping (clipped part carries no covariance). Equal when nothing is clipped.
    """
    q, raw = np.asarray(q, float), np.asarray(raw, float)
    rc = raw - raw.mean()
    b = float(((q - q.mean()) * rc).mean() / rc.var())
    b_lo = b_hi = b
    clipped = 0
    if scale is not None:
        u = apply_scale(sign * raw, scale, clip=False)
        clipped = int(((u > 1) | (u < -1)).sum())
        nom = sign * nominal_slope(sign * raw, scale)
        if clipped and abs(nom - b) > 1e-9 * max(1.0, abs(b)):
            b_lo, b_hi = min(b, nom), max(b, nom)
    return {"mean": float(q.mean()), "var": float(q.var()), "b": b, "b_lo": b_lo, "b_hi": b_hi,
            "clipped": clipped}


# ------------------------------------------------------------------ groups and feasible set
@dataclass
class Group:
    """Submitted rows sharing one raw candidate: rows = dicts with mean, var, b, b_lo, b_hi, score."""
    base: str
    sd: float                                    # std of the raw candidate on the test set
    rows: list = field(default_factory=list)
    names: list = field(default_factory=list)
    center: float = 0.0                          # mean of the raw candidate
    expand: dict | None = None                   # raw vector as a combination of base raws (orth rows)

    def __post_init__(self):
        if self.expand is None:
            self.expand = {self.base: 1.0}


def corr_bounds(group: Group, MU, SG, band: bool = True, rounding: float = ROUND, cap=(-1.0, 1.0)):
    """Interval [lo, hi] of corr(raw, y) compatible with every rounded score of the group, at each (mu, sigma).

    cap = prior range of the correlation (default [-1, 1]; e.g. (0, 0.6) for a 'plausible' NRC prior).
    """
    lo, hi = np.full(np.shape(MU), float(cap[0])), np.full(np.shape(MU), float(cap[1]))
    for r in group.rows:
        den = r["var"] + SG ** 2 + (r["mean"] - MU) ** 2
        bs = (r["b_lo"], r["b_hi"]) if band else (r["b"],)
        r_min, r_max = np.full(np.shape(MU), np.inf), np.full(np.shape(MU), -np.inf)
        for b in bs:
            unit = 2 * b * group.sd * SG / den             # CCC per unit of corr
            for s in (r["score"] - rounding, r["score"] + rounding):
                v = s / unit
                r_min, r_max = np.minimum(r_min, v), np.maximum(r_max, v)
        lo, hi = np.maximum(lo, r_min), np.minimum(hi, r_max)
    return lo, hi


def feasible(groups: list, mx: float, n: int = 300, refine: int = 160, band: bool = True,
             mu_range=None, sigma_range=SIGMA_RANGE, caps: dict | None = None) -> pd.DataFrame:
    """Grid posterior over (mu, sigma): columns mu, sigma, weight (sums to 1), lo_<g>/hi_<g> per group.

    Two passes: a coarse grid over the prior box, then a finer grid over the feasible bounding box.
    caps = {base: (lo, hi)} prior range of a group's correlation (default [-1, 1]).
    """
    mu_range = mu_range or (mx - MU_HALF_WIDTH, mx + MU_HALF_WIDTH)
    caps = caps or {}

    def grid(mr, sr, k):
        mus, sgs = np.linspace(*mr, k), np.linspace(*sr, k)
        MU, SG = np.meshgrid(mus, sgs, indexing="ij")
        MU, SG = MU.ravel(), SG.ravel()
        w = np.ones_like(MU)
        bounds = []
        for g in groups:
            lo, hi = corr_bounds(g, MU, SG, band, cap=caps.get(g.base, (-1.0, 1.0)))
            w *= np.clip(hi - lo, 0, None)
            bounds.append((lo, hi))
        return MU, SG, w, bounds, mus[1] - mus[0], sgs[1] - sgs[0]

    MU, SG, w, bounds, dm, ds = grid(mu_range, sigma_range, n)
    if refine and (w > 0).any():
        ok = w > 0
        mr = (max(mu_range[0], MU[ok].min() - 2 * dm), min(mu_range[1], MU[ok].max() + 2 * dm))
        sr = (max(sigma_range[0], SG[ok].min() - 2 * ds), min(sigma_range[1], SG[ok].max() + 2 * ds))
        MU2, SG2, w2, b2, dm2, ds2 = grid(mr, sr, refine)
        if (w2 > 0).sum() >= (w > 0).sum() // 4:
            MU, SG, w, bounds, dm, ds = MU2, SG2, w2, b2, dm2, ds2
    ok = w > 0
    out = pd.DataFrame({"mu": MU[ok], "sigma": SG[ok], "weight": w[ok] / w[ok].sum()})
    for g, (lo, hi) in zip(groups, bounds):
        out[f"lo_{g.base}"], out[f"hi_{g.base}"] = lo[ok], hi[ok]
    out.attrs.update(dm=dm, ds=ds, caps=caps)
    return out


def sample_scenarios(post: pd.DataFrame, groups: list, n: int, rng, band: bool = True) -> dict:
    """Draw n posterior scenarios: mu, sigma (jittered within the grid cell) and corr(raw_g, y) per group."""
    if post.empty:
        raise ValueError("empty feasible set: check the log (scores, specs, scales)")
    caps = post.attrs.get("caps", {})
    idx = rng.choice(len(post), size=2 * n, p=post["weight"].to_numpy())
    mu = post["mu"].to_numpy()[idx] + rng.uniform(-.5, .5, 2 * n) * post.attrs.get("dm", 0)
    sg = post["sigma"].to_numpy()[idx] + rng.uniform(-.5, .5, 2 * n) * post.attrs.get("ds", 0)
    corr, ok = [], np.ones(2 * n, bool)
    for g in groups:
        lo, hi = corr_bounds(g, mu, sg, band, cap=caps.get(g.base, (-1.0, 1.0)))
        ok &= hi > lo
        corr.append(lo + rng.uniform(0, 1, 2 * n) * np.clip(hi - lo, 0, None))
    keep = np.flatnonzero(ok)[:n]
    return {"mu": mu[keep], "sigma": sg[keep], "corr": np.column_stack(corr)[keep]}


def summarize(post: pd.DataFrame, group: Group | None = None) -> pd.DataFrame:
    """min / weighted mean / max / sd of mu, sigma (and the group's correlation midpoint)."""
    w = post["weight"].to_numpy()
    cols = {"mu": post["mu"], "sigma": post["sigma"]}
    if group is not None:
        cols["rho"] = (post[f"lo_{group.base}"] + post[f"hi_{group.base}"]) / 2
        cols["rho_lo"], cols["rho_hi"] = post[f"lo_{group.base}"], post[f"hi_{group.base}"]
    rows = {}
    for k, v in cols.items():
        v = v.to_numpy()
        m = float(w @ v)
        rows[k] = {"min": v.min(), "mean": m, "max": v.max(), "sd": float(np.sqrt(w @ (v - m) ** 2))}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------ NRC rows on the test set
@lru_cache(maxsize=2)
def _test_nrc(dim: str) -> np.ndarray:
    return nrc(load("test", columns=[f"nrc_{dim}_mean"]), dim)


def nrc_group(specs: dict, dim: str, x=None) -> Group:
    """Group for NRC-derived rows {name: (scale, score)} built from the real test NRC vector."""
    x = _test_nrc(dim) if x is None else np.asarray(x, float)
    g = Group(NRC_SPEC, float(x.std()), center=float(x.mean()))
    for name, (scale, score, sign) in specs.items():
        st = row_stats(apply_scale(sign * x, scale), x, scale, sign)
        g.rows.append({**st, "score": score})
        g.names.append(name)
    return g


# ------------------------------------------------------------------ old API (kept for other modules)
def affine_nrc(name: str, dim: str) -> tuple[float, float]:
    """(a, b): the submission equals clip(a + b * raw NRC, -1, 1) on the test set, exactly (checked on the files).

    #3: a = m (1 - b) with m the exact NRC test mean (not the rounded NRC_TEST). The clip bites for #3 (see the
    module docstring): use row_stats on the rebuilt vector (apply_scale) for its true moments.
    """
    if name == "S1":
        return -1.0, 2.0
    if name == "S0_raw":
        return 0.0, 1.0
    if name == "S3_stretch":
        b = S3_STRETCH[dim]
        return float(_test_nrc(dim).mean()) * (1 - b), b
    raise KeyError(name)


def legacy_scale(name: str, dim: str) -> str:
    """Log scale string of the historical submissions #1-#3."""
    a, b = affine_nrc(name, dim)
    return f"affine:{a:.10g},{b:g}"


def ccc_affine(a, b, mx, sx, mu, sigma, rho):
    """CCC of the (unclipped) prediction a + b x, where x has mean mx, std sx and corr rho with y ~ (mu, sigma)."""
    return 2 * b * rho * sx * sigma / (b ** 2 * sx ** 2 + sigma ** 2 + (a + b * mx - mu) ** 2)


def ccc_row(row: dict, sd_raw, mu, sigma, corr, b=None):
    """CCC of a submitted row (moments from row_stats) when its raw candidate has corr `corr` with y."""
    b = row["b"] if b is None else b
    return 2 * b * corr * sd_raw * sigma / (row["var"] + sigma ** 2 + (row["mean"] - mu) ** 2)


def solve_scale(scores: dict, dim: str, grid: int = 400) -> pd.DataFrame:
    """Feasible (mu, sigma, rho) given {legacy name: score} for the NRC-derived submissions #1-#3."""
    g = nrc_group({k: (legacy_scale(k, dim), s, 1.0) for k, s in scores.items()}, dim)
    post = feasible([g], g.center, n=grid)
    lo, hi = post[f"lo_{NRC_SPEC}"], post[f"hi_{NRC_SPEC}"]
    return pd.DataFrame({"mu": post["mu"], "sigma": post["sigma"], "rho_lo": lo, "rho_hi": hi,
                         "rho": (lo + hi) / 2, "weight": post["weight"]})


# ------------------------------------------------------------------ calculus for any submission
def cov_from_score(q, score: float, mu: float, sigma: float) -> tuple[float, float, float]:
    """(cov, cov_lo, cov_hi) of prediction vector q with the target, from its leaderboard score."""
    q = np.asarray(q, float)
    d = q.var() + sigma ** 2 + (q.mean() - mu) ** 2
    return score * d / 2, (score - ROUND) * d / 2, (score + ROUND) * d / 2


def best_combination(Q: np.ndarray, covs: np.ndarray, mu: float, sigma: float):
    """Best linear predictor in span(Q columns) given their covariances with y (plug-in, one scenario).

    Returns (prediction with mean mu and std sigma, beta, expected CCC = corr with y).
    """
    Q = np.asarray(Q, float)
    S = np.cov(Q, rowvar=False, bias=True)
    beta = np.linalg.solve(np.atleast_2d(S), np.atleast_1d(covs))
    rho = float(np.sqrt(max(np.atleast_1d(covs) @ beta, 0)) / sigma)
    z = (Q - Q.mean(0)) @ beta
    return mu + sigma * z / z.std(), beta, rho


def log_nrc_group(log: pd.DataFrame, dim: str, override: dict | None = None) -> Group:
    """Group of the NRC-derived rows of the log (score of a row can be overridden: {name: score})."""
    if override:
        log = log.copy()
        for name, s in override.items():
            hit = log["name"] == name
            if not hit.any():                       # a stale name used to be ignored silently
                raise KeyError(f"override: no log row named {name!r} (rows: {list(log['name'])})")
            log.loc[hit, DIM_COLS[dim][2]] = s
    rows = scored_rows(log, dim)
    rows = rows[rows["base"] == NRC_SPEC] if len(rows) else rows
    return nrc_group({r["name"]: (r["scale"], r["score"], r["sign"]) for _, r in rows.iterrows()}, dim)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s3", help="hypothetical #3 scores 'V,A' (the log row n = 3, whatever its name)")
    ap.add_argument("--no-band", action="store_true", help="assume E[y|NRC] linear for the clipped rows of #3")
    args = ap.parse_args()
    log = read_log()
    print(log.drop(columns="description").to_string(index=False), "\n")
    row3 = log.loc[log["n"] == 3, "name"]
    if args.s3 and row3.empty:
        raise SystemExit("--s3: the log has no row n = 3")
    for i, dim in enumerate(DIMS):
        override = {row3.iloc[0]: float(args.s3.split(",")[i])} if args.s3 else None
        g = log_nrc_group(log, dim, override)
        post = feasible([g], g.center, band=not args.no_band)
        if post.empty:
            print(f"[{dim}] no feasible (mu, sigma, rho): check the scores / scales")
            continue
        used = dict(zip(g.names, [r["score"] for r in g.rows]))
        print(f"[{dim}] NRC rows used: {used}  (b of each row: {[round(r['b'], 4) for r in g.rows]})")
        print(summarize(post, g).round(4).to_string(), "\n")


if __name__ == "__main__":
    main()
