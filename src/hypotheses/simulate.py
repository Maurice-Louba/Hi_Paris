# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Monte Carlo validation of the leaderboard calculus (leaderboard.py + combine.py), without any label.

Every score is a deterministic function of moments (CCC = 2 cov / (var q + sigma^2 + (mean q - mu)^2)) rounded to
2 decimals, so most experiments run at the moment level: the NRC rows #1-#3 use the exact moments of the real test
vectors (clipping included); candidates live in a small Gram-matrix space. Truths are drawn from the posterior
given the OBSERVED #1/#2 scores, so every simulated world reproduces 0.06/0.27 (V) and 0.01/0.13 (A).

Experiments (python -m src.hypotheses.simulate --exp E0,E1,...):
  E0  row-level end-to-end check on the real test rows (synthetic y, linear and non-linear in NRC): files built
      with the real scale code (clip included), scores rounded, combine.analyse + frozen formula -> realized CCC.
  E1  each possible #3 score: its probability and what it leaves of (mu, sigma, rho); NRC-only Bayes CCC vs oracle.
  E2  value of a scale-identification probe (NRC at another mean / std) after #3, per #3 outcome and design.
  E3  screening precision: which scale (and raw vs NRC-orthogonalized submission) estimates a candidate's
      partial correlation best.
  E4  full pipeline: 5 candidates screened sequentially (1-3 carry signal) + final combination; realized vs oracle
      for several strategies; for A, probe + 4 candidates vs 5 candidates.
  E5  value of information and slot ordering (E[p^2] ranking, adaptive refinement, V/A pairing).
Priors: 'plausible' truth = |mu - NRC mean| <= 0.10, sigma >= 0.03, corr(NRC, y) <= 0.6 (journal 4.7-4.8);
the estimation side uses the 'flat' box of leaderboard.py unless stated.
"""
import argparse
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import combine as cb
from . import leaderboard as lb
from .common import DIMS, SCALE3, SEED

OBS = {"V": (0.06, 0.27), "A": (0.01, 0.13)}            # observed #1, #2
ROWS = {"S1": "affine:-1,2", "S0_raw": "affine:0,1"}
S3_SCALE = {d: lb.legacy_scale("S3_stretch", d) for d in DIMS}   # exact construction of the #3 file
P_RANGE = {"V": (0.05, 0.20), "A": (0.04, 0.15)}         # partial corr of signal candidates (E4)
GRID = {"n": 200, "refine": 120}


# ------------------------------------------------------------------ NRC design from the real test vectors
@dataclass
class NRC:
    dim: str
    x: np.ndarray
    mx: float
    sx: float
    rows: dict                                           # name -> row_stats (real vectors, clip included)

    def stats(self, scale: str) -> dict:
        return lb.row_stats(lb.apply_scale(self.x, scale), self.x, scale)

    def group(self, scores: dict, extra: dict | None = None) -> lb.Group:
        """NRC group with {name: score} (#1-#3 names) plus extra {name: (stats, score)} probes."""
        g = lb.Group(lb.NRC_SPEC, self.sx, center=self.mx)
        for name, s in scores.items():
            g.rows.append({**self.rows[name], "score": s})
            g.names.append(name)
        for name, (st, s) in (extra or {}).items():
            g.rows.append({**st, "score": s})
            g.names.append(name)
        return g


def nrc_design(dim: str) -> NRC:
    x = lb._test_nrc(dim)
    d = NRC(dim, x, float(x.mean()), float(x.std()), {})
    d.rows = {"S1": d.stats(ROWS["S1"]), "S0_raw": d.stats(ROWS["S0_raw"]), "S3_stretch": d.stats(S3_SCALE[dim])}
    return d


def exact(st: dict, sd, corr, mu, sigma, b=None):
    return lb.ccc_row(st, sd, mu, sigma, corr, b)


def rnd(s):
    return np.round(np.asarray(s, float) + 1e-12, 2)


def prior_kw(nd: NRC, prior: str) -> dict:
    p = cb.PRIORS[prior]
    return {"mu_range": (nd.mx - p["mu_half"], nd.mx + p["mu_half"]), "sigma_range": p["sigma"],
            "caps": {lb.NRC_SPEC: p["rho_cap"]}}


def posterior(nd: NRC, scores: dict, prior: str, extra=None, n_scen=4000, rng=None):
    g = nd.group(scores, extra)
    post = lb.feasible([g], nd.mx, n=GRID["n"], refine=GRID["refine"], **prior_kw(nd, prior))
    sc = lb.sample_scenarios(post, [g], n_scen, rng or np.random.default_rng(SEED))
    return post, sc["mu"], sc["sigma"], sc["corr"][:, 0]


def nrc_only_bayes(mu, sigma, rho):
    """Bayes-optimal NRC-only final (scale chosen under the posterior): mean CCC, and its (m, s)."""
    return cb.nrc_only_bayes(mu, sigma, rho)


def draw_truths(nd: NRC, n: int, rng, prior: str = "plausible"):
    """(mu, sigma, rho, b3) consistent with the observed #1/#2 scores; b3 = effective #3 slope (clip band)."""
    _, mu, sg, rho = posterior(nd, dict(zip(["S1", "S0_raw"], OBS[nd.dim])), prior, n_scen=n, rng=rng)
    r3 = nd.rows["S3_stretch"]
    b3 = rng.uniform(r3["b_lo"], r3["b_hi"], len(mu))
    return mu, sg, rho, b3


def s3_score(nd, mu, sg, rho, b3):
    return rnd(exact(nd.rows["S3_stretch"], nd.sx, rho, mu, sg, b3))


# ------------------------------------------------------------------ E1: what each #3 score leaves
def e1(nd: NRC, rng, n=30_000):
    rows = []
    preds = {}
    for prior in ("flat", "plausible"):
        _, mu, sg, rho = posterior(nd, dict(zip(["S1", "S0_raw"], OBS[nd.dim])), prior, n_scen=n, rng=rng)
        r3 = nd.rows["S3_stretch"]
        s3 = rnd(exact(r3, nd.sx, rho, mu, sg, rng.uniform(r3["b_lo"], r3["b_hi"], len(mu))))
        preds[prior] = pd.Series(s3).value_counts(normalize=True)
    before = {}
    for prior in ("flat", "plausible"):
        _, mu, sg, rho = posterior(nd, dict(zip(["S1", "S0_raw"], OBS[nd.dim])), prior, rng=rng)
        c, *_ = nrc_only_bayes(mu, sg, rho)
        before[prior] = (mu, sg, rho, c)
    outcomes = sorted(set(preds["flat"].index[preds["flat"] >= 0.01]) | set(preds["plausible"].index[preds["plausible"] >= 0.01]))
    for s3 in outcomes:
        row = {"s3": s3, "P_flat": preds["flat"].get(s3, 0.0), "P_plaus": preds["plausible"].get(s3, 0.0)}
        for prior in ("flat", "plausible"):
            try:
                _, mu, sg, rho = posterior(nd, {"S1": OBS[nd.dim][0], "S0_raw": OBS[nd.dim][1], "S3_stretch": s3},
                                           prior, rng=rng)
            except ValueError:
                continue
            c, m, s = nrc_only_bayes(mu, sg, rho)
            tag = "f" if prior == "flat" else "p"
            row.update({f"mu_{tag}": f"{mu.mean():.3f}±{mu.std():.3f} [{mu.min():.3f},{mu.max():.3f}]",
                        f"sigma_{tag}": f"{sg.mean():.3f}±{sg.std():.3f} [{sg.min():.3f},{sg.max():.3f}]",
                        f"rho_{tag}": f"{rho.mean():.3f}±{rho.std():.3f} [{rho.min():.3f},{rho.max():.3f}]",
                        f"ccc_{tag}": round(c, 4), f"loss_{tag}": round(rho.mean() - c, 4)})
        rows.append(row)
    out = pd.DataFrame(rows)
    hdr = []
    for prior, (mu, sg, rho, c) in before.items():
        hdr.append(f"  before #3 [{prior}]: mu {mu.mean():.3f}±{mu.std():.3f}, sigma {sg.mean():.3f}±{sg.std():.3f}, "
                   f"rho {rho.mean():.3f}±{rho.std():.3f}; NRC-only Bayes CCC {c:.4f} vs oracle {rho.mean():.4f}")
    return out, "\n".join(hdr)


# ------------------------------------------------------------------ E2: value of a scale-identification probe
def e2(nd: NRC, rng, s3_values, prior: str, n=4000):
    """Best NRC probe after each #3 outcome (combine.suggest_probe: preposterior NRC-only Bayes CCC)."""
    rows = []
    for s3 in s3_values:
        g = nd.group({"S1": OBS[nd.dim][0], "S0_raw": OBS[nd.dim][1], "S3_stretch": s3})
        try:
            t = cb.suggest_probe(nd.x, g, prior, n=n, seed=int(rng.integers(1 << 31)))
        except ValueError:
            continue
        base, orc, best = t.attrs["base"], t.attrs["oracle"], t.iloc[0]
        rows.append({"s3": s3, "oracle": orc, "ccc_no_probe": base, "ccc_best_probe": best["expected_ccc"],
                     "probe_gain": best["gain"], "best_probe_scale": best["probe_scale"], "outcomes": best["outcomes"],
                     "rel_loss_no_probe": 1 - base / orc, "rel_loss_probe": 1 - best["expected_ccc"] / orc})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ moment-level candidate world
@dataclass
class World:
    mu: float
    sigma: float
    rho: float
    b3: float
    G: np.ndarray            # corr matrix of [x, c_1..c_K]
    ry: np.ndarray           # corr of each base vector with y


def make_world(mu, sigma, rho, b3, K, rng, p_range, n_signal=None, a_range=(0.2, 0.9), kappa=0.3,
               a=None, p=None) -> World:
    a = rng.uniform(*a_range, K) if a is None else np.asarray(a, float)
    Ru = (1 - kappa) * np.eye(K) + kappa * np.ones((K, K))
    if p is None:
        J = rng.choice(K, size=n_signal or rng.integers(1, 4), replace=False)
        pJ = rng.uniform(*p_range, len(J))
    else:
        J, pJ = np.flatnonzero(np.asarray(p) != 0), np.asarray(p, float)[np.asarray(p) != 0]
    t = np.zeros(K)
    if len(J):
        h = np.linalg.solve(Ru[np.ix_(J, J)], pJ)
        if rho ** 2 + pJ @ h > 0.95:
            h *= np.sqrt((0.95 - rho ** 2) / (pJ @ h))
        t = Ru[:, J] @ h
    sa = np.sqrt(1 - a ** 2)
    G = np.eye(K + 1)
    G[0, 1:] = G[1:, 0] = a
    G[1:, 1:] = np.outer(a, a) + np.outer(sa, sa) * Ru
    np.fill_diagonal(G, 1.0)
    ry = np.r_[rho, a * rho + sa * t]
    return World(mu, sigma, rho, b3, G, ry)


def residualize(alpha, basis, G):
    if not basis:
        return alpha
    B = np.column_stack(basis)
    return alpha - B @ np.linalg.solve(B.T @ G @ B, B.T @ G @ alpha)


def run_strategy(nd: NRC, w: World, s3: float, orth: bool, scale: str, final: str, prior: str, rng,
                 order=None, probe=None, n_cand=None, n_scen=1200):
    """Sequential screening + final. Returns realized CCC, oracle, NRC-only realized, partial-corr errors."""
    K = len(w.ry) - 1
    order = list(range(K)) if order is None else list(order)
    order = order[:n_cand] if n_cand else order
    scores = {"S1": OBS[nd.dim][0], "S0_raw": OBS[nd.dim][1], "S3_stretch": s3}
    extra = {}
    if probe is not None:                                   # probe = scale string of an NRC probe
        st = nd.stats(probe)
        extra["probe"] = (st, float(rnd(exact(st, nd.sx, w.rho, w.mu, w.sigma, rng.uniform(st["b_lo"], st["b_hi"])))))
    _, mu_s, sg_s, rho_s = posterior(nd, scores, prior, extra, n_scen=2000, rng=rng)
    m_hat, s_hat = float(mu_s.mean()), float(sg_s.mean())
    m_scr, s_scr = {"s3": SCALE3[nd.dim], "post": (m_hat, s_hat), "nrc": (nd.mx, nd.sx),
                    "wide": (m_hat, 2 * s_hat), "narrow": (m_hat, 0.5 * s_hat)}[scale]
    e0 = np.eye(K + 1)
    cols, groups = [e0[0]], [nd.group(scores, extra)]
    for k in order:
        v = residualize(e0[k + 1], cols, w.G) if orth else e0[k + 1]
        v = v / np.sqrt(v @ w.G @ v)
        r_true = float(v @ w.ry)
        sc = float(rnd(2 * s_scr * w.sigma * r_true / (s_scr ** 2 + w.sigma ** 2 + (m_scr - w.mu) ** 2)))
        g = lb.Group(f"c{k}", 1.0, center=0.0)
        g.rows.append({"mean": m_scr, "var": s_scr ** 2, "b": s_scr, "b_lo": s_scr, "b_hi": s_scr, "score": sc,
                       "clipped": 0})
        g.names.append(f"c{k}")
        cols.append(v)
        groups.append(g)
    V = np.column_stack(cols)
    R = V.T @ w.G @ V
    r_true = V.T @ w.ry
    res = cb.analyse(groups, R, nd.mx, prior=prior, n_scen=n_scen, seed=int(rng.integers(1 << 31)))
    wv, m, s = (res["w"], res["m"], res["s"]) if final == "bayes" else res["plugin"]
    corr = float(wv @ r_true / np.sqrt(wv @ R @ wv))
    real = 2 * s * w.sigma * corr / (s ** 2 + w.sigma ** 2 + (m - w.mu) ** 2)
    oracle = float(np.sqrt(r_true @ np.linalg.solve(R, r_true)))
    # innovations (Gram-Schmidt in submission order): q = L^-1 r is the corr of each candidate's new part with y,
    # same units whatever was submitted; oracle^2 = |q|^2. Error of the posterior-mean estimate, candidates only.
    L = np.linalg.cholesky(R)
    q_true = np.linalg.solve(L, r_true)
    q_hat = np.linalg.solve(L, res["r"].mean(0))
    err = float(np.sqrt(np.mean((q_hat - q_true)[1:] ** 2)))
    nrc_real = 2 * s * w.sigma * w.rho / (s ** 2 + w.sigma ** 2 + (m - w.mu) ** 2)
    return {"real": real, "oracle": oracle, "nrc_at_final_scale": nrc_real, "pcorr_rmse": err,
            "pred": float(res["ccc"].mean()) if final == "bayes" else float(res["ccc_plugin"].mean()),
            "scale_err_mu": m - w.mu, "scale_err_sigma": s - w.sigma}


# ------------------------------------------------------------------ E3: screening precision by scale
def e3(nd: NRC, rng, reps=40):
    out = []
    mu, sg, rho, b3 = draw_truths(nd, reps, rng)
    for i in range(len(mu)):
        s3 = float(s3_score(nd, mu[i], sg[i], rho[i], b3[i]))
        for a in (0.3, 0.9):
            w = make_world(mu[i], sg[i], rho[i], b3[i], 1, rng, None, a=[a], p=[0.10])
            for orth in (False, True):
                for scale in ("s3", "post", "nrc", "wide"):
                    r = run_strategy(nd, w, s3, orth, scale, "plugin", "plausible", rng, n_scen=800)
                    out.append({"a": a, "orth": orth, "scale": scale, **r})
    df = pd.DataFrame(out)
    df["gap"] = df["oracle"] - df["real"]
    return df.groupby(["a", "orth", "scale"]).agg(pcorr_rmse=("pcorr_rmse", "mean"), gap=("gap", "mean"),
                                                   real=("real", "mean"), oracle=("oracle", "mean")).round(4)


# ------------------------------------------------------------------ E4: full pipeline
STRATS = {
    "R1 orth@post bayes [flat]": dict(orth=True, scale="post", final="bayes", prior="flat"),
    "R2 raw@s3 plugin [flat]": dict(orth=False, scale="s3", final="plugin", prior="flat"),
    "R3 raw@s3 bayes [flat]": dict(orth=False, scale="s3", final="bayes", prior="flat"),
    "R4 orth@s3 bayes [flat]": dict(orth=True, scale="s3", final="bayes", prior="flat"),
    "R5 orth@post bayes [plausible]": dict(orth=True, scale="post", final="bayes", prior="plausible"),
}


def best_probe(nd, s3, prior, rng):
    t = e2(nd, rng, [s3], prior, n=3000)
    return None if t.empty else t["best_probe_scale"].iloc[0]


def e4(nd: NRC, rng, reps=60, K=5, probe_table: dict | None = None):
    """probe_table = {s3: best probe scale} (E2, flat prior); missing outcomes are computed on the fly."""
    out = []
    mu, sg, rho, b3 = draw_truths(nd, reps, rng)
    probe_cache = dict(probe_table or {})
    for i in range(len(mu)):
        s3 = float(s3_score(nd, mu[i], sg[i], rho[i], b3[i]))
        w = make_world(mu[i], sg[i], rho[i], b3[i], K, rng, P_RANGE[nd.dim])
        for name, kw in STRATS.items():
            out.append({"strategy": name, **run_strategy(nd, w, s3, rng=rng, **kw)})
        rev = run_strategy(nd, w, s3, rng=rng, order=list(range(K))[::-1], **STRATS["R1 orth@post bayes [flat]"])
        out.append({"strategy": "R1 reversed order", **rev})
        s3 = round(s3, 2)
        if s3 not in probe_cache:
            probe_cache[s3] = best_probe(nd, s3, "flat", rng)
        if probe_cache[s3]:
            out.append({"strategy": f"R6 probe + {K - 1} cand [flat]",
                        **run_strategy(nd, w, s3, rng=rng, probe=probe_cache[s3], n_cand=K - 1,
                                       **STRATS["R1 orth@post bayes [flat]"])})
            out.append({"strategy": f"R7 probe + {K} cand [flat]",
                        **run_strategy(nd, w, s3, rng=rng, probe=probe_cache[s3],
                                       **STRATS["R1 orth@post bayes [flat]"])})
        out.append({"strategy": f"R8 {K - 1} cand, no probe [flat]",
                    **run_strategy(nd, w, s3, rng=rng, n_cand=K - 1, **STRATS["R1 orth@post bayes [flat]"])})
    df = pd.DataFrame(out)
    df["gap"] = df["oracle"] - df["real"]
    df["pred_err"] = df["pred"] - df["real"]
    agg = df.groupby("strategy").agg(real=("real", "mean"), real_p05=("real", lambda v: np.quantile(v, .05)),
                                     oracle=("oracle", "mean"), gap=("gap", "mean"),
                                     gap_p95=("gap", lambda v: np.quantile(v, .95)),
                                     pred_minus_real=("pred_err", "mean"),
                                     nrc_only=("nrc_at_final_scale", "mean"), pcorr_rmse=("pcorr_rmse", "mean"),
                                     abs_mu_err=("scale_err_mu", lambda v: np.mean(np.abs(v))),
                                     abs_sigma_err=("scale_err_sigma", lambda v: np.mean(np.abs(v))))
    return agg.round(4), df


# ------------------------------------------------------------------ E5: value of information / ordering
def e5(rng, n=20_000):
    """Stylized VOI with NRC-orthogonalized screening (estimation noise ~ U(+-0.005), additive in rho^2)."""
    rows = []
    for dim, rho in (("V", 0.33), ("A", 0.17)):
        # gain of one candidate with partial corr p (given NRC + previous), final at the right scale
        for p in (0.03, 0.05, 0.10, 0.15, 0.20):
            noise = rng.uniform(-0.005, 0.005, n)
            ph = p + noise                               # estimated partial corr
            real = (rho * rho + ph * p) / np.sqrt(rho ** 2 + ph ** 2)
            rows.append({"dim": dim, "item": f"gain of one candidate, partial corr {p:.2f}",
                         "value": float(real.mean() - rho)})
        # 'safe' (p ~ U(0.03, 0.07)) vs 'risky' (0 w.p. 0.6, else U(0.08, 0.25)) candidates
        safe = rng.uniform(0.03, 0.07, n)
        risky = np.where(rng.random(n) < 0.6, 0.0, rng.uniform(0.08, 0.25, n))
        for name, p in (("safe  E[p]=0.050", safe), ("risky E[p]=0.066", risky)):
            rows.append({"dim": dim, "item": f"{name}: E[p^2]={np.mean(p ** 2):.4f}, expected gain",
                         "value": float(np.mean(np.sqrt(rho ** 2 + p ** 2) - rho))})
        # 5 slots, pool = 3 risky families + 5 safe ones (their p is unknown before screening). A risky family
        # that scores can be refined in a later slot: the refinement's NEW part has partial corr lam * p.
        # explore-first: 3 risky, then refine the (observed) winners, fill with safe ones.
        # safe-first: 2 safe, then 3 risky, no slot left to refine (same set as ranking by E[p^2] non-adaptively).
        # all-safe: 5 safe (ranking by E[p] instead of E[p^2]).
        for lam in (0.3, 0.5):
            res = {"explore-first (risky first, refine winners)": [], "safe-first / non-adaptive E[p^2]": [],
                   "all safe (ranked by E[p])": []}
            for _ in range(4000):
                pr = np.where(rng.random(3) < 0.6, 0.0, rng.uniform(0.08, 0.25, 3))
                ps = rng.uniform(0.03, 0.07, 5)
                extra = sorted([lam * p for p in pr if p > 0], reverse=True)[:2]
                fill = list(extra) + list(ps[: 2 - len(extra)])
                res["explore-first (risky first, refine winners)"].append(
                    np.sqrt(rho ** 2 + np.sum(pr ** 2) + np.sum(np.square(fill))))
                res["safe-first / non-adaptive E[p^2]"].append(np.sqrt(rho ** 2 + np.sum(ps[:2] ** 2) + np.sum(pr ** 2)))
                res["all safe (ranked by E[p])"].append(np.sqrt(rho ** 2 + np.sum(ps ** 2)))
            for k, v in res.items():
                rows.append({"dim": dim, "item": f"5 slots, lam={lam}, {k}: expected final corr",
                             "value": float(np.mean(v))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E0: row-level end-to-end check
def e0(rng, reps=3):
    from .common import load, nrc
    te = load("test", columns=["n_hits", "nrc_V_mean", "nrc_A_mean"])
    out = []
    for dim in DIMS:
        nd = nrc_design(dim)
        x = nrc(te, dim)
        z = (x - x.mean()) / x.std()
        nh = te["n_hits"].to_numpy()
        mu, sg, rho, _ = draw_truths(nd, reps, rng)
        for i in range(reps):
            for kind in ("linear", "nonlinear"):
                # nonlinear: the target ignores most of the NRC deviation of 1-2 hit speeches (where #3 clips)
                zx = z if kind == "linear" else np.where(nh <= 2, 0.3 * z, z)
                zx = (zx - zx.mean()) / zx.std()
                u, e, nz = rng.standard_normal((3, len(x)))
                u -= (u @ z) / len(x) * z
                u /= u.std()
                p = 0.12 if dim == "V" else 0.08
                rr = np.corrcoef(zx, z)[0, 1]
                lat = rho[i] / rr * zx + p * u
                y = mu[i] + sg[i] * (lat + np.sqrt(max(1 - lat.var(), 0.05)) * e)
                cand = 0.7 * z + 0.5 * u + 0.5 * nz                  # a candidate correlated with NRC
                cand_res = cand - np.polyval(np.polyfit(x, cand, 1), x)
                rows = []
                for k, (name, scale) in enumerate((("S1", ROWS["S1"]), ("S0_raw", ROWS["S0_raw"]),
                                                    ("S3_stretch", S3_SCALE[dim])), start=1):
                    rows.append({"n": k, "name": name, "base": lb.NRC_SPEC, "sign": 1.0, "scale": scale,
                                 "score": float(rnd(cb_ccc(lb.apply_scale(x, scale), y)))})
                _, mu_s, sg_s, _ = posterior(nd, {r["name"]: r["score"] for r in rows}, "flat", rng=rng)
                scr = f"ms:{mu_s.mean():.4f},{sg_s.mean():.5f}"
                rows.append({"n": 4, "name": "cand", "base": "cand_res", "sign": 1.0, "scale": scr,
                             "score": float(rnd(cb_ccc(lb.apply_scale(cand_res, scr), y)))})
                raws = {lb.NRC_SPEC: x, "cand_res": cand_res}
                groups = cb.make_groups(pd.DataFrame(rows), raws)
                Z = np.column_stack([raws[g.base] for g in groups])
                R = np.corrcoef(Z, rowvar=False)
                res = cb.analyse(groups, R, nd.mx, n_scen=4000, seed=int(rng.integers(1 << 31)))
                f = cb.freeze(groups, res["w"], res["m"], res["s"], R, raws)
                q = cb.apply_formula(f, raws)
                beta = np.linalg.lstsq(np.column_stack([np.ones(len(x)), Z]), y, rcond=None)[0]
                orc = np.corrcoef(np.column_stack([np.ones(len(x)), Z]) @ beta, y)[0, 1]
                out.append({"dim": dim, "kind": kind, "true_mu": mu[i], "true_sigma": sg[i], "true_rho": rho[i],
                            "scores": "/".join(f"{r['score']:.2f}" for r in rows),
                            "realized": cb_ccc(q, y), "predicted": float(res["ccc"].mean()),
                            "pred_p05": float(np.quantile(res["ccc"], .05)), "oracle_corr": orc})
    return pd.DataFrame(out)


def cb_ccc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    cov = ((a - a.mean()) * (b - b.mean())).mean()
    return float(2 * cov / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="E0,E1,E2,E3,E4,E5")
    ap.add_argument("--reps", type=int, default=60, help="truths per target in E3/E4")
    ap.add_argument("--out-dir", help="also write each table as CSV here")
    ap.add_argument("--load-dir", help="read E2_<dim>_flat.csv from a previous run (probe designs for E4)")
    args = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    rng = np.random.default_rng(SEED)
    exps = set(args.exp.split(","))
    tables = {}
    t0 = time.time()
    if "E0" in exps:
        tables["E0"] = e0(rng)
        print("\n=== E0 row-level end-to-end (synthetic y on the real test rows)\n", tables["E0"].round(4).to_string(index=False))
    designs = {d: nrc_design(d) for d in DIMS}
    for dim in DIMS:
        nd = designs[dim]
        if "E1" in exps:
            t, hdr = e1(nd, rng)
            tables[f"E1_{dim}"] = t
            print(f"\n=== E1 [{dim}] each possible #3 score (f = flat prior, p = plausible prior)\n{hdr}\n", t.to_string(index=False))
        if "E2" in exps:
            s3s = sorted(tables.get(f"E1_{dim}", pd.DataFrame({"s3": []}))["s3"].tolist()) or \
                ([0.31, 0.32, 0.33, 0.34] if dim == "V" else [0.14, 0.15, 0.16, 0.17])
            for prior in ("flat", "plausible"):
                t = e2(nd, rng, s3s, prior)
                tables[f"E2_{dim}_{prior}"] = t
                print(f"\n=== E2 [{dim}, {prior}] scale probe after #3 (NRC-only final)\n", t.round(4).to_string(index=False))
        if "E3" in exps:
            t = e3(nd, rng, reps=max(8, args.reps // 3))
            tables[f"E3_{dim}"] = t
            print(f"\n=== E3 [{dim}] screening one candidate (corr a with NRC, partial corr 0.10)\n", t.to_string())
        if "E4" in exps:
            e2t = tables.get(f"E2_{dim}_flat")
            if e2t is None and args.load_dir:
                from pathlib import Path
                f = Path(args.load_dir) / f"E2_{dim}_flat.csv"
                e2t = pd.read_csv(f) if f.exists() else None
            ptab = None if e2t is None else {round(float(a), 2): b for a, b in zip(e2t["s3"], e2t["best_probe_scale"])}
            t, raw = e4(nd, rng, reps=args.reps, probe_table=ptab)
            tables[f"E4_{dim}"] = t
            print(f"\n=== E4 [{dim}] full pipeline, 5 candidates (1-3 with partial corr in {P_RANGE[dim]})\n", t.to_string())
        print(f"[{time.time() - t0:.0f}s]")
    if "E5" in exps:
        tables["E5"] = e5(rng)
        print("\n=== E5 value of information\n", tables["E5"].round(4).to_string(index=False))
    if args.out_dir:
        from pathlib import Path
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        for k, t in tables.items():
            t.to_csv(Path(args.out_dir) / f"{k}.csv")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
