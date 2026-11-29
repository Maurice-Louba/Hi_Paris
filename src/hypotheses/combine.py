# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Final submission = best linear combination of every submitted vector (leaderboard calculus, no label).

Per target (V, A):
  1. rebuild every submitted column on the test set from reports/leaderboard.csv (spec + scale, see leaderboard.py);
  2. group the rows by raw candidate; posterior over (mu, sigma) and each candidate's corr with y
     (leaderboard.feasible): every score is an interval (+-0.005), the clipping of #3 is bracketed, the NRC rows
     #1-#3 identify (mu, sigma);
  3. draw scenarios (mu, sigma, corr of every candidate) from that posterior; drop impossible ones (R^2 > 1);
  4. final p = m + s * z / sd(z), z = sum_g w_g * standardized raw_g, with (w, m, s) maximizing the posterior
     expected CCC (Bayes-optimal: w = R^-1 r~, r~ = CCC-weighted posterior mean of the correlations; m, s numeric);
  5. report: expected CCC (mean / 5% / min over scenarios) vs oracle, cov(q, y) interval of every submitted row,
     each candidate's marginal value (drop-one), weights;
  6. --out: write the file (template id order, clip to [-1, 1]) and freeze the formula in models/combine/<stem>.json
     so that the live 10 000-row run (--x sample --formula ...) reproduces it row by row (no dependence on which
     other rows are scored).

Usage:
    python -m src.hypotheses.combine                                     # report only
    python -m src.hypotheses.combine --set S3_probe=0.44,0.16            # what-if: hypothetical scores (V,A)
    python -m src.hypotheses.combine --out submissions/sub10_final.csv   # + file + frozen formula
    python -m src.hypotheses.combine --x sample --formula models/combine/sub10_final.json --out check10k.csv
    python -m src.hypotheses.combine --suggest-probe                     # best NRC probe per target
    python -m src.hypotheses.combine --screen-v denoise:smooth --screen-a "nrc:raw@ms:0.5242,0.03922" \
        --name S4_probeA --out submissions/sub04.csv                     # screening file + log row to append
Options: --exclude NAME,... | --prior flat|plausible | --objective mean|cvar | --no-band | --scenarios N
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import leaderboard as lb
from .common import DATA, DIMS, ROOT, SEED, TARGETS, load

OUT_MODELS = ROOT / "models" / "combine"
LAST_SCREEN_ROW: dict = {}                                 # log row of the last screening file built by main()
# Priors on the target scale. 'flat' = the box of leaderboard.py; 'plausible' = NRC corr <= 0.6 and the target
# mean within 0.10 of the NRC test mean (what the journal assumed in 4.7-4.8).
PRIORS = {"flat": {"rho_cap": (-1.0, 1.0), "mu_half": lb.MU_HALF_WIDTH, "sigma": lb.SIGMA_RANGE},
          "plausible": {"rho_cap": (0.0, 0.6), "mu_half": 0.10, "sigma": (0.03, 0.40)}}


# ------------------------------------------------------------------ scenario-level CCC and the Bayes-optimal final
def scenario_ccc(w, m, s, R, r, mu, sigma):
    """CCC, per scenario, of q = m + s * Zw / sd(Zw) (Z standardized columns, corr matrix R, r[i] = corr(Z, y))."""
    w = np.asarray(w, float)
    return 2 * s * sigma * (r @ w) / np.sqrt(w @ R @ w) / (s ** 2 + sigma ** 2 + (m - mu) ** 2)


def oracle_corr(R, r):
    """Best achievable corr with y in span(Z), per scenario: sqrt(r' R^-1 r)."""
    return np.sqrt(np.clip(np.einsum("ij,ij->i", r, np.linalg.solve(R, r.T).T), 0, None))


def _agg(c, objective, alpha):
    if objective == "mean":
        return c.mean()
    k = max(1, int(alpha * len(c)))
    return np.sort(c)[:k].mean()                        # CVaR: mean of the worst alpha share


def optimize_final(R, r, mu, sigma, objective: str = "mean", alpha: float = 0.1, iters: int = 50):
    """(w, m, s) maximizing the posterior mean (or CVaR_alpha) of the CCC over the scenarios."""
    R = np.atleast_2d(R)
    w = np.linalg.solve(R, r.mean(0))
    m, s = float(np.mean(mu)), float(np.mean(sigma))

    def ms_step(w, m, s):
        f = lambda th: -_agg(scenario_ccc(w, th[0], np.exp(th[1]), R, r, mu, sigma), objective, alpha)
        res = minimize(f, [m, np.log(s)], method="Nelder-Mead",
                       options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 400})
        return float(res.x[0]), float(np.exp(res.x[1]))

    if R.shape[0] == 1:                                 # one column: only the scale is free
        w = np.sign(w) if np.all(w != 0) else np.ones(1)
        m, s = ms_step(w, m, s)
        iters = 0
    for _ in range(iters):                              # alternating ascent, exact w-step for the mean objective
        m, s = ms_step(w, m, s)
        a = 2 * s * sigma / (s ** 2 + sigma ** 2 + (m - mu) ** 2)
        w_new = np.linalg.solve(R, (a[:, None] * r).sum(0))
        w_new /= np.linalg.norm(w_new)
        done = np.allclose(w_new, w / np.linalg.norm(w), atol=1e-7)
        w = w_new
        if done:
            break
    if objective != "mean":                             # polish all parameters for the CVaR objective
        def f(th):
            return -_agg(scenario_ccc(th[:-2], th[-2], np.exp(th[-1]), R, r, mu, sigma), objective, alpha)
        res = minimize(f, np.r_[w, m, np.log(s)], method="Powell", options={"xtol": 1e-6, "ftol": 1e-10})
        w, m, s = res.x[:-2] / np.linalg.norm(res.x[:-2]), float(res.x[-2]), float(np.exp(res.x[-1]))
    return np.asarray(w, float), m, s


def plugin_final(R, r, mu, sigma):
    """Naive alternative: posterior-mean correlations and scale, no uncertainty handling."""
    w = np.linalg.solve(np.atleast_2d(R), r.mean(0))
    return w / np.linalg.norm(w), float(np.mean(mu)), float(np.mean(sigma))


# ------------------------------------------------------------------ scale-identification probe (NRC at another scale)
def nrc_only_bayes(mu, sigma, rho):
    """Bayes-optimal NRC-only final under scenarios (mu, sigma, rho): (expected CCC, mean, std)."""
    R1 = np.ones((1, 1))
    w, m, s = optimize_final(R1, rho[:, None], mu, sigma)
    return float(scenario_ccc(w, m, s, R1, rho[:, None], mu, sigma).mean()), m, s


def probe_value(st: dict, sd: float, mu, sigma, rho, rng) -> tuple[float, int]:
    """Preposterior expected NRC-only Bayes CCC after submitting a probe with row stats st.

    Each posterior scenario predicts the probe's rounded score; conditioning on an outcome = keeping the
    scenarios that predict it (exact Bayes by rejection). Returns (expected CCC, number of possible outcomes).
    """
    b = rng.uniform(st["b_lo"], st["b_hi"], len(mu))
    out = np.round(lb.ccc_row(st, sd, mu, sigma, rho, b) + 1e-12, 2)
    total = 0.0
    for o in np.unique(out):
        idx = out == o
        total += idx.mean() * nrc_only_bayes(mu[idx], sigma[idx], rho[idx])[0]
    return total, len(np.unique(out))


PROBE_SHIFTS = (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)
PROBE_MULTS = (0.5, 1.0, 1.5, 2.5)


def suggest_probe(x: np.ndarray, group: lb.Group, prior: str = "flat", n: int = 6000, seed: int = SEED,
                  band: bool = True) -> pd.DataFrame:
    """Rank NRC probes 'ms:m,s' (m = Bayes mean + shift, s = Bayes std x mult) by expected NRC-only CCC gain."""
    pr = PRIORS[prior]
    post = lb.feasible([group], group.center, band=band, caps={lb.NRC_SPEC: pr["rho_cap"]},
                       mu_range=(group.center - pr["mu_half"], group.center + pr["mu_half"]), sigma_range=pr["sigma"])
    rng = np.random.default_rng(seed)
    sc = lb.sample_scenarios(post, [group], n, rng, band)
    mu, sigma, rho = sc["mu"], sc["sigma"], sc["corr"][:, 0]
    base, m0, s0 = nrc_only_bayes(mu, sigma, rho)
    rows = []
    for dm in PROBE_SHIFTS:
        for k in PROBE_MULTS:
            scale = f"ms:{m0 + dm:.4f},{k * s0:.5f}"
            st = lb.row_stats(lb.apply_scale(x, scale), x, scale)
            val, n_out = probe_value(st, group.sd, mu, sigma, rho, rng)
            rows.append({"probe_scale": scale, "expected_ccc": val, "gain": val - base, "outcomes": n_out})
    out = pd.DataFrame(rows).sort_values("expected_ccc", ascending=False).reset_index(drop=True)
    out.attrs.update(base=base, oracle=float(rho.mean()), m0=m0, s0=s0)
    return out


# ------------------------------------------------------------------ core analysis (used by the CLI and simulate.py)
def residual_on(raw, basis: list):
    """OLS residual of raw on [1, basis] over the test set: (residual, betas on the basis)."""
    B = np.column_stack([np.ones(len(raw))] + list(basis))
    beta, *_ = np.linalg.lstsq(B, raw, rcond=None)
    return raw - B @ beta, beta[1:]


def earlier_bases(all_rows: pd.DataFrame, n: int, exclude_base: str) -> list:
    """Distinct bases of the rows submitted before row n (any score), in order - the 'orth' basis."""
    prev = all_rows.loc[all_rows["n"] < n].sort_values("n")["base"]
    return [b for b in dict.fromkeys(prev) if b != exclude_base]


def make_groups(rows: pd.DataFrame, raws: dict, all_rows: pd.DataFrame | None = None) -> list:
    """Groups of submitted rows by raw candidate; raws = {base: raw vector on the test set} (updated in place
    with the residual vectors of 'orth' rows, keyed '<base>|orth<n>'). all_rows = every row of the log for this
    target, scored or not (defines the 'orth' basis)."""
    all_rows = rows if all_rows is None else all_rows
    groups = {}
    for _, r in rows.sort_values("n").iterrows():
        key, raw, sign, expand = r["base"], raws[r["base"]], r["sign"], {r["base"]: 1.0}
        if r["scale"].startswith("orth:"):
            prev = earlier_bases(all_rows, r["n"], r["base"])
            raw, beta = residual_on(r["sign"] * raws[r["base"]], [raws[b] for b in prev])
            key, sign = f"{r['base']}|orth{int(r['n'])}", 1.0
            raws[key] = raw
            expand = {r["base"]: r["sign"], **{b: -float(bj) for b, bj in zip(prev, beta)}}
        g = groups.get(key)
        if g is None:
            g = groups[key] = lb.Group(key, float(raw.std()), center=float(raw.mean()), expand=expand)
        st = lb.row_stats(lb.apply_scale(sign * raw, r["scale"]), raw, r["scale"], sign)
        g.rows.append({**st, "score": float(r["score"]), "name": r["name"]})
        g.names.append(r["name"])
    return sorted(groups.values(), key=lambda g: g.base != lb.NRC_SPEC)


def analyse(groups: list, R: np.ndarray, mx: float, prior: str = "flat", objective: str = "mean",
            n_scen: int = 20_000, band: bool = True, seed: int = SEED) -> dict:
    """Posterior scenarios + Bayes-optimal final for one target. R = corr matrix of the groups' raw vectors."""
    pr = PRIORS[prior]
    caps = {lb.NRC_SPEC: pr["rho_cap"]}
    post = lb.feasible(groups, mx, band=band, mu_range=(mx - pr["mu_half"], mx + pr["mu_half"]),
                       sigma_range=pr["sigma"], caps=caps)
    rng = np.random.default_rng(seed)
    sc = lb.sample_scenarios(post, groups, n_scen, rng, band)
    mu, sigma, r = sc["mu"], sc["sigma"], sc["corr"]
    orc = oracle_corr(R, r)
    ok = orc <= 1
    mu, sigma, r, orc = mu[ok], sigma[ok], r[ok], orc[ok]
    w, m, s = optimize_final(R, r, mu, sigma, objective)
    wp, mp, sp = plugin_final(R, r, mu, sigma)
    c = scenario_ccc(w, m, s, R, r, mu, sigma)
    cp = scenario_ccc(wp, mp, sp, R, r, mu, sigma)
    marg = {}
    for j, g in enumerate(groups):                     # drop-one marginal value of each candidate
        if len(groups) > 1:
            keep = [k for k in range(len(groups)) if k != j]
            marg[g.base] = float(orc.mean() - oracle_corr(R[np.ix_(keep, keep)], r[:, keep]).mean())
    return {"post": post, "mu": mu, "sigma": sigma, "r": r, "oracle": orc, "w": w, "m": m, "s": s,
            "ccc": c, "ccc_plugin": cp, "plugin": (wp, mp, sp), "marginal": marg, "dropped": int((~ok).sum())}


def describe(x) -> dict:
    x = np.asarray(x, float)
    return {"mean": x.mean(), "sd": x.std(), "min": x.min(), "p05": np.quantile(x, .05),
            "median": np.median(x), "p95": np.quantile(x, .95), "max": x.max()}


# ------------------------------------------------------------------ frozen formula (row-independent)
def freeze(groups: list, w, m, s, R, raws: dict) -> dict:
    """final = clip(mean + sum_b coef_b * (raw_b - center_b), -1, 1) over the BASE raw candidates (orth groups are
    expanded), with every constant computed on the full test set: row-independent."""
    sd_z = float(np.sqrt(w @ R @ w))
    coef = {}
    for j, g in enumerate(groups):
        factor = s * w[j] / (g.sd * sd_z)
        for b, c in g.expand.items():
            coef[b] = coef.get(b, 0.0) + factor * c
    terms = [{"spec": b, "coef": float(c), "center": float(raws[b].mean())} for b, c in coef.items()]
    return {"terms": terms, "mean": float(m), "std": float(s), "clip": [-1.0, 1.0]}


def apply_formula(f: dict, raws: dict) -> np.ndarray:
    z = sum(t["coef"] * (raws[t["spec"]] - t["center"]) for t in f["terms"])
    return np.clip(f["mean"] + z, *f["clip"])


def clip_adjusted(q, u, s_u, cov_uy, mu, sigma):
    """Expected CCC of the clipped final q = clip(u): cov(q, y) ~ b cov(u, y), b = cov(q, u)/var(u)."""
    b = float(((q - q.mean()) * (u - u.mean())).mean() / u.var())
    return 2 * b * cov_uy / (q.var() + sigma ** 2 + (q.mean() - mu) ** 2)


# ------------------------------------------------------------------ screening files
def screening_column(arg: str, dim: str, df, raws: dict, all_rows: pd.DataFrame, n: int, m: float, s: float):
    """Column of a screening file. arg = '[-]family:candidate[@scale]'; default scale 'orth:m,s' with (m, s) the
    current Bayes-optimal scale of the target: the candidate's residual on [1, every base already submitted for this
    target] (its new information only), mapped to the target scale (most precise slot, see simulate E3/E4)."""
    cand, _, scale = arg.partition("@")
    sign, base = lb.parse_spec(cand)
    scale = scale or f"orth:{m:.4f},{s:.5f}"
    raw = raws[base] if base in raws else lb.raw_candidate(base, df, dim)
    if scale.startswith("orth:"):
        prev = earlier_bases(all_rows, n, base)
        vec, _ = residual_on(sign * raw, [raws[b] for b in prev])
        info = 1 - vec.var() / raw.var()
        print(f"[{dim}] screening {cand}: residual on {prev}; share of its variance explained by them {info:.3f}")
    else:
        vec = sign * raw
    q = lb.apply_scale(vec, scale)
    u = lb.apply_scale(vec, scale, clip=False)
    print(f"[{dim}] column: mean {q.mean():.4f}, std {q.std():.4f}, clipped rows {int(((u > 1) | (u < -1)).sum())}")
    return q, cand, scale


# ------------------------------------------------------------------ CLI
def apply_set(log: pd.DataFrame, items: list) -> pd.DataFrame:
    """--set NAME=V,A (empty side = no score). Unknown names used to be ignored silently: now an error."""
    for item in items:
        name, vals = item.split("=")
        hit = log["name"] == name
        if not hit.any():
            raise SystemExit(f"--set: no log row named {name!r} (rows: {list(log['name'])})")
        v, a = (float(x) if x else np.nan for x in vals.split(","))
        log.loc[hit, ["valence", "arousal"]] = [v, a]
    return log


def load_x(which: str, bases: set) -> pd.DataFrame:
    from .make_submission import family
    needs_text = any(getattr(family(b.split(":")[0]), "NEEDS_TEXT", False) for b in bases if b != lb.NRC_SPEC)
    if which == "sample":
        df = pd.read_parquet(DATA / "sample_x_test.parquet")
        df["id"] = df["id"].astype("int64")
        df["source"] = df["source"].astype(str)
        df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year.astype("float32")
        df["n_hits"] = np.expm1(df["nrc_hit_count_log"].astype("float64")).round().astype("float32")
        return df
    if bases <= {lb.NRC_SPEC}:
        return load("test", columns=["id", "source", "n_hits", "nrc_V_mean", "nrc_A_mean"])
    return load("test", text=needs_text)


def report_dim(dim, groups, res, R):
    print(f"\n================ {dim} ({TARGETS[dim]})  scenarios kept: {len(res['mu'])} "
          f"(dropped {res['dropped']} with R^2 > 1)")
    post = res["post"]
    g0 = groups[0]
    print(lb.summarize(post, g0 if g0.base == lb.NRC_SPEC else None).round(4).to_string())
    print("\nsubmitted rows: implied cov(q, y) and corr(raw, y) over the posterior (rounding + scale + clip band)")
    for j, g in enumerate(groups):
        cr = res["r"][:, j]
        for row in g.rows:
            cov = row["b"] * cr * g.sd * res["sigma"]
            print(f"  {row['name']:<14} {g.base:<28} score {row['score']:.2f}  cov(q,y) in [{cov.min():.5f}, "
                  f"{cov.max():.5f}] (mean {cov.mean():.5f})  clipped rows {row['clipped']}")
        print(f"      corr({g.base}, y): mean {cr.mean():.4f}  [{cr.min():.4f}, {cr.max():.4f}]  "
              f"weight {res['w'][j]:+.4f}  drop-one loss {res['marginal'].get(g.base, float('nan')):.4f}")
    if len(groups) > 1:
        print("  corr matrix of the raw candidates:\n" + pd.DataFrame(R, index=[g.base for g in groups],
                                                                       columns=[g.base for g in groups]).round(3).to_string())
    d, dp, do = describe(res["ccc"]), describe(res["ccc_plugin"]), describe(res["oracle"])
    print(f"\nfinal scale: mean {res['m']:.4f}, std {res['s']:.4f}")
    print("expected CCC over the posterior   " + "  ".join(f"{k} {v:.4f}" for k, v in d.items()))
    print("  plug-in (no robustness)         " + "  ".join(f"{k} {v:.4f}" for k, v in dp.items()))
    print("  oracle (scenario known)         " + "  ".join(f"{k} {v:.4f}" for k, v in do.items()))
    loss = 1 - d["mean"] / do["mean"]
    print(f"next screening submissions for {dim}: map them to mean {res['m']:.4f}, std {res['s']:.4f} "
          f"(make_submission --scale-{dim.lower()} {res['m']:.4f},{res['s']:.4f})")
    if loss > 0.03 or d["p05"] < 0.7 * d["mean"]:
        print(f"WARNING [{dim}]: scale not identified - expected loss {loss:.1%} of the achievable CCC "
              f"(p05 {d['p05']:.3f} vs mean {d['mean']:.3f}). Run --suggest-probe and spend this target's column "
              f"of the next file on the NRC probe it proposes.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write the final submission here (and its formula in models/combine/)")
    ap.add_argument("--x", choices=["test", "sample"], default="test")
    ap.add_argument("--formula", help="frozen formula JSON (required with --x sample)")
    ap.add_argument("--formula-out", help="where to freeze the formula (default models/combine/<out stem>.json)")
    ap.add_argument("--exclude", default="", help="comma-separated row names to ignore")
    ap.add_argument("--set", action="append", default=[], help="NAME=V,A hypothetical scores (what-if)")
    ap.add_argument("--prior", choices=list(PRIORS), default="flat")
    ap.add_argument("--objective", choices=["mean", "cvar"], default="mean")
    ap.add_argument("--no-band", action="store_true", help="E[y|raw] linear on clipped rows (narrower)")
    ap.add_argument("--scenarios", type=int, default=20_000)
    ap.add_argument("--screen-v", help="build a SCREENING file instead of the final: V column = "
                    "'[-]family:candidate[@scale]' (default scale orth:<Bayes mean>,<Bayes std>)")
    ap.add_argument("--screen-a", help="same for arousal, e.g. 'nrc:raw@ms:0.5242,0.03922' for a scale probe")
    ap.add_argument("--name", help="name of the new log row (screening)")
    ap.add_argument("--description", help="description of the new log row (screening)")
    ap.add_argument("--suggest-probe", action="store_true",
                    help="rank NRC scale probes by expected gain (NRC rows of the log only) and exit")
    args = ap.parse_args()
    t0 = time.time()

    if args.suggest_probe:
        log = apply_set(lb.read_log(), args.set)
        for dim in DIMS:
            g = lb.log_nrc_group(log, dim)
            t = suggest_probe(lb._test_nrc(dim), g, args.prior, band=not args.no_band)
            print(f"\n[{dim}] NRC-only Bayes CCC now {t.attrs['base']:.4f} (oracle {t.attrs['oracle']:.4f}); "
                  f"Bayes scale mean {t.attrs['m0']:.4f} std {t.attrs['s0']:.4f}. Best probes "
                  f"(submit with make_submission --{'valence' if dim == 'V' else 'arousal'} nrc:raw "
                  f"--scale-{dim.lower()} m,s):")
            print(t.head(6).round(4).to_string(index=False))
        print(f"done in {time.time() - t0:.1f}s")
        return

    if args.x == "sample":
        if not args.formula:
            raise SystemExit("--x sample needs --formula (frozen on the full test set)")
        f = json.loads(Path(args.formula).read_text())
        bases = {t["spec"] for d in DIMS for t in f[d]["terms"]}
        df = load_x("sample", bases)
        sub = pd.DataFrame({"id": df["id"].to_numpy()})
        for dim in DIMS:
            raws = {b: lb.raw_candidate(b, df, dim) for b in {t["spec"] for t in f[dim]["terms"]}}
            sub[TARGETS[dim]] = apply_formula(f[dim], raws)
        print(sub.describe().round(4).to_string(), f"\n{len(sub)} rows in {time.time() - t0:.1f}s")
        if args.out:
            sub.to_csv(args.out, index=False)
            print("written", args.out)
        return

    log = apply_set(lb.read_log(), args.set)
    exclude = {e for e in args.exclude.split(",") if e}
    all_rows = {dim: lb.scored_rows(log, dim, exclude, scored_only=False) for dim in DIMS}
    rows = {dim: r[r["score"].notna()] if len(r) else r for dim, r in all_rows.items()}
    screen = {"V": args.screen_v, "A": args.screen_a}
    if any(screen.values()) and not all(screen.values()):
        raise SystemExit("a file carries both columns: give --screen-v AND --screen-a "
                         "(e.g. an NRC probe 'nrc:raw@ms:m,s' in the column that needs scale identification)")
    new_bases = {lb.parse_spec(v.partition("@")[0])[1] for v in screen.values() if v}
    bases = set().union(*(set(r["base"]) for r in all_rows.values() if len(r))) | new_bases
    df = load_x("test", bases)
    sub = pd.DataFrame({"id": df["id"].astype("int64").to_numpy()})
    formula = {"log": log.to_dict(orient="records"), "prior": args.prior, "objective": args.objective}
    new_row = {"n": int(log["n"].max()) + 1, "name": args.name or f"S{int(log['n'].max()) + 1}"}
    for dim in DIMS:
        if rows[dim].empty:
            raise SystemExit(f"no scored row for {dim}")
        raws = {b: lb.raw_candidate(b, df, dim) for b in set(all_rows[dim]["base"])}
        groups = make_groups(rows[dim], raws, all_rows[dim])
        Z = np.column_stack([raws[g.base] for g in groups])
        R = np.atleast_2d(np.corrcoef(Z, rowvar=False))
        res = analyse(groups, R, groups[0].center, args.prior, args.objective, args.scenarios, not args.no_band)
        report_dim(dim, groups, res, R)
        if screen[dim]:                                 # screening file: one candidate per target
            sub[TARGETS[dim]], spec, scale = screening_column(screen[dim], dim, df, raws, all_rows[dim],
                                                              new_row["n"], res["m"], res["s"])
            col = "valence" if dim == "V" else "arousal"
            new_row.update({f"{col}_spec": spec, f"{col}_scale": scale})
            continue
        f = freeze(groups, res["w"], res["m"], res["s"], R, raws)
        q = apply_formula(f, raws)
        u = f["mean"] + sum(t["coef"] * (raws[t["spec"]] - t["center"]) for t in f["terms"])
        cov_uy = res["s"] * res["sigma"] * (res["r"] @ res["w"]) / np.sqrt(res["w"] @ R @ res["w"])
        cc = clip_adjusted(q, u, res["s"], cov_uy, res["mu"], res["sigma"])
        print(f"final file: {int(((u > 1) | (u < -1)).sum())} rows clipped; expected CCC after clipping: "
              f"mean {cc.mean():.4f}, p05 {np.quantile(cc, .05):.4f}, min {cc.min():.4f}")
        formula[dim] = {**f, "expected_ccc_mean": float(cc.mean()), "expected_ccc_p05": float(np.quantile(cc, .05))}
        sub[TARGETS[dim]] = q
    if args.out:
        tmpl = pd.read_parquet(DATA / "y_test_zero.parquet")
        assert (sub["id"].to_numpy() == tmpl["id"].astype("int64").to_numpy()).all(), "id order != template"
        assert list(sub.columns) == list(tmpl.columns) and sub.notna().all().all()
        sub.to_csv(args.out, index=False)
        print(f"\nwritten {args.out}")
        if any(screen.values()):
            LAST_SCREEN_ROW.clear()
            LAST_SCREEN_ROW.update(new_row)
            line = pd.DataFrame([{**{c: "" for c in lb.LOG_COLUMNS}, **new_row,
                                  "description": args.description or "screening file built by combine.py"}])
            print("append this row to reports/leaderboard.csv BEFORE submitting (scores filled in afterwards):")
            print(line[lb.LOG_COLUMNS].to_csv(index=False, header=False).strip())
        else:
            fpath = Path(args.formula_out) if args.formula_out else OUT_MODELS / f"{Path(args.out).stem}.json"
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(json.dumps(formula, indent=1, default=str))
            print(f"formula frozen in {fpath} (live run: --x sample --formula {fpath})")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
