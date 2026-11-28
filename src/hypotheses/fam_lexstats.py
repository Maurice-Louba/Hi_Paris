# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Family 'lexstats': do the OTHER provided lexicon statistics carry signal beyond the NRC mean?

Every candidate is a row-wise function of the provided nrc_* / ctx_* columns (no text, no external resource).
Three versions per candidate: '<cand>' as is, '<cand>_res' = minus its global linear fit on the own-dim NRC mean,
'<cand>_wres' = minus a fit on the own-dim NRC mean + one intercept per parliament (within-parliament new
information only: the slot does not mix the lexical hypothesis with between-parliament offsets of y).
Every output column is then clipped to its train [0.5%, 99.5%] quantiles. The only fitted quantities (fit, on the
cached train sample, ~10 s) are these slopes / intercepts / quantiles, so a speech's value never depends on which
other rows are scored. Screening tip: when corr(candidate, NRC) is high, submit a residual version: its score reads
the partial correlation p directly (+-0.005) instead of amplifying the rounding by 1/sqrt(1 - corr^2).

Shortlist (see the StructuredOutput of the screening run): V crossA_wres, negflip_wres (use a V std <= 0.10, the
s3 scale clips 2 166 rows), -vabs_res (minus sign: its long tail must point down); A vneg_wres, vabs.
Review caveats: the test was split from train BY EXACT TEXT (none of the 1 000 most frequent test texts occurs in
train_s, ~8 100 copies expected under a row split), so a few test-only French formulae ('Très bien !' 8 186 rows,
'Eh oui !' 2 517, 'Défavorable.' 1 710: NRC V 0.13) carry 20-40 % of each candidate's variance (17 % of vneg_wres
from 'Défavorable.' alone): a slot's score mostly reads how the target rates those few texts. vabs__A is the same
vector as construct:vext__A (corr 0.994) and negflip_wres the same hypothesis as construct:vneg: screen one of each.

Definitions recovered from single-hit speeches (n_hits = 1): fraction_above_060 / below_040 = share of hits with
score > .6 / < .4; ctx_extreme_positive / negative = valence > .7 / < .3; ctx_high_arousal = arousal > .6
(= nrc_A_fraction_above_060); ctx_negative_high_arousal = valence < .4 and arousal > .6;
ctx_lexical_emotional_magnitude_mean = mean over hits of sqrt((v-.5)^2 + (a-.5)^2).
Exact identity used below, with d = v - .5 per hit:  NRC mean - .5 = E[d+] - E[d-],  mean_abs_neutral =
E[d+] + E[d-]. So the positive and negative valence MASSES E[d+], E[d-] are known exactly per speech.

Label-free diagnostics (python -m src.hypotheses.fam_lexstats, ~30 s):
  1. test: corr with raw NRC (both dims), corr with own NRC on long speeches (n_hits >= 30), new_info_share vs
     own-dim NRC, share of the new part (residual) carried by speeches with <= 3 hits;
  2. train_s: signal share from Var(c | parliament, n_hits bin) = tau^2 + kappa / n, fitted on bins n >= 6 then
     noise = kappa * E[1/n] (a fit on n >= 2 mistakes the large latent spread of short formulae for noise).
     Only meaningful for mean-like statistics (bounded / ratio features break the 1/n law); NRC itself gets 0.29
     (V) / 0.37 (A) here, close to the current common.theta_report (0.285 / 0.346; the 0.445 / 0.483 quoted
     earlier came from an older noise_var). Computed on the UNWINSORISED candidates: the winsor clip removes
     short-speech variance that the extrapolated kappa * E[1/n] still counts as noise, so the submitted (clipped)
     columns get meaningless shares (vneg 0.23 -> 0.02, negflip_wres 0.04 -> -0.66): do not rank submitted
     columns with it. theta-ratio for level estimators (robust, median, negflip) with the
     cross-covariance version of the same decomposition - meaningful only IF y follows the latent lexical level;
  3. scenario matrix (test): for each hypothesis H, y = L_H + independent noise with corr(NRC, y) = rho (0.35 V,
     0.18 A; p scales linearly with rho); L_H = z(NRC) + 0.5 z(h) unless stated ('=h': y follows h alone,
     'w1': weight 1, 'neg x2': L = E[d+] - 2 E[d-], 'half/full flip': NRC + 0.5/1 x negation correction).
     Cell = implied partial correlation p of the residualised candidate; p grows roughly linearly with the
     weight of the hypothesised component. The 'null' world (L = NRC) gives p = 0 for every candidate.
"""
import time

import numpy as np
import pandas as pd

from .common import CACHE, SOURCES, corr, incremental, load, nrc, theta_report

NEEDS_TEXT = False

_BASE = {
    # valence
    ("robust", "V"): "trimean-like level (q10 + 2 median + q90)/4: the target follows the lexical level, the mean "
                     "is polluted by outlier words (sign flips if the target reacts MORE to salient words)",
    ("vabs", "V"): "valence intensity mean|v-.5| = E[d+]+E[d-]; with NRC it spans the positive and negative masses: "
                   "tests a positive/negative asymmetry (negativity bias => negative partial)",
    ("polarity", "V"): "graded share of clearly valenced hits (step score -1..1 at .3/.4/.6/.7): salient words only",
    ("balance", "V"): "undiluted direction (NRC-.5)/(mean|v-.5|+.02): the target ignores the neutral hits",
    ("negbias", "V"): "polarity where strongly negative hits weigh double (superseded by vabs, exact masses)",
    ("negflip", "V"): "NRC mean with the hits inside a negation scope flipped around .5 (a text model reads 'not good')",
    ("dominance", "V"): "NRC dominance mean: a second lexicon read of the same words (V-D corr ~.5 per word)",
    ("arousedval", "V"): "valence balance of the high-arousal hits (pos&aroused share - neg&aroused share)",
    ("crossA", "V"): "cross-dimension: raw NRC arousal mean as a valence candidate",
    # arousal
    ("vneg", "A"): "negative valence mass E[max(0,.5-v)] (exact): conflict / negative content raises the target "
                   "arousal; orthogonal to NRC arousal (corr -0.02)",
    ("vabs", "A"): "valence intensity mean|v-.5| (circumplex V-shape: aroused text is far from valence-neutral)",
    ("crossV", "A"): "cross-dimension: raw NRC valence mean as an arousal candidate (linear V-A link)",
    ("robust", "A"): "trimean-like arousal level (q10 + 2 median + q90)/4",
    ("polarity", "A"): "share of high-arousal hits minus share of calm hits (salient words only)",
    ("intensity", "A"): "composite of mean|v-.5| and extreme-valence shares (superseded by vabs)",
    ("negativity", "A"): "composite of v<.4 share and negative-aroused share (superseded by vneg)",
    ("magnitude", "A"): "provided ctx emotional magnitude (VA distance from neutral; mixes calm words in)",
    ("exclaim", "A"): "arousal of the hits right before an exclamation mark, minus .5 (0 without '!')",
    ("dominance", "A"): "NRC dominance mean as an arousal candidate",
}
DESCRIPTIONS = {}
for (_k, _d), _v in _BASE.items():
    DESCRIPTIONS.setdefault(_k, "")
    DESCRIPTIONS[_k] += f"[{_d}] {_v} "
    DESCRIPTIONS.setdefault(f"{_k}_res", "")
    DESCRIPTIONS[f"{_k}_res"] += f"[{_d}] residual of '{_k}' on the own-dim NRC mean (train fit) "
    DESCRIPTIONS.setdefault(f"{_k}_wres", "")
    DESCRIPTIONS[f"{_k}_wres"] += (f"[{_d}] residual of '{_k}' on the own-dim NRC mean + parliament intercepts "
                                   f"(train fit): within-parliament new information only ")

EDGES = np.array([1, 2, 3, 4, 5, 6, 8, 11, 15, 21, 31, 46, 71, 111, 171, 10 ** 9])
MIN_FIT_N = 6
RHO = {"V": 0.35, "A": 0.18}        # mid-range corr(NRC, y) from #1/#2 (JOURNAL 4.8); p scales linearly with it


# ------------------------------------------------------------------ candidates (row-wise, unscaled)
def _c(df, col):
    return df[col].to_numpy(float)


def raw_candidates(df: pd.DataFrame) -> dict:
    """{(name, dim): vector}: pure row-wise functions of the provided columns."""
    o = {}
    vm, va = _c(df, "nrc_V_mean") - 0.5, _c(df, "nrc_V_mean_abs_neutral")
    fa, fb = _c(df, "nrc_V_fraction_above_060"), _c(df, "nrc_V_fraction_below_040")
    ep, en = _c(df, "ctx_extreme_positive_fraction"), _c(df, "ctx_extreme_negative_fraction")
    neg_ha = _c(df, "ctx_negative_high_arousal_fraction")
    for d in ("V", "A"):
        o[("robust", d)] = (_c(df, f"nrc_{d}_q10") + 2 * _c(df, f"nrc_{d}_median") + _c(df, f"nrc_{d}_q90")) / 4
        o[("dominance", d)] = _c(df, "nrc_D_mean")
        o[("vabs", d)] = va
    o[("polarity", "V")] = 0.5 * (fa - fb) + 0.5 * (ep - en)
    o[("balance", "V")] = vm / (va + 0.02)
    o[("negbias", "V")] = 0.5 * (fa - 2 * fb) + 0.5 * (ep - 2 * en)
    frac, vneg_scope = _c(df, "ctx_negation_scope_hit_fraction"), _c(df, "ctx_negation_scope_valence_mean")
    o[("negflip", "V")] = _c(df, "nrc_V_mean") + frac * (1 - 2 * vneg_scope)
    o[("arousedval", "V")] = _c(df, "ctx_positive_high_arousal_fraction") - neg_ha
    o[("crossA", "V")] = _c(df, "nrc_A_mean")
    o[("vneg", "A")] = (va - vm) / 2
    o[("crossV", "A")] = _c(df, "nrc_V_mean")
    o[("polarity", "A")] = _c(df, "nrc_A_fraction_above_060") - _c(df, "nrc_A_fraction_below_040")
    o[("intensity", "A")] = 0.5 * va / 0.05 + 0.5 * (ep + en) / 0.15
    o[("negativity", "A")] = 0.5 * fb / 0.12 + 0.5 * neg_ha / 0.057
    o[("magnitude", "A")] = _c(df, "ctx_lexical_emotional_magnitude_mean")
    o[("exclaim", "A")] = _c(df, "ctx_before_exclamation_arousal_mean") - 0.5
    return o


WINSOR = 0.005                      # each output column is clipped to its train [0.5%, 99.5%] quantiles


def _columns(df: pd.DataFrame, st: dict) -> dict:
    cols = {}
    src = df["source"].astype(str).to_numpy()
    for (name, d), c in raw_candidates(df).items():
        a, b = st["res"][(name, d)]
        cols[f"{name}__{d}"] = c
        cols[f"{name}_res__{d}"] = c - (a + b * nrc(df, d))
        icpt, bw = st["wres"][(name, d)]
        cols[f"{name}_wres__{d}"] = c - (np.array([icpt.get(s, np.nan) for s in src]) + bw * nrc(df, d))
    return cols


def fit(train: pd.DataFrame) -> dict:
    """On the train sample:
    res   global OLS of each candidate on the own-dim NRC mean ('_res' versions);
    wres  same with one intercept per parliament, common slope ('_wres': within-parliament new information only,
          so a slot does not mix the lexical hypothesis with between-parliament offsets of y that NRC misses);
    winsor [0.5%, 99.5%] quantiles of every output column. Single-hit speeches give heavy tails (max |z| up to 30)
          that the [-1, 1] clip of the submission scale would otherwise cut (2 228 test rows for vneg at s3)."""
    st = {"res": {}, "wres": {}}
    src = train["source"].astype(str)
    for (name, d), c in raw_candidates(train).items():
        x = nrc(train, d)
        b = float(np.cov(c, x, bias=True)[0, 1] / x.var())
        st["res"][(name, d)] = (float(c.mean() - b * x.mean()), b)
        cw = c - pd.Series(c).groupby(src.to_numpy()).transform("mean").to_numpy()
        xw = x - pd.Series(x).groupby(src.to_numpy()).transform("mean").to_numpy()
        bw = float((cw * xw).mean() / (xw ** 2).mean())
        icpt = {s: float(c[(src == s).to_numpy()].mean() - bw * x[(src == s).to_numpy()].mean()) for s in SOURCES}
        st["wres"][(name, d)] = (icpt, bw)
    st["winsor"] = {k: tuple(np.quantile(v, [WINSOR, 1 - WINSOR])) for k, v in _columns(train, st).items()}
    return st


def transform(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Row-wise: candidate (or its residual on the own-dim NRC), clipped to frozen train quantiles."""
    cols = {k: np.clip(v, *state["winsor"][k]) for k, v in _columns(df, state).items()}
    return pd.DataFrame(cols, index=df.index)


# ------------------------------------------------------------------ label-free diagnostics
class BinDecomp:
    """Moments by parliament x n_hits bin, for Var(c|n) = tau^2 + kappa/n (and the cross-covariance analogue)."""

    def __init__(self, df: pd.DataFrame):
        n = df["n_hits"].to_numpy(float)
        self.ok = n >= 1
        src = pd.Categorical(df["source"].astype(str), categories=SOURCES).codes
        nb = len(EDGES) - 1
        b = np.clip(np.digitize(n, EDGES) - 1, 0, nb - 1)
        self.g = (src * nb + b)[self.ok]
        self.G = 4 * nb
        inv = 1 / np.maximum(n, 1)
        self.cnt = np.bincount(self.g, minlength=self.G).astype(float)
        self.inv_mean = np.bincount(self.g, inv[self.ok], minlength=self.G) / np.maximum(self.cnt, 1)
        self.edge, self.src_of = np.tile(EDGES[:-1], 4), np.repeat(np.arange(4), nb)
        self.inv_sum = np.array([inv[self.ok & (src == s)].sum() for s in range(4)])
        self.N = self.ok.sum()

    def noise(self, c, x=None) -> float:
        """Mean over speeches with a hit of kappa_s / n (kappa_s: WLS per parliament on bins n >= MIN_FIT_N)."""
        c = np.asarray(c, float)[self.ok]
        x = c if x is None else np.asarray(x, float)[self.ok]
        cnt = np.maximum(self.cnt, 1)
        mc, mx = (np.bincount(self.g, v, minlength=self.G) / cnt for v in (c, x))
        v = np.bincount(self.g, c * x, minlength=self.G) / cnt - mc * mx
        tot = 0.0
        for s in range(4):
            m = (self.src_of == s) & (self.edge >= MIN_FIT_N) & (self.cnt >= 200)
            w = np.sqrt(self.cnt[m])
            A = np.column_stack([np.ones(m.sum()), self.inv_mean[m]]) * w[:, None]
            tot += np.linalg.lstsq(A, v[m] * w, rcond=None)[0][1] * self.inv_sum[s]
        return float(tot / self.N)

    def signal_share(self, c) -> float:
        return 1 - self.noise(c) / np.asarray(c, float)[self.ok].var()

    def theta_corr(self, c, x) -> float:
        """corr(c, theta_x), theta_x = latent (n -> infinity) level of x."""
        cc, xx = np.asarray(c, float)[self.ok], np.asarray(x, float)[self.ok]
        cov_ct = np.cov(cc, xx, bias=True)[0, 1] - self.noise(c, x)
        return float(cov_ct / np.sqrt(cc.var() * (xx.var() - self.noise(x))))


def _resid(c, x):
    b = np.cov(c, x, bias=True)[0, 1] / x.var()
    return c - c.mean() - b * (x - x.mean())


def screen_table(df: pd.DataFrame, cands: dict) -> pd.DataFrame:
    """Test-set screen: corr with raw NRC, new info vs own-dim NRC, where the new part lives."""
    xv, xa = nrc(df, "V"), nrc(df, "A")
    n = df["n_hits"].to_numpy(float)
    rows = []
    for (name, d), c in cands.items():
        x = xv if d == "V" else xa
        r = _resid(c, x)
        rows.append({"cand": name, "dim": d, "corr_nrc_V": corr(c, xv), "corr_nrc_A": corr(c, xa),
                     "corr_own_n>=30": corr(c[n >= 30], x[n >= 30]),
                     "new_info_share": incremental(c, [x])["new_info_share"],
                     "resid_share_n<=3": float((r[n <= 3] ** 2).sum() / (r ** 2).sum())})
    return pd.DataFrame(rows)


def reliability_table(df: pd.DataFrame, cands: dict) -> pd.DataFrame:
    """train_s: signal share of c and of its residual on NRC; theta-ratio for the level estimators."""
    bd = BinDecomp(df)
    level = {"robust", "median", "negflip", "nrc_mean"}
    rows = []
    for (name, d), c in cands.items():
        x = nrc(df, d)
        row = {"cand": name, "dim": d, "signal_share": bd.signal_share(c),
               "resid_signal_share": bd.signal_share(_resid(c, x))}
        if name in level:
            row["theta_ratio_binreg"] = bd.theta_corr(c, x) / bd.theta_corr(x, x)
        rows.append(row)
    return pd.DataFrame(rows)


def _z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def scenarios(df: pd.DataFrame) -> dict:
    """{dim: {name: L}}: lexical part of the target under each hypothesis (see module docstring)."""
    o = raw_candidates(df)
    vm, va = nrc(df, "V") - 0.5, o[("vabs", "V")]
    pos, neg = (va + vm) / 2, (va - vm) / 2
    zv, za = _z(nrc(df, "V")), _z(nrc(df, "A"))
    flip = o[("negflip", "V")] - nrc(df, "V")
    return {
        "V": {"robust": zv + 0.5 * _z(df["nrc_V_median"]), "=median": _z(df["nrc_V_median"]),
              "salience": zv + 0.5 * _z(o[("polarity", "V")]), "=polarity": _z(o[("polarity", "V")]),
              "neg x2": pos - 2 * neg, "pos x2": 2 * pos - neg,
              "half flip": nrc(df, "V") + 0.5 * flip, "full flip": o[("negflip", "V")],
              "dominance": zv + 0.5 * _z(o[("dominance", "V")]), "arousal(+)": zv + 0.5 * za},
        "A": {"robust": za + 0.5 * _z(df["nrc_A_median"]), "=median": _z(df["nrc_A_median"]),
              "negativity": za + 0.5 * _z(neg), "negativity w1": za + _z(neg),
              "intensity": za + 0.5 * _z(va), "intensity w1": za + _z(va), "valence(-)": za - 0.5 * zv,
              "salience": za + 0.5 * _z(o[("polarity", "A")]), "exclaim": za + 0.5 * _z(o[("exclaim", "A")]),
              "dominance": za + 0.5 * _z(o[("dominance", "A")])},
    }


def scenario_matrix(df: pd.DataFrame, cands: dict, dim: str) -> pd.DataFrame:
    """Implied partial correlation p = corr(resid(c | NRC), y) under each hypothesis, y = L + independent noise
    calibrated so that corr(NRC, y) = RHO[dim]. Last columns: the largest |p| and where it is reached."""
    x = nrc(df, dim)
    sc = scenarios(df)[dim]
    rows = {}
    for (name, d), c in cands.items():
        if d != dim:
            continue
        r = _resid(c, x)
        rows[name] = {h: corr(r, L) * RHO[dim] / corr(L, x) for h, L in sc.items()}
    out = pd.DataFrame(rows).T
    out["max|p|"] = out.abs().max(axis=1)
    out["at"] = out.drop(columns="max|p|").abs().idxmax(axis=1)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    t0 = time.time()
    allc = pd.read_parquet(CACHE / "test.parquet").columns
    need = ["id", "source", "n_hits"] + [c for c in allc if c.startswith(("nrc_", "ctx_"))]
    tr, te = load("train_s", columns=need), load("test", columns=need)
    st = fit(tr)
    o = transform(te, st)
    keys = list(raw_candidates(te.head(5)).keys())
    sub_raw = {k: o[f"{k[0]}__{k[1]}"].to_numpy(float) for k in keys}         # submitted (winsorised) vectors
    sub_res = {k: o[f"{k[0]}_res__{k[1]}"].to_numpy(float) for k in keys}
    sub_wres = {k: o[f"{k[0]}_wres__{k[1]}"].to_numpy(float) for k in keys}

    print(f"[{time.time() - t0:.0f}s] 1. TEST screen (submitted = winsorised candidates; '_res' versions have "
          f"corr ~0 with own NRC and the same new information)")
    print(screen_table(te, sub_raw).round(3).to_string(index=False))

    print(f"\n[{time.time() - t0:.0f}s] 2. TRAIN_S reliability (bins n>={MIN_FIT_N}; see docstring caveats)")
    cands_tr = raw_candidates(tr)
    for d in ("V", "A"):
        cands_tr[("nrc_mean", d)] = nrc(tr, d)
        cands_tr[("median", d)] = tr[f"nrc_{d}_median"].to_numpy(float)
    print(reliability_table(tr, cands_tr).round(3).to_string(index=False))
    # negflip = (sum_out v + sum_in (1 - v)) / n: its sampling covariance with the NRC mean is s * (1 - 2 frac),
    # not s, so its own_weight is 1 - 2 frac per row (own_weight=1 overstates cov(c, e) and understates the ratio).
    w_nf = 1 - 2 * tr["ctx_negation_scope_hit_fraction"].to_numpy(float)
    for d in ("V", "A"):
        rep = theta_report(raw_candidates(tr)[("negflip", "V")], tr, "V", w_nf) if d == "V" else None
        base = theta_report(nrc(tr, d), tr, d, 1.0)
        print(f"theta_report {d}: NRC corr_theta {base['corr_theta']:.3f} (reliability {base['reliability_nrc']:.3f})"
              + (f"; negflip (own_weight=1-2 frac) ratio_vs_nrc {rep['ratio_vs_nrc']:.3f}" if rep else ""))

    print(f"\n[{time.time() - t0:.0f}s] 3. SCENARIO matrix on test: implied partial corr p of each RESIDUALISED "
          f"candidate (rows) if y's lexical part follows hypothesis (cols); rho = {RHO}")
    for d in ("V", "A"):
        sm = scenario_matrix(te, sub_res, d)
        print(f"\n[{d}]")
        print(sm.round(3).sort_values("max|p|", ascending=False).to_string())
        smw = scenario_matrix(te, sub_wres, d)
        print(f"[{d}] same for the within-parliament '_wres' versions (max|p| and where):")
        print(smw[["max|p|", "at"]].T.to_string())
    print("\nshortlisted SUBMITTED columns (winsorised) on test: fingerprint (mean, std, first 3 rows), corr with "
          "raw NRC (residuals are fitted on train: not exactly 0 on test, which has more 1-2 hit French speeches), "
          "corr with the unwinsorised version, rows clipped by the [-1, 1] bound at the s3 scale (+ / - sign)")
    from .common import SCALE3
    for c in ("crossA_wres__V", "crossA__V", "negflip_res__V", "negflip_wres__V", "robust_res__V", "robust_wres__V",
              "vabs_res__V", "dominance_res__V", "vneg_wres__A", "vneg__A", "vabs_wres__A", "vabs__A", "crossV__A",
              "exclaim__A", "robust_res__A"):
        d, v = c[-1], o[c].to_numpy(float)
        m, s = SCALE3[d]
        z = (v - v.mean()) / v.std()
        clip = [int((np.abs(m + sg * s * z) > 1).sum()) for sg in (1, -1)]
        unw = _columns(te, st)[c]
        src = te["source"].to_numpy()
        prof = " ".join(f"{z[src == q].mean():+.2f}" for q in SOURCES)
        print(f"  {c:17s} parl_z [{prof}] mean {v.mean():+.5f} std {v.std():.5f} head {np.round(v[:3], 5)}  corr_nrc_V "
              f"{corr(v, nrc(te, 'V')):+.3f} corr_nrc_A {corr(v, nrc(te, 'A')):+.3f}  corr_unwinsorised "
              f"{corr(v, unw):.3f}  clipped@s3 {clip[0]}/{clip[1]}")
    print(f"done in {time.time() - t0:.0f}s")
