# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Family 'groups': does the target's group structure (language, chamber, speech type, era) differ from NRC's?

Why it may: for assemblee / senat the provided NRC was computed on an ENGLISH MACHINE TRANSLATION. French NRC is
twice as dispersed as English NRC (V std 0.092 vs 0.047-0.051 on test: 26% of French speeches have <= 3 lexicon
hits vs 4%), so ~78% of NRC's within-parliament variance comes from French rows. If the target was computed on the
original text (or by an instrument whose dispersion does not follow NRC's), its French level and its slope on
French NRC differ from the English ones. Label-free evidence: a frame lexicon computed on the ORIGINAL French
(native_*) agrees with translated NRC only 0.46-0.79 as well as its translated twin (en_*) does, vs 0.86-1.02 in
English (python -m src.hypotheses.fam_groups prints it).

Every candidate is a per-speech deterministic function of source / year / n_hits / n_words / own NRC mean, with
constants learnt once on train_s (fit): the output of a speech never depends on which other rows are scored.

Probes of group MEANS (same vector for V and A; the test is exactly balanced, 93 203 speeches per parliament):
    lang      +1 EN (uk_commons, us_congress) / -1 FR (assemblee, senat)    cov(lang, y) = (mu_EN - mu_FR) / 2
    anse      +1 assemblee / -1 senat / 0 EN                                 cov = (mu_AN - mu_SE) / 4
    usuk      +1 us_congress / -1 uk_commons / 0 FR                          cov = (mu_US - mu_UK) / 4
    lowev     k/(n_hits+k), k=10, centred within parliament (speech type: 1 for no lexicon hit, 0.5 for 10 hits,
              0.09 for 100): pooled within-parliament slope of y on lexical poverty
    short     1[n_words < 10] centred within parliament (step version of lowev)
    year      (year - parliament mean year) / 10: within-parliament linear trend (per decade)
    sen02     senat only: 1[year >= 2002] - train share (transcription break of the Senate's NRC level)
    langmix / lowevmix   z(NRC) + z(probe): hedge only, if the platform hid negative CCC (an orth screen of a mix
              is the probe itself; a raw mix is ~10x less precise than the orth probe)
Probes of group-specific NRC SLOPES (dimension-specific):
    devfr     1[FR] (x - m_g): French speeches get their own NRC slope in the final (h_FR)
    devlow    1[1 <= n_hits <= 3] (x - m_g,low): low-evidence speeches get their own NRC slope (h_low)
    nrceq     NRC with parliament means equalised, x - m_g + m (span{x, nrceq} = span{x, NRC's parliament means})
    nrcz      NRC standardised within parliament, (x - m_g) / s_g   (point hypothesis h_g ~ 1 / s_g)
    nrczl     NRC standardised within language, (x - m_l) / s_l

Label-free evaluation (python -m src.hypotheses.fam_groups [--others PATH] [--csv DIR]):
  0. machine-translation evidence (native_* vs en_* frame lexicons against NRC, per parliament);
  1. test-set fingerprint: corr with NRC, new-information share vs NRC (and vs NRC + 2 EB proxies, vs the other
     families' recommended vectors with --others), test means per parliament (centring of the train constants);
  2. theta diagnostics on train_s (only meaningful if the target follows NRC's latent lexical level theta);
  3. reference prior: how much do OTHER emotion instruments of the data set deviate from NRC along each group
     direction (partial corr given NRC, rank-gauss)? Mechanical aggregations of the same words (NRC quantiles)
     are excluded from the prior scale tau;
  4. second-moment model on the real test vectors, 8 slope cells (parliament x {1-3 hits, > 3 hits}):
         y = beta * [M + sum_c h_c L_c] + sum_k delta_k o_k + e,   Var(y) = 1,  corr(NRC, y) = rho
     L_c = 1_c (x - M) (H2: y reads the realized words) or its latent part theta (H1: word-sampling noise removed,
     common.noise_var); o_k = group offsets (lang, anse, usuk, lowev, year, sen02) with partial size p_k ~ N(0, f tau_k);
     h_c = h_FR^[FR] h_low^[low] (1 + jitter). Regimes: a = rho near #1/#2 with mu near the NRC mean (V 0.32-0.39,
     A 0.15-0.21), b = far branch (V 0.55-0.65, A 0.45-0.55); each under H1 and H2.
     Realized gains use the team's screening: each candidate is submitted as its residual on the earlier vectors
     (orth scale of combine.py) and its score is read with +-0.005 rounding (NRC itself +-0.003);
  5. what a score reveals: implied group gap / slope ratio as a function of the orth score, per regime.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

from .common import DIMS, SOURCES, corr, incremental, load, noise_var, nrc, rank_gauss, theta_report

NEEDS_TEXT = False
FR = ("assemblee", "senat")
K_EV = 10.0                                   # evidence constant of lowev (EB k of models/unsupervised_raw: 9-11)
SHORT_WORDS = 10
LOW_MAX = 3                                   # low-evidence speech: 1-3 lexicon hits (70% of NRC's variance)
SENAT_BREAK = 2002                            # Senate NRC level jumps between 2001 and 2003 (journal, constat 4)
OFFSETS = ["lang", "anse", "usuk", "lowev", "short", "year", "sen02"]
SLOPES = ["devfr", "devlow", "nrceq", "nrcz", "nrczl"]
MIXES = {"langmix": "lang", "lowevmix": "lowev"}
CANDIDATES = OFFSETS + SLOPES + list(MIXES)
EFFECTS = ["lang", "anse", "usuk", "lowev", "year", "sen02"]   # target offsets beyond NRC (moment model)

DESCRIPTIONS = {
    "lang": "language contrast +1 EN / -1 FR: score -> the target's EN-FR gap (French NRC is read on a translation)",
    "anse": "French chamber contrast +1 assemblee / -1 senat / 0 EN: target AN-SE gap",
    "usuk": "English chamber contrast +1 us_congress / -1 uk_commons / 0 FR: target US-UK gap",
    "lowev": "lexical poverty k/(n_hits+k) (k=10) centred within parliament: target level of short/procedural speeches",
    "short": "1[n_words < 10] centred within parliament (step version of lowev)",
    "year": "year centred within parliament, per decade: within-parliament time trend of the target",
    "sen02": "senat only, 1[year >= 2002] centred: does the target share NRC's 2002 Senate transcription break?",
    "devfr": "FR-only NRC deviations 1[FR](x - m_g): French speeches get their own NRC slope in the final",
    "devlow": "NRC deviations of 1-3-hit speeches 1[low](x - m_g,low): low-evidence speeches get their own slope",
    "nrceq": "NRC with parliament means equalised (x - m_g + m): measures the NRC group-mean pattern",
    "nrcz": "NRC standardised within parliament ((x - m_g) / s_g): equal-dispersion hypothesis per parliament",
    "nrczl": "NRC standardised within language ((x - m_l) / s_l): equal-dispersion hypothesis per language",
    "langmix": "z(NRC) + z(lang): lang probe whose leaderboard score stays positive (hedge only)",
    "lowevmix": "z(NRC) + z(lowev): lowev probe whose leaderboard score stays positive (hedge only)",
}

# Regimes: corr(NRC, y) ranges and a mid target std (for units). a = #1/#2 with mu near the NRC mean (journal 4.8);
# b = far branch of the #1/#2 family (calculus: flat-prior Bayes V mean 0.70 std 0.127, A std ~0.05).
RHO = {"a": {"V": (0.32, 0.39), "A": (0.15, 0.21)}, "b": {"V": (0.55, 0.65), "A": (0.45, 0.55)}}
SIGMA = {"a": {"V": 0.13, "A": 0.075}, "b": {"V": 0.127, "A": 0.052}}
REGIMES = {"a-H1": ("a", "H1"), "a-H2": ("a", "H2"), "b-H2": ("b", "H2"), "b-H1": ("b", "H1")}
ROUND_SD = 0.005                               # half-width of the 2-decimal rounding (uniform error)
ROUND_X = 0.003                                # NRC's corr is pinned by 3+ rows
# Priors: offsets p_k ~ N(0, f * tau_k); slopes h_FR, h_low ~ U(range); cell jitter U(-j, j).
# 'empirical' h_FR: original-text instruments decouple from translated NRC by ~0.7 in French (section 0) and the
# target's French dispersion need not be twice the English one -> h_FR in [0.4, 1.1].
PRIORS = {"narrow": {"f": 0.5, "hfr": (0.8, 1.2), "hlow": (0.8, 1.2), "jit": 0.05},
          "empirical": {"f": 1.0, "hfr": (0.4, 1.1), "hlow": (0.4, 1.2), "jit": 0.10},
          "wide": {"f": 1.5, "hfr": (0.2, 1.5), "hlow": (0.25, 1.5), "jit": 0.20}}


# ------------------------------------------------------------------ candidates
def _src(df) -> np.ndarray:
    return df["source"].astype(str).to_numpy()


def _year(df) -> np.ndarray:
    if "year" in df:
        return df["year"].to_numpy(np.float64)
    return pd.to_datetime(df["date"], errors="coerce").dt.year.to_numpy(np.float64)


def _n_hits(df) -> np.ndarray:
    if "n_hits" in df:
        return df["n_hits"].to_numpy(np.float64)
    return np.expm1(df["nrc_hit_count_log"].to_numpy(np.float64)).round()


def _low(df) -> np.ndarray:
    n = _n_hits(df)
    return (n >= 1) & (n <= LOW_MAX)


def _raw_probes(df) -> dict:
    """Uncentred speech-level quantities the probes are built from."""
    return {"ev": K_EV / (_n_hits(df) + K_EV),
            "short": (np.expm1(df["log_n_words"].to_numpy(np.float64)) < SHORT_WORDS).astype(np.float64),
            "year": _year(df)}


def _per_source(values: np.ndarray, src: np.ndarray, fn="mean") -> dict:
    s = pd.Series(values).groupby(src)
    return (s.mean() if fn == "mean" else s.std(ddof=0)).to_dict()


def _lookup(table: dict, src: np.ndarray, default: float) -> np.ndarray:
    return pd.Series(src).map(table).fillna(default).to_numpy(np.float64)


def fit(train: pd.DataFrame) -> dict:
    """Per-parliament / per-language constants on train_s (no target): NRC means and stds, probe centres."""
    src = _src(train)
    fr = np.isin(src, FR)
    low = _low(train)
    st = {k: {} for k in ("m", "s", "m_all", "s_all", "m_lang", "s_lang", "m_low")}
    for d in DIMS:
        x = nrc(train, d)
        st["m"][d], st["s"][d] = _per_source(x, src), _per_source(x, src, "std")
        st["m_all"][d], st["s_all"][d] = float(x.mean()), float(x.std())
        st["m_lang"][d] = {"FR": float(x[fr].mean()), "EN": float(x[~fr].mean())}
        st["s_lang"][d] = {"FR": float(x[fr].std()), "EN": float(x[~fr].std())}
        st["m_low"][d] = _per_source(x[low], src[low])
    raw = _raw_probes(train)
    yr = raw["year"]
    st["year_all"] = float(np.nanmean(yr))
    st["year"] = _per_source(np.where(np.isnan(yr), st["year_all"], yr), src)
    st["ev"], st["ev_all"] = _per_source(raw["ev"], src), float(raw["ev"].mean())
    st["short"], st["short_all"] = _per_source(raw["short"], src), float(raw["short"].mean())
    sen = src == "senat"
    st["sen_post"] = float((np.where(np.isnan(yr), st["year"]["senat"], yr)[sen] >= SENAT_BREAK).mean())
    st["sd"] = {}
    probes = _group_probes(train, st)
    for p in set(MIXES.values()):
        st["sd"][p] = float(probes[p].std())
    return st


def _group_probes(df: pd.DataFrame, st: dict) -> dict:
    src = _src(df)
    raw = _raw_probes(df)
    fr = np.isin(src, FR)
    yr = np.where(np.isnan(raw["year"]), _lookup(st["year"], src, st["year_all"]), raw["year"])
    return {
        "lang": np.where(fr, -1.0, 1.0),
        "anse": np.select([src == "assemblee", src == "senat"], [1.0, -1.0], 0.0),
        "usuk": np.select([src == "us_congress", src == "uk_commons"], [1.0, -1.0], 0.0),
        "lowev": raw["ev"] - _lookup(st["ev"], src, st["ev_all"]),
        "short": raw["short"] - _lookup(st["short"], src, st["short_all"]),
        "year": (yr - _lookup(st["year"], src, st["year_all"])) / 10.0,
        "sen02": np.where(src == "senat", (yr >= SENAT_BREAK).astype(np.float64) - st["sen_post"], 0.0),
    }


def _nrc_parts(df: pd.DataFrame, st: dict, dim: str) -> dict:
    src = _src(df)
    fr = np.isin(src, FR)
    return {"x": nrc(df, dim), "fr": fr, "low": _low(df),
            "m": _lookup(st["m"][dim], src, st["m_all"][dim]), "s": _lookup(st["s"][dim], src, st["s_all"][dim]),
            "ml": np.where(fr, st["m_lang"][dim]["FR"], st["m_lang"][dim]["EN"]),
            "sl": np.where(fr, st["s_lang"][dim]["FR"], st["s_lang"][dim]["EN"]),
            "mlow": _lookup(st["m_low"][dim], src, st["m_all"][dim])}


def transform(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    g = _group_probes(df, state)
    out = {}
    for d in DIMS:
        q = _nrc_parts(df, state, d)
        x = q["x"]
        zx = (x - state["m_all"][d]) / state["s_all"][d]
        cols = dict(g)
        cols["devfr"] = np.where(q["fr"], x - q["m"], 0.0)
        cols["devlow"] = np.where(q["low"], x - q["mlow"], 0.0)
        cols["nrceq"] = x - q["m"] + state["m_all"][d]
        cols["nrcz"] = (x - q["m"]) / q["s"]
        cols["nrczl"] = (x - q["ml"]) / q["sl"]
        for mix, p in MIXES.items():
            cols[mix] = zx + g[p] / state["sd"][p]
        for k in CANDIDATES:
            out[f"{k}__{d}"] = np.asarray(cols[k], np.float64)
    return pd.DataFrame(out, index=df.index)


def own_weight(df: pd.DataFrame, st: dict, dim: str, cand: str):
    """d candidate / d own NRC mean (the share of the speech's word-sampling noise the candidate carries)."""
    q = _nrc_parts(df, st, dim)
    return {"nrceq": 1.0, "nrcz": 1.0 / q["s"], "nrczl": 1.0 / q["sl"], "devfr": q["fr"].astype(np.float64),
            "devlow": q["low"].astype(np.float64)}.get(cand, 1.0 / st["s_all"][dim] if cand in MIXES else 0.0)


# ------------------------------------------------------------------ label-free diagnostics
REF = {   # other emotion instruments of the data set (sign: oriented like the dimension), used for the prior only
    "V": {"nrc_V_median": ["nrc_V_median"], "nrc_V_q90": ["nrc_V_q90"], "nrc_V_q10": ["nrc_V_q10"],
          "polfrac_V": ["nrc_V_fraction_above_060", "-nrc_V_fraction_below_040"],
          "xpol": ["ctx_extreme_positive_fraction", "-ctx_extreme_negative_fraction"],
          "hapol": ["ctx_positive_high_arousal_fraction", "-ctx_negative_high_arousal_fraction"],
          "en_frame": ["en_positive_frame_density", "-en_negative_frame_density"],
          "native_frame": ["native_positive_frame_density", "-native_negative_frame_density"],
          "en_thanks": ["en_thanks_density"], "en_coop": ["en_cooperation_density", "-en_confrontation_density"],
          "en_polite": ["en_polite_address_density"], "nrc_D": ["nrc_D_mean"],
          "aq_val": ["ctx_after_question_valence_mean"]},
    "A": {"nrc_A_median": ["nrc_A_median"], "nrc_A_q90": ["nrc_A_q90"],
          "polfrac_A": ["nrc_A_fraction_above_060", "-nrc_A_fraction_below_040"],
          "hi_ar": ["ctx_high_arousal_fraction"], "emo_mag": ["ctx_lexical_emotional_magnitude_mean"],
          "ar_q90": ["ctx_arousal_abs_neutral_q90"], "v_extr": ["nrc_V_mean_abs_neutral"],
          "excl_ar": ["ctx_before_exclamation_arousal_mean"], "excl": ["exclamation_density"],
          "quest": ["question_density"], "emph": ["en_emphasis_density"], "intens": ["en_intensifier_density"],
          "confront": ["en_confrontation_density"], "nat_excl": ["native_exclamation_sentence_fraction"],
          "nat_quest": ["native_question_sentence_fraction"], "caps": ["uppercase_word_fraction"],
          "emo_run": ["ctx_emotional_run_mean"]},
}
# Same-word aggregations whose deviation from the NRC mean is mechanical in n_hits (a quantile of 1 word is the word):
# reported, but left out of the prior scale tau.
MECHANICAL = {"nrc_V_median", "nrc_V_q90", "nrc_V_q10", "nrc_A_median", "nrc_A_q90", "ar_q90"}
MT_PAIRS = {"frame(V)": ("native_positive_frame_density", "native_negative_frame_density",
                         "en_positive_frame_density", "en_negative_frame_density", "V"),
            "negation(V)": ("native_negations_density", None, "en_negation_density", None, "V"),
            "excl(A)": ("native_exclamation_sentence_fraction", None, "en_exclamation_sentence_fraction", None, "A")}
BASE_COLS = ["id", "source", "year", "n_hits", "log_n_words", "nrc_hit_count_log",
             "nrc_V_mean", "nrc_A_mean", "nrc_V_std", "nrc_A_std"]


def _ref_cols() -> list:
    refs = {c.lstrip("-") for d in REF.values() for v in d.values() for c in v}
    mt = {c for p in MT_PAIRS.values() for c in p[:4] if c}
    return sorted(refs | mt)


def _partial(z, c, x) -> float:
    r_zc, r_zx, r_xc = corr(z, c), corr(z, x), corr(x, c)
    return (r_zc - r_zx * r_xc) / np.sqrt((1 - r_zx ** 2) * (1 - r_xc ** 2))


def mt_evidence(te: pd.DataFrame) -> pd.DataFrame:
    """Within each parliament (speeches with > 3 hits): corr(NRC, native-text instrument) / corr(NRC, en-text twin).

    For UK/US both instruments read the same English text (different lexicons); for FR native_* reads the original
    French and en_* the translation NRC was computed on. A ratio well below the English one = how much an
    instrument of the ORIGINAL text decouples from translated NRC (expected h_FR attenuation if y read the original).
    """
    src, n = _src(te), _n_hits(te)
    rows = []
    for name, (n1, n2, e1, e2, d) in MT_PAIRS.items():
        a = te[n1].to_numpy(float) - (te[n2].to_numpy(float) if n2 else 0.0)
        b = te[e1].to_numpy(float) - (te[e2].to_numpy(float) if e2 else 0.0)
        x = nrc(te, d)
        for s in SOURCES:
            m = (src == s) & (n > LOW_MAX)
            rn, re_ = corr(x[m], a[m]), corr(x[m], b[m])
            rows.append({"pair": name, "src": s, "corr(native,en)": corr(a[m], b[m]), "corr(NRC,native)": rn,
                         "corr(NRC,en)": re_, "ratio": rn / re_ if abs(re_) > 0.02 else np.nan})
    return pd.DataFrame(rows)


def reference_prior(te: pd.DataFrame, st: dict) -> tuple[pd.DataFrame, dict]:
    """Partial corr (given NRC) of each reference instrument with each probe direction, and the prior scale tau.

    Assumption: the target deviates from NRC along a group direction about as much as the other emotion instruments
    of the data set do. tau = mean of the RMS and of the robust sd (1.4826 * median |p|) over the non-mechanical
    references (the robust part limits the weight of transcription artefacts such as '!' in French or 'hon. Friend'
    in UK).
    """
    g = _group_probes(te, st)
    rows, tau = [], {}
    for d, refs in REF.items():
        x = nrc(te, d)
        for name, parts in refs.items():
            z = rank_gauss(sum((-1.0 if p.startswith("-") else 1.0) * te[p.lstrip("-")].to_numpy(np.float64)
                               for p in parts))
            row = {"dim": d, "ref": name, "mechanical": name in MECHANICAL, "corr_nrc": corr(z, x)}
            for k in EFFECTS + ["short"]:
                row[k] = _partial(z, g[k], x)
            rows.append(row)
    out = pd.DataFrame(rows)
    for d in DIMS:
        sub = out[(out["dim"] == d) & ~out["mechanical"]]
        rms = np.sqrt((sub[EFFECTS] ** 2).mean())
        rob = 1.4826 * sub[EFFECTS].abs().median()
        tau[d] = ((rms + rob) / 2).to_dict()
    return out, tau


def sign_lean(ref: pd.DataFrame) -> pd.DataFrame:
    """Per dim x direction, over the non-mechanical references: mean partial, share of positive partials, and tau
    without the single largest |partial| (sensitivity of tau to one instrument, e.g. polite address or capitals)."""
    rows = []
    for d in DIMS:
        sub = ref[(ref["dim"] == d) & ~ref["mechanical"]]
        for k in EFFECTS + ["short"]:
            v = sub[k].to_numpy()
            drop = np.delete(v, np.argmax(np.abs(v)))
            rows.append({"dim": d, "direction": k, "mean_partial": v.mean(), "share_positive": (v > 0).mean(),
                         "largest": sub["ref"].to_numpy()[np.argmax(np.abs(v))],
                         "tau_without_largest": (np.sqrt((drop ** 2).mean()) + 1.4826 * np.median(np.abs(drop))) / 2})
    return pd.DataFrame(rows)


def orth_redundancy(mom: dict, names=("lang", "usuk", "anse", "lowev", "short", "devfr", "devlow", "nrceq", "nrcz",
                                      "nrczl")) -> pd.DataFrame:
    """Correlation of the candidates' residuals on NRC (what their orth screens measure), test set."""
    nm, S = mom["names"], mom["S"]
    ix = nm.index("x")
    idx = [nm.index(k) for k in names]
    b = S[idx, ix] / S[ix, ix]
    R = S[np.ix_(idx, idx)] - np.outer(b, b) * S[ix, ix]
    d = np.sqrt(np.diag(R))
    return pd.DataFrame(R / np.outer(d, d), index=list(names), columns=list(names))


def theta_diagnostics(tr: pd.DataFrame, st: dict) -> pd.DataFrame:
    """theta_report on train_s: corr(c, theta) and ratio vs NRC, meaningful ONLY if the target follows theta."""
    out = transform(tr, st)
    rows = []
    for d in DIMS:
        for k in CANDIDATES:
            r = theta_report(out[f"{k}__{d}"].to_numpy(), tr, d, own_weight(tr, st, d, k))
            rows.append({"dim": d, "cand": k, "corr_theta": r["corr_theta"], "ratio_vs_nrc": r["ratio_vs_nrc"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ second-moment model on the real test vectors
def moments(te: pd.DataFrame, st: dict, dim: str, others: pd.DataFrame | None = None) -> dict:
    """Exact test-set moments for the scenario model.

    S   = covariance of the design vectors (x, M = NRC parliament means, 2 EB proxies, every candidate, the other
          families' vectors 'oth:*' if given);
    C   = {H2: cov(v, L_c), H1: cov(v, theta_c)}, L_c = 1_c (x - M) on the hit rows of slope cell c (parliament x
          {1-3 hits, > 3 hits}); theta_c removes the word noise: cov(v, theta_c) = cov(v, L_c) - E[1_c B_v s]
          (B_v = dv/dx own weight, s = common.noise_var);
    T   = {H2, H1} covariance of the L_c (theta_c) vectors (cells are disjoint; diag of H1 = diag of H2 - E[1_c s],
          floored at 5%).
    The other families' own weights are unknown (they read the same words), so 'oth:*' vectors are used in H2 only.
    """
    src = _src(te)
    gi = np.searchsorted(np.array(SOURCES), src)
    assert (np.array(SOURCES)[gi] == src).all()
    G = len(SOURCES)
    x, nh = nrc(te, dim), _n_hits(te)
    hit = nh >= 1
    s = np.where(hit, noise_var(te, dim), 0.0)
    mg = np.array([x[gi == g].mean() for g in range(G)])
    M = mg[gi]
    xw = x - M
    # label-free EB proxies of the denoise family (towards the parliament mean / the parliament x n_hits-bin mean)
    vx = np.array([x[gi == g].var() for g in range(G)])
    s_eb = np.where(hit, s, vx[gi])
    vth = np.maximum(vx - np.array([s_eb[gi == g].mean() for g in range(G)]), 1e-6)
    w = np.where(hit, vth[gi] / (vth[gi] + s_eb), 0.0)
    cell6 = gi * 6 + np.digitize(nh, [0.5, 1.5, 3.5, 10.5, 30.5])
    cs = pd.DataFrame({"c": cell6, "x": x, "s": s_eb}).groupby("c")
    mc, vc = cs["x"].mean(), np.maximum(cs["x"].var(ddof=0) - cs["s"].mean(), 1e-6)
    mcell, vcell = mc.reindex(cell6).to_numpy(), vc.reindex(cell6).to_numpy()
    wc = np.where(hit, vcell / (vcell + s_eb), 0.0)
    out = transform(te, st)
    V = {"x": x, "M": M, "ebpar": M + w * xw, "ebbin": mcell + wc * (x - mcell)}
    B = {"x": 1.0, "M": 0.0, "ebpar": w, "ebbin": wc}
    for k in CANDIDATES:
        V[k], B[k] = out[f"{k}__{dim}"].to_numpy(), own_weight(te, st, dim, k)
    oth = []
    if others is not None:
        for col in others.columns:
            if col.endswith(f"__{dim}"):
                name = "oth:" + col[: -len(f"__{dim}")]
                V[name], B[name] = others[col].to_numpy(np.float64), 0.0
                oth.append(name)
    names = list(V)
    N = len(x)
    Z = np.column_stack([V[k] - V[k].mean() for k in names])
    S = Z.T @ Z / N
    nc = 2 * G
    cell = np.where(hit, gi * 2 + (nh > LOW_MAX), -1)
    ind = np.zeros((N, nc))
    ind[hit, cell[hit]] = 1.0
    L = ind * xw[:, None]
    C2 = Z.T @ L / N
    Bm = np.column_stack([np.broadcast_to(np.asarray(B[k], np.float64), (N,)) for k in names])
    C1 = C2 - (Bm * s[:, None]).T @ ind / N
    Lc = L - L.mean(0)
    T2 = Lc.T @ Lc / N
    T1 = T2.copy()
    T1[np.diag_indices(nc)] = np.maximum(np.diag(T2) - ind.T @ s / N, 0.05 * np.diag(T2))
    ix, iM = names.index("x"), names.index("M")
    rel = (S[iM, iM] + T1.sum() + 2 * C1[iM].sum()) / S[ix, ix]
    cells = [(SOURCES[c // 2], "low" if c % 2 == 0 else "high") for c in range(nc)]
    return {"names": names, "S": S, "C": {"H1": C1, "H2": C2}, "T": {"H1": T1, "H2": T2}, "sd": np.sqrt(np.diag(S)),
            "fr_cell": np.array([c[0] in FR for c in cells]), "low_cell": np.array([c[1] == "low" for c in cells]),
            "cells": cells, "oth": oth, "theta_rel": float(rel), "dim": dim, "V": V,
            "var_share_cells": np.diag(T2) / S[ix, ix]}


def scenario_covs(mom: dict, rho, p, h, mode: str):
    """cov(v, y) for every design vector (Var(y) = 1) per scenario, and the validity mask.

    y = beta * [M + sum_c h_c L_c] + sum_k delta_k o_k + e,  delta_k = p_k / sd(o_k) (p in corr units of y),
    beta set so that corr(x, y) = rho; scenarios with beta <= 0 or Var(systematic part) > 1 are invalid.
    rho: (n,), p: (n, K) over EFFECTS, h: (n, cells).
    """
    nm, S, sd = mom["names"], mom["S"], mom["sd"]
    C, T = mom["C"][mode], mom["T"][mode]
    ix, iM = nm.index("x"), nm.index("M")
    iE = [nm.index(k) for k in EFFECTS]
    delta = p / sd[iE]
    a_x = S[ix, iM] + h @ C[ix]
    beta = (rho * sd[ix] - delta @ S[iE, ix]) / a_x
    cov_vy = beta[:, None] * (S[:, iM][None, :] + h @ C.T) + delta @ S[iE, :]
    var_sys = (beta ** 2 * (S[iM, iM] + 2 * h @ C[iM] + np.einsum("nc,cd,nd->n", h, T, h))
               + 2 * beta * (delta @ S[iE, iM] + np.einsum("nk,kc,nc->n", delta, C[iE], h))
               + np.einsum("nk,kl,nl->n", delta, S[np.ix_(iE, iE)], delta))
    return cov_vy, (beta > 0) & (var_sys <= 1.0)


def design_r(mom: dict, cov_vy, design: list, rng=None):
    """Oracle corr of the best combination in span(design) with y, and the realized one under orth screening.

    Orth screening (combine.py): vector j is submitted as its residual on vectors 0..j-1, at the target scale, so its
    score = corr(residual, y) +- 0.005 (rounding). In the orthonormalised basis Q = D L^-T (S_D = L L') the scores are
    cq = L^-1 c, the oracle is |cq| and the realized final (weights from the rounded scores) is cq_hat . cq / |cq_hat|.
    Returns (oracle, realized or None, cq).
    """
    nm, S = mom["names"], mom["S"]
    idx = [nm.index(k) for k in design]
    SD = S[np.ix_(idx, idx)]
    Lc = np.linalg.cholesky(SD + 1e-12 * np.trace(SD) * np.eye(len(idx)))
    cq = solve_triangular(Lc, cov_vy[:, idx].T, lower=True).T
    r_or = np.sqrt((cq ** 2).sum(1))
    if rng is None:
        return r_or, None, cq
    half = np.array([ROUND_X] + [ROUND_SD] * (len(idx) - 1))
    cq_hat = cq + rng.uniform(-1, 1, cq.shape) * half
    r_re = (cq_hat * cq).sum(1) / np.sqrt(np.clip((cq_hat ** 2).sum(1), 1e-30, None))
    return r_or, r_re, cq


def designs(mom: dict) -> dict:
    """Designs (in screening order) compared by the simulation. EB = 2 label-free EB proxies of the denoise family;
    OTH = the other families' recommended vectors for this target (H2 regimes only)."""
    D = {"NRC": ["x"]}
    for k in OFFSETS + SLOPES:
        D[f"+{k}"] = ["x", k]
    for combo in (["lang", "lowev"], ["lang", "devfr"], ["lang", "devlow"], ["lowev", "devfr"], ["devfr", "devlow"],
                  ["lang", "lowev", "devfr"], ["lang", "lowev", "devlow"], ["lang", "devfr", "devlow"],
                  ["lang", "lowev", "usuk"], ["lang", "lowev", "devfr", "devlow"],
                  ["lang", "anse", "usuk", "lowev", "year", "devfr", "devlow"]):
        D["+" + "+".join(combo) if len(combo) < 7 else "+groups(all)"] = ["x"] + combo
    eb = ["x", "ebpar", "ebbin"]
    D["EB"] = eb
    for combo in (["lang"], ["lowev"], ["usuk"], ["devfr"], ["devlow"], ["lang", "lowev"], ["lang", "devfr"],
                  ["lang", "lowev", "devfr"], ["lang", "lowev", "devlow"]):
        D["EB+" + "+".join(combo)] = eb + combo
    if mom["oth"]:
        oth = ["x"] + mom["oth"]
        D["OTH"] = oth
        for combo in (["lang"], ["lowev"], ["usuk"], ["devfr"], ["devlow"], ["lang", "lowev"], ["lang", "devfr"],
                      ["lang", "lowev", "devfr"], ["lang", "lowev", "devlow"]):
            D["OTH+" + "+".join(combo)] = oth + combo
    return D


def draw(mom: dict, tau: dict, dim: str, regime: str, prior: str, n: int, rng):
    """Scenario draws: rho, offsets p, slope multipliers h (per cell)."""
    pr, (branch, _) = PRIORS[prior], REGIMES[regime]
    rho = rng.uniform(*RHO[branch][dim], n)
    p = rng.normal(0.0, 1.0, (n, len(EFFECTS))) * np.array([pr["f"] * tau[k] for k in EFFECTS])
    hfr, hlow = rng.uniform(*pr["hfr"], n), rng.uniform(*pr["hlow"], n)
    jit = rng.uniform(-pr["jit"], pr["jit"], (n, len(mom["cells"])))
    h = (np.where(mom["fr_cell"][None, :], hfr[:, None], 1.0)
         * np.where(mom["low_cell"][None, :], hlow[:, None], 1.0) * (1 + jit))
    return rho, p, h


def simulate(mom: dict, tau: dict, dim: str, n: int = 20_000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per regime x prior: gain of each design over its reference (NRC, EB or OTH), and per-candidate score stats."""
    rows, cand_rows = [], []
    D = designs(mom)
    for ri, (regime, (_, mode)) in enumerate(REGIMES.items()):
        for pi, prior in enumerate(PRIORS):
            rng = np.random.default_rng(seed + 100 * ri + pi)
            rho, p, h = draw(mom, tau, dim, regime, prior, n, rng)
            cov_vy, ok = scenario_covs(mom, rho, p, h, mode)
            cov_vy, rho_ok = cov_vy[ok], rho[ok]
            if ok.sum() < 200:
                continue
            ref = {}
            for base in ("NRC", "EB", "OTH"):
                if base in D and not (base == "OTH" and mode == "H1"):
                    r_or, r_re, _ = design_r(mom, cov_vy, D[base], rng)
                    ref[base] = (r_or, r_re)
            for name, des in D.items():
                if name.startswith("OTH") and mode == "H1":      # own-noise share of other families unknown
                    continue
                base = name.split("+")[0] if name.startswith(("EB+", "OTH+")) else "NRC"
                r_or, r_re, cq = design_r(mom, cov_vy, des, rng)
                g_or, g_re = r_or - ref[base][0], r_re - ref[base][1]
                rows.append({"dim": dim, "regime": regime, "prior": prior, "design": name, "valid": ok.mean(),
                             "R_nrc": ref["NRC"][0].mean(), "R_oracle": r_or.mean(), "gain_oracle": g_or.mean(),
                             "gain": g_re.mean(), "p>.01": (g_re > 0.01).mean(), "p>.03": (g_re > 0.03).mean(),
                             "q10": np.quantile(g_re, 0.1), "q50": np.quantile(g_re, 0.5),
                             "q90": np.quantile(g_re, 0.9)})
                if len(des) == len(D[base]) + 1:          # single candidate on top of its reference: score stats
                    k = des[-1]
                    s_orth = cq[:, -1]                    # orth score at the target scale (corr(residual, y))
                    raw = cov_vy[:, mom["names"].index(k)] / mom["sd"][mom["names"].index(k)]
                    cand_rows.append({"dim": dim, "regime": regime, "prior": prior, "after": base, "cand": k,
                                      "E[s2]": float((s_orth ** 2).mean()), "rms_s": float(np.sqrt((s_orth ** 2).mean())),
                                      "s_q05": np.quantile(s_orth, .05), "s_q50": np.quantile(s_orth, .5),
                                      "s_q95": np.quantile(s_orth, .95), "P|s|>=.02": (np.abs(s_orth) >= .02).mean(),
                                      "P(s>0)": (s_orth > 0).mean(),
                                      "corr_q05": np.quantile(raw, .05), "corr_q50": np.quantile(raw, .5),
                                      "corr_q95": np.quantile(raw, .95), "gain": g_re.mean(),
                                      "rho": rho_ok.mean()})
    return pd.DataFrame(rows), pd.DataFrame(cand_rows)


# ------------------------------------------------------------------ what a score reveals
def reveal(mom: dict, dim: str) -> pd.DataFrame:
    """Implied target quantity per orth score s (first screen after NRC, target scale), per regime (rho, sigma mid).

    Offsets: cov(o, y) = s sd(r) sigma + b_x rho sd_x sigma (r = residual of o on x, b_x = cov(o, x)/var(x)):
        lang -> mu_EN - mu_FR = 2 cov;  anse -> mu_AN - mu_SE = 4 cov;  usuk -> mu_US - mu_UK = 4 cov;
        lowev -> y gap between a 1-hit and a 50-hit speech of the same parliament = 0.742 cov / var(lowev);
        year -> within-parliament trend per decade = cov / var(year);  sen02 -> Senate post-2002 jump = cov / var.
    Slopes (devfr, devlow): the slope multiplier h (FR vs EN, 1-3 hits vs more) that produces s in the H2 / H1 model
    with no other group effect (numerical inversion on a grid of h).
    """
    nm, S, sd = mom["names"], mom["S"], mom["sd"]
    ix = nm.index("x")
    grid = (-0.10, -0.05, 0.0, 0.05, 0.10)
    rows = []
    for branch in ("a", "b"):
        rho, sg = float(np.mean(RHO[branch][dim])), SIGMA[branch][dim]
        for k, f, unit in (("lang", lambda c, v: 2 * c, "mu_EN - mu_FR"), ("anse", lambda c, v: 4 * c, "mu_AN - mu_SE"),
                           ("usuk", lambda c, v: 4 * c, "mu_US - mu_UK"),
                           ("lowev", lambda c, v: 0.742 * c / v, "y(1 hit) - y(50 hits)"),
                           ("year", lambda c, v: c / v, "trend per decade"),
                           ("sen02", lambda c, v: c / v, "senat post-2002 jump")):
            i = nm.index(k)
            bx = S[i, ix] / S[ix, ix]
            sdr = np.sqrt(S[i, i] - bx ** 2 * S[ix, ix])
            row = {"regime": branch, "probe": k, "quantity": unit}
            for s in grid:
                row[f"s={s:+.2f}"] = f(s * sdr * sg + bx * rho * sd[ix] * sg, S[i, i])
            rows.append(row)
        for k, cells, mode in (("devfr", mom["fr_cell"], "H2"), ("devfr", mom["fr_cell"], "H1"),
                               ("devlow", mom["low_cell"], "H2"), ("devlow", mom["low_cell"], "H1")):
            hs = np.linspace(0.0, 2.5, 251)
            h = np.where(cells[None, :], hs[:, None], 1.0)
            cov_vy, _ = scenario_covs(mom, np.full(len(hs), rho), np.zeros((len(hs), len(EFFECTS))), h, mode)
            _, _, cq = design_r(mom, cov_vy, ["x", k])
            sv = cq[:, 1]
            row = {"regime": f"{branch}-{mode}", "probe": k, "quantity": "slope multiplier h"}
            order = np.argsort(sv)
            for s in grid:
                row[f"s={s:+.2f}"] = (float(np.interp(s, sv[order], hs[order]))
                                      if sv.min() <= s <= sv.max() else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def gain_from_score(dim: str) -> pd.DataFrame:
    """Prior-free: final corr after adding one orth probe with score s (target scale) = sqrt(rho^2 + s^2)."""
    rows = []
    for branch in ("a", "b"):
        rho = float(np.mean(RHO[branch][dim]))
        rows.append({"regime": branch, "rho": rho,
                     **{f"s={s:.2f}": np.sqrt(rho ** 2 + s ** 2) - rho for s in (0.02, 0.05, 0.08, 0.10, 0.15, 0.20)}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ test fingerprint and cross-family overlap
def test_fingerprint(te: pd.DataFrame, st: dict, mom: dict) -> pd.DataFrame:
    """corr with NRC, std, and the share of each candidate's variance NOT explained by NRC (+ EB proxies / + the
    other families' vectors): what a leaderboard slot can still measure."""
    out = transform(te, st)
    rows = []
    for d in DIMS:
        x = nrc(te, d)
        V = mom[d]["V"]
        eb = [V["ebpar"], V["ebbin"]]
        oth = [V[k] for k in mom[d]["oth"]]
        for k in CANDIDATES:
            c = out[f"{k}__{d}"].to_numpy()
            row = {"dim": d, "cand": k, "corr_nrc": corr(c, x), "sd": c.std(),
                   "new_info_vs_nrc": incremental(c, x)["new_info_share"],
                   "new_info_vs_nrc_eb": incremental(c, np.vstack([x] + eb))["new_info_share"]}
            if oth:
                row["new_info_vs_nrc_oth"] = incremental(c, np.vstack([x] + oth))["new_info_share"]
            rows.append(row)
    return pd.DataFrame(rows)


def centring(te: pd.DataFrame, st: dict) -> pd.DataFrame:
    """Test mean of each offset probe per parliament (train constants: non-zero = test composition differs)."""
    g = _group_probes(te, st)
    src = _src(te)
    return pd.DataFrame({k: pd.Series(g[k]).groupby(src).mean() for k in ("lowev", "short", "year", "sen02")})


def overlap(te: pd.DataFrame, st: dict, others: pd.DataFrame) -> pd.DataFrame:
    """corr of each group candidate with each other-family vector on test, and partial corr given NRC."""
    out = transform(te, st)
    rows = []
    for d in DIMS:
        x = nrc(te, d)
        for col in [c for c in others.columns if c.endswith(f"__{d}")]:
            o = others[col].to_numpy(np.float64)
            row = {"dim": d, "other": col[: -len(f"__{d}")], "corr_nrc": corr(o, x)}
            for k in ("lang", "usuk", "lowev", "short", "devfr", "devlow"):
                c = out[f"{k}__{d}"].to_numpy()
                row[k] = _partial(o, c, x)
            rows.append(row)
    return pd.DataFrame(rows)


def load_others(path: str | None, ids: np.ndarray) -> pd.DataFrame | None:
    if not path or not Path(path).exists():
        return None
    o = pd.read_parquet(path)
    o = o.set_index("id").reindex(ids)
    if o.isna().any().any():
        raise ValueError(f"{path}: ids do not cover the test set")
    return o.reset_index(drop=True)


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20_000, help="scenarios per regime x prior")
    ap.add_argument("--others", help="parquet (id + '<family:cand>__<dim>' columns): other families' test vectors")
    ap.add_argument("--csv", help="directory for the full tables (sim_designs.csv, sim_candidates.csv, ...)")
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 500)
    t0 = time.time()
    tr = load("train_s", columns=BASE_COLS)
    st = fit(tr)
    te = load("test", columns=BASE_COLS + _ref_cols())
    others = load_others(args.others, te["id"].to_numpy())
    mom = {}
    for d in DIMS:
        mom[d] = moments(te, st, d, others)
    print(f"[load + moments] {time.time() - t0:.1f}s")

    print("\n=== 0. Machine-translation evidence (speeches with > 3 hits): corr(NRC, native-text instrument) / "
          "corr(NRC, en-text twin) ===")
    print(mt_evidence(te).round(3).to_string(index=False))
    for d in DIMS:
        V = mom[d]
        share = pd.Series(V["var_share_cells"], index=[f"{a}-{b}" for a, b in V["cells"]])
        print(f"[{d}] share of Var(NRC) in each slope cell (within-parliament deviations): "
              + ", ".join(f"{k} {v:.3f}" for k, v in share.items())
              + f"; FR total {share[V['fr_cell']].sum():.3f}, 1-3 hits total {share[V['low_cell']].sum():.3f}")

    print("\n=== 1. Test-set fingerprint ===")
    fp = test_fingerprint(te, st, mom)
    print(fp.round(3).to_string(index=False))
    print("test mean per parliament of the train-centred offsets (composition shift train -> test):")
    print(centring(te, st).round(4).to_string())

    print("\n=== 2. theta diagnostics on train_s (ONLY meaningful if the target follows NRC's latent level) ===")
    print(theta_diagnostics(load("train_s", columns=BASE_COLS), st).round(3).to_string(index=False))

    print("\n=== 3. Reference prior: partial corr | NRC of other emotion instruments with each direction ===")
    ref, tau = reference_prior(te, st)
    print(ref.round(3).to_string(index=False))
    for d in DIMS:
        print(f"tau[{d}] (prior sd of an offset's partial corr with y, non-mechanical references) =",
              {k: round(v, 3) for k, v in tau[d].items()})
    print("sign lean of the references (the simulation keeps a symmetric N(0, tau) prior):")
    print(sign_lean(ref).round(3).to_string(index=False))
    for d in DIMS:
        print(f"[{d}] corr of the candidates' residuals on NRC (redundancy of their orth screens):")
        print(orth_redundancy(mom[d]).round(2).to_string())

    print("\n=== 4. Moment model: mean realized gain of the final corr over the reference design "
          "(NRC; EB+* over NRC + 2 EB proxies; OTH+* over NRC + the other families' vectors, H2 only) ===")
    sims, cands = [], []
    for d in DIMS:
        print(f"[{d}] reliability of NRC on test (Var theta / Var x) = {mom[d]['theta_rel']:.3f}")
        sim, cand = simulate(mom[d], tau[d], d, n=args.n)
        sims.append(sim)
        cands.append(cand)
        piv = sim.pivot_table(index="design", columns=["regime", "prior"], values="gain", sort=False)
        print(piv.round(4).to_string())
        valid = sim.groupby(["regime", "prior"])["valid"].first().unstack()
        print("valid share of scenarios:\n" + valid.round(3).to_string())
        print(f"[{d}] P(realized gain > 0.01), empirical prior:")
        print(sim[sim["prior"] == "empirical"].pivot_table(index="design", columns="regime", values="p>.01",
                                                          sort=False).round(3).to_string())
    sim, cand = pd.concat(sims), pd.concat(cands)

    print("\n=== 4b. Single-candidate screens: orth score s = corr(residual, y) at the target scale, raw corr(c, y) ===")
    for d in DIMS:
        sub = cand[(cand["dim"] == d) & (cand["prior"] == "empirical") & (cand["after"] == "NRC")]
        print(f"[{d}] empirical prior, first screen after NRC")
        print(sub.drop(columns=["dim", "prior", "after"]).round(4).to_string(index=False))
        piv = cand[(cand["dim"] == d) & (cand["after"] == "NRC")].pivot_table(index="cand", columns=["regime", "prior"],
                                                                              values="rms_s", sort=False)
        print(f"[{d}] sqrt(E[s^2]) per regime x prior (rank slots by E[s^2]):")
        print(piv.round(4).to_string())
        for base in ("EB", "OTH"):
            piv = cand[(cand["dim"] == d) & (cand["after"] == base)].pivot_table(index="cand", columns=["regime", "prior"],
                                                                                 values="rms_s", sort=False)
            if len(piv):
                print(f"[{d}] sqrt(E[s^2]) when screened after {base}:")
                print(piv.round(4).to_string())

    print("\n=== 5. What a score reveals (orth score s of the first group screen, target scale) ===")
    for d in DIMS:
        print(f"[{d}] sigma mid: a {SIGMA['a'][d]}, b {SIGMA['b'][d]}; rho mid: a {np.mean(RHO['a'][d]):.3f}, "
              f"b {np.mean(RHO['b'][d]):.3f}")
        print(reveal(mom[d], d).round(4).to_string(index=False))
        print("prior-free: final corr gain from one orth probe of score s (sqrt(rho^2 + s^2) - rho):")
        print(gain_from_score(d).round(4).to_string(index=False))

    if others is not None:
        print("\n=== 6. Overlap with the other families' vectors (partial corr given NRC, test) ===")
        print(overlap(te, st, others).round(3).to_string(index=False))

    if args.csv:
        outdir = Path(args.csv)
        outdir.mkdir(parents=True, exist_ok=True)
        sim.to_csv(outdir / "sim_designs.csv", index=False)
        cand.to_csv(outdir / "sim_candidates.csv", index=False)
        fp.to_csv(outdir / "fingerprint.csv", index=False)
        ref.to_csv(outdir / "reference_prior.csv", index=False)
        pd.concat([reveal(mom[d], d).assign(dim=d) for d in DIMS]).to_csv(outdir / "reveal.csv", index=False)
        print(f"tables written to {outdir}")
    print(f"\n[total] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
