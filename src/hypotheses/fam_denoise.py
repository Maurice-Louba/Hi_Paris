# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Family 'denoise': the target follows the speech's latent emotional level theta, not the word-sampling
noise of the NRC mean, so shrinking NRC towards a prior with per-speech precision weights raises corr(., y).

Noise model (common.noise_var): NRC_i = theta_i + e_i, Var(e_i) = s_i = word-level variance / n_hits.
Empirical-Bayes posterior mean: c_i = w_i NRC_i + (1 - w_i) P_i, w_i = tau2 / (tau2 + s_i), tau2 = Var(theta - P)
(per parliament, method of moments, times a factor kappa picked label-free). Speeches without lexicon hit get P_i.

Candidates (each one has a __V and an __A column):
    m        M alone: LightGBM on non-lexical features (models/unsupervised_raw.joblib, trained on raw NRC)
    ebm      EB shrinkage of NRC towards M
    ebpar    EB shrinkage of NRC towards the parliament mean (pure EB, no model)
    short    ebpar applied to speeches with n_hits <= 3 only (NRC untouched elsewhere)
    ebbin    heteroscedastic EB: prior mean AND prior variance per (parliament, n_hits bin), by moments
    clean    clean prior P alone: LightGBM on features that cannot see which lexicon words were drawn
             (parliament, year, length, punctuation, same-sitting context = other train speeches of that day)
    ebclean  EB shrinkage of NRC towards the clean prior
    ebcleanbin  heteroscedastic EB around the clean prior: Var(theta - P) per (parliament, n_hits bin)

Caveat measured in the diagnostics: M sees GloVe means / marker densities of the SAME realised words as NRC,
so cov(M, e) > 0 and the label-free corr(., theta) of the M-based candidates is biased upwards.
The clean prior is built so that cov(P, e) = 0 holds by construction (context = other speeches, leave-one-out).
Every label-free number assumes H1 (y follows theta) AND the noise model; the diagnostics print a check of the
noise model (a clean predictor cannot explain more of NRC than Var(theta) in any n_hits bin).

Noise model = common.noise_var (nrc_<dim>_std is a population std: unbiased word variance, dof-pooled per
parliament), frozen at fit time so that transform() does not depend on which rows are scored. The clean prior and
the sitting context were fitted with precision weights from the earlier (ddof-biased) formula: efficiency only,
P stays independent of the speech's own words.

State (fit > 2 min): models/denoise/state.joblib.
Usage:
    python -m src.hypotheses.fam_denoise --refit    # refit everything (~2.5 min) + diagnostics (~5 min)
    python -m src.hypotheses.fam_denoise --patch    # keep the fitted models, recalibrate on the noise model
    python -m src.hypotheses.fam_denoise            # diagnostics only
"""
import argparse
import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .common import CACHE, DATA, DIMS, ROOT, SEED, SOURCES, corr, incremental, load, noise_var, nrc, theta_report

NEEDS_TEXT = False
DIR = ROOT / "models" / "denoise"
STATE = DIR / "state.joblib"
M_PATH = ROOT / "models" / "unsupervised_raw.joblib"
DCACHE = CACHE / "denoise"
SHORT_MAX = 3
M0 = 3.0                                    # prior strength (words) of the pooled word variance (as common.noise_var)
KAPPAS = np.array([0.15, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 6.0])
BIN_EDGES = np.array([1, 2, 3, 4, 6, 8, 11, 16, 21, 31, 51, 101])     # n_hits bins for the heteroscedastic EB

DESCRIPTIONS = {
    "m": "non-lexical LightGBM M (GloVe, style, markers, year, parliament) alone, trained on raw NRC",
    "ebm": "EB shrinkage of NRC towards M with per-speech precision weights tau2 / (tau2 + s_i)",
    "ebpar": "EB shrinkage of NRC towards the parliament mean (no model)",
    "short": "EB shrinkage towards the parliament mean for n_hits <= 3 only, NRC elsewhere",
    "ebbin": "heteroscedastic EB: shrink towards the (parliament, n_hits bin) mean with that cell's Var(theta)",
    "clean": "clean prior alone: parliament, year, length, punctuation, same-sitting context (other speeches)",
    "ebclean": "EB shrinkage of NRC towards the clean prior (prior independent of the speech's own words)",
    "ebcleanbin": "heteroscedastic EB around the clean prior: Var(theta - P) per (parliament, n_hits bin)",
}
CANDIDATES = list(DESCRIPTIONS)

# Features that cannot reveal WHICH lexicon words were drawn (no GloVe, no word-category markers,
# no word-length statistics, no stage-direction cues that are words themselves).
CLEAN_STYLE = [
    "log_n_characters", "log_n_tokens", "log_n_words", "log_n_sentences", "mean_words_per_sentence",
    "std_words_per_sentence", "uppercase_word_fraction", "numeric_token_fraction", "question_density",
    "exclamation_density", "ellipsis_density", "period_density", "comma_density", "semicolon_density",
    "colon_density", "dash_density", "quotation_density", "parenthesis_density", "repeated_punctuation_density",
    "question_present", "exclamation_present", "native_punctuation_entropy", "native_question_sentence_fraction",
    "native_exclamation_sentence_fraction", "native_question_last_quarter", "native_exclamation_last_quarter",
    "native_end_question", "native_end_exclamation", "native_question_first_quarter",
    "native_exclamation_first_quarter", "native_char_punctuation_fraction", "native_sentence_length_skew",
]
CTX_COLS = ["ctx_day_V", "ctx_day_A", "ctx_day_logw", "ctx_day_n"]
CLEAN_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                    random_state=SEED, n_jobs=2, verbose=-1)


# ------------------------------------------------------------------ small helpers
def _src(df) -> np.ndarray:
    return df["source"].astype(str).to_numpy()


def _year(df) -> np.ndarray:
    if "year" in df:
        return df["year"].to_numpy(np.float32)
    return pd.to_datetime(df["date"], errors="coerce").dt.year.to_numpy(np.float32)


def _hits(df) -> np.ndarray:
    if "n_hits" in df:
        return df["n_hits"].to_numpy(float)
    return np.expm1(df["nrc_hit_count_log"].to_numpy(float)).round()


def _by_source(df, table: dict) -> np.ndarray:
    """Per-row value of a {source: value} table."""
    return pd.Series(_src(df)).map(table).to_numpy(float)


def pooled_word_var(df, dim) -> dict:
    """Per-parliament pooled UNBIASED word variance (speeches with >= 2 hits), exactly as common.noise_var:
    nrc_<dim>_std is a population std, so the sum of squared deviations is n std^2 with n - 1 dof."""
    n = _hits(df)
    ss, dof = n * df[f"nrc_{dim}_std"].to_numpy(float) ** 2, (n - 1).clip(0)
    multi = n >= 2
    g = pd.DataFrame({"src": _src(df), "ss": np.where(multi, ss, 0.0), "dof": np.where(multi, dof, 0.0)})
    t = g.groupby("src")[["ss", "dof"]].sum()
    return (t["ss"] / t["dof"]).to_dict()


def noise_var_fixed(df, dim, pooled: dict) -> np.ndarray:
    """common.noise_var with the pooled word variance frozen at fit time (row-independent transform)."""
    n = _hits(df)
    ss, dof = n * df[f"nrc_{dim}_std"].to_numpy(float) ** 2, (n - 1).clip(0)
    w2 = (ss + M0 * _by_source(df, pooled)) / (dof + M0)
    return w2 / np.where(n > 0, n, np.nan)


def eb(x, s, prior, tau2, mask=None):
    """Posterior mean w x + (1 - w) prior, w = tau2 / (tau2 + s); w = 0 without hit; w = 1 outside mask."""
    w = np.where(np.isnan(s), 0.0, tau2 / (tau2 + np.nan_to_num(s, nan=1.0)))
    if mask is not None:
        w = np.where(mask, w, 1.0)
    return w * np.where(np.isnan(s), 0.0, x) + (1 - w) * prior, w


# ------------------------------------------------------------------ heteroscedastic EB by n_hits bin
def hit_bin(n) -> np.ndarray:
    """Index of the n_hits bin (-1 when the speech has no lexicon hit)."""
    return np.searchsorted(BIN_EDGES, np.asarray(n, float), side="right") - 1


def bin_tables(df, dim, pooled: dict, prior=None) -> dict:
    """Prior mean and Var(theta - prior) per (parliament, n_hits bin): moments of NRC (minus `prior` if given)
    minus the mean noise variance."""
    n = _hits(df)
    ok = n > 0
    r = nrc(df, dim) - (0.0 if prior is None else np.asarray(prior, float))
    t = pd.DataFrame({"src": _src(df)[ok], "b": hit_bin(n)[ok], "x": r[ok],
                      "s": noise_var_fixed(df, dim, pooled)[ok]}).groupby(["src", "b"])
    v, es = t["x"].var(ddof=0), t["s"].mean()
    return {"mu": t["x"].mean(), "tau2": np.maximum(v - es, 0.05 * v), "n": t.size()}


def bin_lookup(df, table: pd.Series) -> np.ndarray:
    idx = pd.MultiIndex.from_arrays([_src(df), hit_bin(_hits(df))])
    return table.reindex(idx).to_numpy(float)


def ebbin(df, dim, state, kappa=None):
    """(c, w): heteroscedastic EB; speeches without hit get the parliament mean."""
    tb = state["bins"][dim]
    kappa = state["kappa"][dim]["ebbin"] if kappa is None else kappa
    x, s = nrc(df, dim), noise_var_fixed(df, dim, state["pooled"][dim])
    mu = bin_lookup(df, tb["mu"])
    t2 = bin_lookup(df, tb["tau2"])
    no = np.isnan(mu)
    mu = np.where(no, _by_source(df, state["mu"][dim]), mu)
    t2 = np.where(no, 1.0, t2)
    s = np.where(no, np.nan, s)
    return eb(x, s, mu, kappa * t2)


def ebcleanbin(df, dim, state, clean, kappa=None):
    """(c, w): EB around the clean prior P with Var(theta - P) per (parliament, n_hits bin)."""
    kappa = state["kappa"][dim]["ebcleanbin"] if kappa is None else kappa
    x, s = nrc(df, dim), noise_var_fixed(df, dim, state["pooled"][dim])
    t2 = np.nan_to_num(bin_lookup(df, state["bins_clean"][dim]["tau2"]), nan=1.0)
    return eb(x, s, clean, kappa * t2)


def combo_ratio(c, w, df, dim, bias=None) -> float:
    """Label-free corr(theta, best linear combination of NRC and c) / corr(theta, NRC): what a slot adds under H1
    (y follows theta). cov(c, theta) = cov(c, NRC) - E[w s] - E[(1 - w) bias] (bias = cov(prior, e) estimate)."""
    x, s = nrc(df, dim), noise_var(df, dim)
    ok = ~np.isnan(s)
    x, c, s, w = x[ok], np.asarray(c, float)[ok], s[ok], np.asarray(w, float)[ok]
    b = np.zeros(len(x)) if bias is None else np.asarray(bias, float)[ok]
    var_t = x.var() - s.mean()
    S = np.cov(np.vstack([x, c]), bias=True)
    g = np.array([var_t, np.cov(c, x, bias=True)[0, 1] - np.mean(w * s) - np.mean((1 - w) * b)])
    r_best = np.sqrt(max(g @ np.linalg.solve(S, g), 0) / var_t)
    return float(r_best / np.sqrt(var_t / x.var()))


# ------------------------------------------------------------------ M: the non-lexical LightGBM
def load_m() -> dict:
    """{dim: LGBMRegressor}. The artefact was pickled from `python src/unsupervised.py` (class in __main__)."""
    import src.unsupervised as U
    main = sys.modules["__main__"]
    if not hasattr(main, "Composite"):
        main.Composite = U.Composite
    art = joblib.load(M_PATH)
    return {d: art[d]["model"] for d in DIMS}


def m_predict(df, models: dict) -> dict:
    fn = models["V"].booster_.feature_name()
    X = pd.DataFrame({c: df[c].to_numpy() for c in fn if c not in ("year", "source_cat")})
    X["year"] = _year(df)
    X["source_cat"] = pd.Categorical(_src(df), categories=SOURCES)
    X = X[fn]
    return {d: models[d].predict(X, num_threads=2) for d in DIMS}


# ------------------------------------------------------------------ same-sitting context (clean)
def build_context(pooled: dict, tvar: dict) -> dict:
    """Precision-weighted NRC sums per (parliament, day) over ALL train speeches, plus each train speech's own
    contribution (subtracted when the scored speech is itself a train speech: leave-one-out), and the day of
    every train / test id (the cached test frame has no date column)."""
    cols = ["id", "date", "source", "nrc_hit_count_log", "nrc_V_mean", "nrc_A_mean", "nrc_V_std", "nrc_A_std"]
    tr = pd.read_parquet(DATA / "train.parquet", columns=cols)
    te = pd.read_parquet(DATA / "test.parquet", columns=["id", "date", "source"])
    tr["n_hits"] = _hits(tr)
    key_tr = tr["source"].astype(str) + "|" + tr["date"].dt.strftime("%Y-%m-%d").fillna("NA")
    own = pd.DataFrame({"id": tr["id"].astype("int64").to_numpy(), "key": key_tr.to_numpy()})
    ok = tr["n_hits"].to_numpy() > 0
    own["w"] = 0.0
    for dim in DIMS:
        s = noise_var_fixed(tr, dim, pooled[dim])
        wt = np.where(ok, 1.0 / (_by_source(tr, tvar[dim]) + np.nan_to_num(s, nan=1.0)), 0.0)
        own["w"] = own["w"] + wt / 2                      # one weight for both dims (average precision)
    for dim in DIMS:
        own[f"wx_{dim}"] = own["w"] * np.where(ok, tr[f"nrc_{dim}_mean"].to_numpy(float), 0.0)
    own["cnt"] = ok.astype(float)
    day = own.groupby("key")[["w", "wx_V", "wx_A", "cnt"]].sum()
    key_te = te["source"].astype(str) + "|" + te["date"].dt.strftime("%Y-%m-%d").fillna("NA")
    id2key = pd.concat([own[["id", "key"]],
                        pd.DataFrame({"id": te["id"].astype("int64").to_numpy(), "key": key_te.to_numpy()})])
    return {"day": day, "own": own.set_index("id")[["w", "wx_V", "wx_A", "cnt"]],
            "id2key": id2key.set_index("id")["key"]}


def context_features(df, ctx: dict) -> pd.DataFrame:
    ids = df["id"].astype("int64").to_numpy()
    if "date" in df:
        key = (pd.Series(_src(df)) + "|" + pd.to_datetime(df["date"], errors="coerce")
               .dt.strftime("%Y-%m-%d").fillna("NA")).to_numpy()
    else:
        key = ctx["id2key"].reindex(ids).to_numpy()
    day = ctx["day"].reindex(key)
    own = ctx["own"].reindex(ids).fillna(0.0)                  # 0 when the speech is not a train speech
    same = (ctx["id2key"].reindex(ids).to_numpy() == key)       # own contribution only if same day
    out = pd.DataFrame(index=range(len(df)))
    w = day["w"].to_numpy() - np.where(same, own["w"].to_numpy(), 0.0)
    cnt = day["cnt"].to_numpy() - np.where(same, own["cnt"].to_numpy(), 0.0)
    for dim in DIMS:
        wx = day[f"wx_{dim}"].to_numpy() - np.where(same, own[f"wx_{dim}"].to_numpy(), 0.0)
        out[f"ctx_day_{dim}"] = np.where(cnt > 0.5, wx / np.where(cnt > 0.5, w, 1.0), np.nan)
    out["ctx_day_logw"] = np.log1p(np.nan_to_num(w, nan=0.0).clip(0))
    out["ctx_day_n"] = np.nan_to_num(cnt, nan=0.0)
    return out


def clean_matrix(df, ctx: dict) -> pd.DataFrame:
    X = pd.DataFrame({c: df[c].to_numpy(np.float32) for c in CLEAN_STYLE})
    X["year"] = _year(df)
    X = pd.concat([X, context_features(df, ctx).astype(np.float32)], axis=1)
    X["source_cat"] = pd.Categorical(_src(df), categories=SOURCES)
    return X


# ------------------------------------------------------------------ tau2 and kappa
def tau2_moments(x, s, prior, src) -> dict:
    """Var(theta - P) per parliament = E[(x - P)^2] - E[s] (centred within parliament), floored."""
    out = {}
    for k in SOURCES:
        m = (src == k) & ~np.isnan(s)
        r = x[m] - prior[m]
        out[k] = float(max(np.var(r) - s[m].mean(), 0.1 * np.var(r)))
    return out


def pick_kappa(df, dim, x, s, prior, tau2: dict, mask=None, rows=None, bias=None) -> tuple[float, pd.DataFrame]:
    """kappa maximising the label-free corr(c, theta) on `rows` (own weight = w).

    bias: optional per-row cov(prior, e) estimate; the corrected criterion subtracts E[(1 - w) bias].
    """
    rows = np.ones(len(x), bool) if rows is None else rows
    t2 = _by_source(df, tau2) if isinstance(tau2, dict) else np.asarray(tau2, float)
    res = []
    for kap in KAPPAS:
        c, w = eb(x, s, prior, kap * t2, mask)
        r = theta_report(c[rows], df.iloc[np.flatnonzero(rows)], dim, own_weight=w[rows])
        row = {"kappa": kap, "corr_theta": r["corr_theta"], "ratio": r["ratio_vs_nrc"]}
        if bias is not None:
            row["ratio_corrected"] = corrected_ratio(c[rows], w[rows], bias[rows], df.iloc[np.flatnonzero(rows)], dim)
        res.append(row)
    res = pd.DataFrame(res)
    crit = "ratio_corrected" if bias is not None else "ratio"
    return float(res.loc[res[crit].idxmax(), "kappa"]), res


# ------------------------------------------------------------------ contamination of M by the word noise
def contamination(x, m, s, n, rows, ref_min: int = 21) -> pd.DataFrame:
    """Per n_hits bin: Var(x - M) = Var(theta - M) + E[s] - 2 cov(M, e).

    lower bound: cov(M, e) >= (E[s] - Var(x - M)) / 2 (because Var(theta - M) >= 0);
    A1 scenario: Var(theta - M) constant across bins, equal to its value for n >= ref_min (where s is small);
    prop scenario: M reacts to the noise e exactly as to theta (M = a + b x + u): cov(M, e) = E[s] cov(M, x) / Var(x);
    max: Cauchy-Schwarz sqrt(Var(M) E[s]).
    """
    bins = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 50), (51, 10 ** 9)]
    ref = rows & (n >= ref_min)
    t_ref = (x[ref] - m[ref]).var() - s[ref].mean()
    out = []
    for lo, hi in bins:
        b = rows & (n >= lo) & (n <= hi)
        vr, es = (x[b] - m[b]).var(), s[b].mean()
        out.append({"bin": f"{lo}-{min(hi, 999)}", "N": int(b.sum()), "var_x": x[b].var(), "E_s": es,
                    "var_x_minus_M": vr, "corr_xM": corr(x[b], m[b]),
                    "covMe_lower": max((es - vr) / 2, 0.0), "covMe_A1": max((t_ref + es - vr) / 2, 0.0),
                    "covMe_prop": float(es * np.cov(m[b], x[b])[0, 1] / x[b].var()),
                    "covMe_max": float(np.sqrt(m[b].var() * es))})
    return pd.DataFrame(out)


def bias_per_row(cont: pd.DataFrame, n, col: str) -> np.ndarray:
    edges = [(int(b.split("-")[0]), int(b.split("-")[1])) for b in cont["bin"]]
    out = np.zeros(len(n))
    for (lo, hi), v in zip(edges, cont[col].to_numpy()):
        out[(n >= lo) & (n <= (hi if hi < 999 else 10 ** 9))] = v
    return out


def corrected_ratio(c, w, bias, df, dim) -> float:
    """theta_report ratio with cov(c, e) = E[w s] + E[(1 - w) cov(M, e | bin)] instead of E[w s]."""
    x, s = nrc(df, dim), noise_var(df, dim)
    ok = ~np.isnan(s)
    x, c, s, w, bias = x[ok], c[ok], s[ok], w[ok], bias[ok]
    var_t = x.var() - s.mean()
    cov_ct = np.cov(c, x)[0, 1] - np.mean(w * s) - np.mean((1 - w) * bias)
    r_ct = cov_ct / np.sqrt(c.var() * var_t)
    r_xt = var_t / np.sqrt(x.var() * var_t)
    return float(r_ct / r_xt)


# ------------------------------------------------------------------ fit
def _m_train_rows(ids: np.ndarray) -> np.ndarray:
    """Rows of `ids` used to fit M (src/unsupervised.py fit, default --sample 400000, half A, n_hits > 0)."""
    tr = pd.read_parquet(DATA / "train.parquet", columns=["id", "nrc_hit_count_log"])
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(tr), 400_000, replace=False))
    half = rng.random(len(idx)) < 0.5
    nh = np.expm1(tr["nrc_hit_count_log"].to_numpy(float)[idx]).round()
    used = tr["id"].astype("int64").to_numpy()[idx][half & (nh > 0)]
    return np.isin(ids, used)


def m_values(df, state) -> dict:
    """M on df; reuses data/cache/denoise/M_<split>.parquet when it holds exactly these ids (checked on 200 rows)."""
    ids = df["id"].astype("int64").to_numpy()
    for split in ("test", "train_s"):
        f = DCACHE / f"M_{split}.parquet"
        if f.exists():
            c = pd.read_parquet(f, columns=["id", "M_V", "M_A"])
            if len(c) == len(ids) and (c["id"].to_numpy() == ids).all():
                probe = m_predict(df.iloc[:200], state["m_models"])
                if all(np.allclose(probe[d], c[f"M_{d}"].to_numpy()[:200], atol=1e-5) for d in DIMS):
                    return {d: c[f"M_{d}"].to_numpy(float) for d in DIMS}
    return m_predict(df, state["m_models"])


def _clean_fit(X, y, wt, folds):
    models, oof = [], np.full(len(y), np.nan)
    for k in range(2):
        tr = folds != k
        mdl = lgb.LGBMRegressor(**CLEAN_PARAMS).fit(X[tr], y[tr], sample_weight=wt[tr])
        oof[~tr] = mdl.predict(X[~tr], num_threads=2)
        models.append(mdl)
    return models, oof


def noise_tables(train: pd.DataFrame, st: dict) -> None:
    """Pooled word variance, parliament means and Var(theta | parliament) under the noise model (in place)."""
    src = _src(train)
    for key in ("pooled", "mu", "tvar"):
        st[key] = {}
    for dim in DIMS:
        st["pooled"][dim] = pooled_word_var(train, dim)
        x, s = nrc(train, dim), noise_var_fixed(train, dim, st["pooled"][dim])
        ok = ~np.isnan(s)
        st["mu"][dim] = pd.Series(x[ok]).groupby(src[ok]).mean().to_dict()
        st["tvar"][dim] = tau2_moments(x, s, _by_source(train, st["mu"][dim]), src)


def calibrate(train: pd.DataFrame, st: dict, Mv: dict, say=print) -> None:
    """Everything that depends on the noise model: prior variances, label-free kappas, contamination of M,
    heteroscedastic tables (in place; cheap, no model fitting)."""
    t0 = time.time()
    noise_tables(train, st)
    src, n, hold, oof = _src(train), _hits(train), st["hold_m"], st["oof_clean"]
    for key in ("tau2", "kappa", "kappa_tables", "contamination"):
        st[key] = {}
    for dim in DIMS:
        x, s = nrc(train, dim), noise_var_fixed(train, dim, st["pooled"][dim])
        mu = _by_source(train, st["mu"][dim])
        m, P = Mv[dim], oof[dim].astype(float)
        cont = contamination(x, m, s, n, hold & (n > 0))
        st["contamination"][dim] = cont
        bias_lo = bias_per_row(cont, n, "covMe_lower")
        st["tau2"][dim] = {"ebpar": st["tvar"][dim],
                           "ebm": tau2_moments(x[hold], s[hold], m[hold], src[hold]),
                           "ebclean": tau2_moments(x, s, P, src)}
        st["kappa"][dim], st["kappa_tables"][dim] = {}, {}
        for cand, prior, rows, mask, bias in (
                ("ebpar", mu, None, None, None),
                ("short", mu, None, n <= SHORT_MAX, None),
                ("ebclean", P, None, None, None),
                ("ebm", m, hold, None, bias_lo)):
            t2 = st["tau2"][dim]["ebpar" if cand == "short" else cand]
            k, tab = pick_kappa(train, dim, x, s, prior, t2, mask=mask, rows=rows, bias=bias)
            st["kappa"][dim][cand], st["kappa_tables"][dim][cand] = k, tab
    fit_bins(train, st)
    say(f"[fit] calibrated kappas {({d: st['kappa'][d] for d in DIMS})} ({time.time() - t0:.0f}s)")


def build_state(train: pd.DataFrame, verbose: bool = True) -> dict:
    t0 = time.time()
    say = print if verbose else (lambda *a, **k: None)
    st = {"m_models": load_m(), "clean": {}}
    noise_tables(train, st)                       # needed for the context / clean-prior precision weights
    st["ctx"] = build_context(st["pooled"], st["tvar"])
    say(f"[fit] same-sitting context tables ({time.time() - t0:.0f}s)")

    # held-out rows for M (rows used to fit M are excluded from every M-based choice)
    st["hold_m"] = ~_m_train_rows(train["id"].astype("int64").to_numpy())
    st["ids_train_s"] = train["id"].astype("int64").to_numpy()
    Mv = m_values(train, st)
    say(f"[fit] M on train_s ({time.time() - t0:.0f}s); held-out rows for M: {st['hold_m'].sum()}")

    Xc = clean_matrix(train, st["ctx"])
    folds = (np.random.default_rng(SEED).random(len(train)) < 0.5).astype(int)
    oof = {}
    for dim in DIMS:
        x, s = nrc(train, dim), noise_var_fixed(train, dim, st["pooled"][dim])
        ok = ~np.isnan(s)
        wt = 1.0 / (_by_source(train, st["tvar"][dim]) + np.nan_to_num(s, nan=1.0))
        models, o = _clean_fit(Xc[ok], x[ok], wt[ok], folds[ok])
        st["clean"][dim] = models
        oof[dim] = np.full(len(train), np.nan)
        oof[dim][ok] = o
        miss = ~ok                                               # no hit: average of the two fold models
        if miss.any():
            oof[dim][miss] = np.mean([m.predict(Xc[miss], num_threads=2) for m in models], axis=0)
        say(f"[fit] clean prior {dim} ({time.time() - t0:.0f}s)")
    st["oof_clean"] = {d: oof[d].astype(np.float32) for d in DIMS}       # out-of-fold clean prior (diagnostics)
    calibrate(train, st, Mv, say)
    return st


def fit_bins(train: pd.DataFrame, st: dict) -> None:
    """Heteroscedastic EB: (parliament, n_hits bin) tables and the label-free kappa (in place)."""
    st["bins"] = {}
    for dim in DIMS:
        st["bins"][dim] = bin_tables(train, dim, st["pooled"][dim])
        x, s = nrc(train, dim), noise_var_fixed(train, dim, st["pooled"][dim])
        mu = bin_lookup(train, st["bins"][dim]["mu"])
        mu = np.where(np.isnan(mu), _by_source(train, st["mu"][dim]), mu)
        t2 = np.nan_to_num(bin_lookup(train, st["bins"][dim]["tau2"]), nan=1.0)
        k, tab = pick_kappa(train, dim, x, s, mu, t2)
        st["kappa"][dim]["ebbin"], st["kappa_tables"][dim]["ebbin"] = k, tab
    st["bins_clean"] = {}
    for dim in DIMS:                                    # residual variance around the out-of-fold clean prior
        oof = st["oof_clean"][dim].astype(float)
        st["bins_clean"][dim] = bin_tables(train, dim, st["pooled"][dim], prior=oof)
        x, s = nrc(train, dim), noise_var_fixed(train, dim, st["pooled"][dim])
        t2 = np.nan_to_num(bin_lookup(train, st["bins_clean"][dim]["tau2"]), nan=1.0)
        k, tab = pick_kappa(train, dim, x, s, oof, t2)
        st["kappa"][dim]["ebcleanbin"], st["kappa_tables"][dim]["ebcleanbin"] = k, tab


def fit(train: pd.DataFrame) -> dict:
    """Load models/denoise/state.joblib (built by `python -m src.hypotheses.fam_denoise --refit`, ~4 min)."""
    if STATE.exists():
        return joblib.load(STATE)
    st = build_state(train)
    DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(st, STATE)
    return st


# ------------------------------------------------------------------ transform
def transform(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    """All candidates for both dims. Row-independent: every statistic is frozen in `state`."""
    ids = df["id"].astype("int64").to_numpy()
    memo = state.get("_memo")
    if memo is not None and len(memo[0]) == len(ids) and (memo[0] == ids).all():
        return memo[1]
    n = _hits(df)
    Mv = m_values(df, state)
    Xc = clean_matrix(df, state["ctx"])
    out = {}
    for dim in DIMS:
        x, s = nrc(df, dim), noise_var_fixed(df, dim, state["pooled"][dim])
        mu = _by_source(df, state["mu"][dim])
        clean = np.mean([m.predict(Xc, num_threads=2) for m in state["clean"][dim]], axis=0)
        kap, t2 = state["kappa"][dim], state["tau2"][dim]
        out[f"m__{dim}"] = Mv[dim]
        out[f"ebm__{dim}"] = eb(x, s, Mv[dim], kap["ebm"] * _by_source(df, t2["ebm"]))[0]
        out[f"ebpar__{dim}"] = eb(x, s, mu, kap["ebpar"] * _by_source(df, t2["ebpar"]))[0]
        out[f"short__{dim}"] = eb(x, s, mu, kap["short"] * _by_source(df, t2["ebpar"]), mask=n <= SHORT_MAX)[0]
        if "bins" in state:                       # older states (before the heteroscedastic EB) lack these
            out[f"ebbin__{dim}"] = ebbin(df, dim, state)[0]
        out[f"clean__{dim}"] = clean
        out[f"ebclean__{dim}"] = eb(x, s, clean, kap["ebclean"] * _by_source(df, t2["ebclean"]))[0]
        if "bins_clean" in state:
            out[f"ebcleanbin__{dim}"] = ebcleanbin(df, dim, state, clean)[0]
    res = pd.DataFrame(out, index=df.index)
    state["_memo"] = (ids, res)
    return res


def own_weights(df, state, n=None) -> dict:
    """{(cand, dim): dc_i / dNRC_i} for theta_report."""
    n = _hits(df) if n is None else n
    out = {}
    for dim in DIMS:
        s = noise_var_fixed(df, dim, state["pooled"][dim])
        kap, t2 = state["kappa"][dim], state["tau2"][dim]
        for cand, base, mask in (("ebm", "ebm", None), ("ebpar", "ebpar", None), ("short", "ebpar", n <= SHORT_MAX),
                                 ("ebclean", "ebclean", None)):
            out[(cand, dim)] = eb(np.zeros(len(df)), s, np.zeros(len(df)), kap[cand] * _by_source(df, t2[base]), mask)[1]
        out[("ebbin", dim)] = ebbin(df, dim, state)[1]
        out[("ebcleanbin", dim)] = ebcleanbin(df, dim, state, np.zeros(len(df)))[1]
        out[("m", dim)] = np.zeros(len(df))
        out[("clean", dim)] = np.zeros(len(df))
    return out


# ------------------------------------------------------------------ diagnostics
def _theta(c, df, dim, w, rows) -> dict:
    idx = np.flatnonzero(rows)
    return theta_report(c[idx], df.iloc[idx], dim, own_weight=w[idx])


def candidate_table(df, cands: dict, state, rows, cont: dict, m: dict) -> pd.DataFrame:
    """Label-free numbers for every candidate on df[rows] (cands: {(cand, dim): vector})."""
    n = _hits(df)
    W = own_weights(df, state, n)
    out = []
    for (cand, dim), c in cands.items():
        x = nrc(df, dim)
        r = _theta(c, df, dim, W[(cand, dim)], rows)
        row = {"cand": cand, "dim": dim, "corr_nrc": corr(c[rows], x[rows]), "corr_M": corr(c[rows], m[dim][rows]),
               "new_info": incremental(c[rows], x[rows])["new_info_share"],
               "corr_theta": r["corr_theta"], "ratio": r["ratio_vs_nrc"],
               "combo_ratio": combo_ratio(c[rows], W[(cand, dim)][rows], df.iloc[np.flatnonzero(rows)], dim)}
        d = c - x
        row["chg_share_n<=3"] = float((d[rows & (n <= SHORT_MAX)] ** 2).sum() / max((d[rows] ** 2).sum(), 1e-12))
        if cand in ("m", "ebm"):            # M-based: subtract E[(1 - w) cov(M, e | bin)] under each scenario
            idx = np.flatnonzero(rows)
            for col in ("covMe_lower", "covMe_prop"):
                b = bias_per_row(cont[dim], n, col)
                tag = col.split("_")[1]
                row[f"ratio_{tag}"] = corrected_ratio(c[idx], W[(cand, dim)][idx], b[idx], df.iloc[idx], dim)
                row[f"combo_{tag}"] = combo_ratio(c[idx], W[(cand, dim)][idx], df.iloc[idx], dim, bias=b[idx])
        out.append(row)
    return pd.DataFrame(out)


def diagnostics(state) -> None:
    t0 = time.time()
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", "{:.4f}".format)
    print("\n=== kappa tables (train_s; label-free corr(c, theta), own weight = w; ebm on rows not used to fit M,"
          " 'ratio_corrected' = with the lower-bound cov(M, e) correction)")
    for dim in DIMS:
        for cand, tab in state["kappa_tables"][dim].items():
            print(f"[{dim}] {cand:8s} chosen kappa = {state['kappa'][dim][cand]}\n{tab.T.to_string(header=False)}")
    print("\n=== tau2 (Var(theta - prior) per parliament, moments) x kappa")
    for dim in DIMS:
        for cand, t2 in state["tau2"][dim].items():
            print(f"[{dim}] {cand:8s} " + "  ".join(f"{k}={v:.5f}" for k, v in t2.items()))

    # ---------------- test (out-of-sample for M and for the clean prior)
    te = load("test")
    res = transform(te, state)
    mt = {d: res[f"m__{d}"].to_numpy() for d in DIMS}
    n = _hits(te)
    cont_te = {}
    print(f"\n=== contamination of M by the word noise (test, {len(te)} rows; cov(M, e) per n_hits bin) "
          f"[{time.time() - t0:.0f}s]")
    for dim in DIMS:
        cont_te[dim] = contamination(nrc(te, dim), mt[dim], noise_var(te, dim), n, n > 0)
        c = cont_te[dim]
        c["gamma_lower"] = c["covMe_lower"] / c["E_s"]
        c["gamma_prop"] = c["covMe_prop"] / c["E_s"]
        print(f"[{dim}]\n{c.to_string(index=False)}")
    print("\n=== noise-model check (test). A clean predictor P (cov(P, e) = 0 by construction) can explain at most the"
          " signal Var(theta | bin) = Var(x | bin) - E[s | bin] of NRC; explained/signal > 1 => s overstated in that"
          " bin (or P not clean). between_source = share of Var(NRC) due to parliament means")
    for dim in DIMS:
        x, s, P = nrc(te, dim), noise_var(te, dim), res[f"clean__{dim}"].to_numpy()
        src_mean = pd.Series(x).groupby(_src(te)).transform("mean").to_numpy()
        rows = []
        for lo, hi in [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 50), (51, 10 ** 9)]:
            b = (n >= lo) & (n <= hi)
            expl = np.cov(P[b], x[b])[0, 1] ** 2 / P[b].var()
            sig = x[b].var() - s[b].mean()
            rows.append({"bin": f"{lo}-{min(hi, 999)}", "var_x": x[b].var(), "signal": sig, "explained_by_clean": expl,
                         "explained/signal": expl / sig, "mean_x": x[b].mean()})
        print(f"[{dim}] between_source share of Var(NRC) = {src_mean.var() / x.var():.3f}\n"
              f"{pd.DataFrame(rows).to_string(index=False)}")
    cands = {(c, d): res[f"{c}__{d}"].to_numpy() for c in CANDIDATES for d in DIMS}
    tab_te = candidate_table(te, cands, state, np.ones(len(te), bool), cont_te, mt)
    print("\n=== TEST (372,812 rows): corr with NRC, new-information share vs NRC, corr with M, label-free theta "
          "(ratio = expected CCC ratio vs NRC IF y follows theta; ratio_lower/A1/prop = M-based ratios corrected "
          "for cov(M, e) under each scenario)")
    print(tab_te.to_string(index=False))
    print("\n=== corr between candidates on test")
    for dim in DIMS:
        cc = pd.DataFrame({c: res[f"{c}__{dim}"] for c in CANDIDATES}).assign(nrc=nrc(te, dim)).corr()
        print(f"[{dim}]\n{cc.to_string()}")

    # ---------------- train_s (rows not used to fit M; clean prior out-of-fold)
    tr = load("train_s")
    assert (state["ids_train_s"] == tr["id"].to_numpy()).all()
    hold = state["hold_m"]
    rt = transform(tr, state).copy()
    for dim in DIMS:                                   # replace in-sample clean prior by the out-of-fold one
        x, s = nrc(tr, dim), noise_var_fixed(tr, dim, state["pooled"][dim])
        oof = state["oof_clean"][dim].astype(float)
        rt[f"clean__{dim}"] = oof
        rt[f"ebclean__{dim}"] = eb(x, s, oof, state["kappa"][dim]["ebclean"]
                                   * _by_source(tr, state["tau2"][dim]["ebclean"]))[0]
        rt[f"ebcleanbin__{dim}"] = ebcleanbin(tr, dim, state, oof)[0]
    mtr = {d: rt[f"m__{d}"].to_numpy() for d in DIMS}
    ntr = _hits(tr)
    cont_tr = {d: contamination(nrc(tr, d), mtr[d], noise_var(tr, d), ntr, hold & (ntr > 0)) for d in DIMS}
    cands_tr = {(c, d): rt[f"{c}__{d}"].to_numpy() for c in CANDIDATES for d in DIMS}
    tab_tr = candidate_table(tr, cands_tr, state, hold, cont_tr, mtr)
    print(f"\n=== TRAIN_S ({hold.sum()} rows not used to fit M; clean prior out-of-fold) [{time.time() - t0:.0f}s]")
    print(tab_tr.to_string(index=False))

    # ---------------- per-parliament ratio (test) for the clean candidates
    print("\n=== label-free ratio vs NRC by parliament (test)")
    W = own_weights(te, state, n)
    rows = []
    for k in SOURCES:
        r = (te["source"].to_numpy() == k)
        for cand in ("ebpar", "short", "ebbin", "ebclean", "ebcleanbin", "clean"):
            for dim in DIMS:
                rows.append({"source": k, "cand": cand, "dim": dim,
                             "ratio": _theta(cands[(cand, dim)], te, dim, W[(cand, dim)], r)["ratio_vs_nrc"],
                             "combo": combo_ratio(cands[(cand, dim)][r], W[(cand, dim)][r], te.iloc[np.flatnonzero(r)],
                                                  dim)})
    print(pd.DataFrame(rows).pivot_table(index=["cand", "dim"], columns="source", values=["ratio", "combo"]).to_string())

    # ---------------- 10k live-check timing
    sa = pd.read_parquet(DATA / "sample_x_test.parquet")
    sa["id"] = sa["id"].astype("int64")
    sa["source"] = sa["source"].astype(str)
    sa["year"] = pd.to_datetime(sa["date"], errors="coerce").dt.year.astype("float32")
    sa["n_hits"] = np.expm1(sa["nrc_hit_count_log"].astype("float64")).round().astype("float32")
    t1 = time.time()
    out = transform(sa, {k: v for k, v in state.items() if k != "_memo"})
    print(f"\n=== transform on the 10k sample: {time.time() - t1:.1f}s, NaN: {int(out.isna().sum().sum())}")
    sub = transform(sa.iloc[:5000], {k: v for k, v in state.items() if k != "_memo"})
    print("row-independence (first 5k rows alone vs inside 10k): max abs diff",
          float((sub.to_numpy() - out.iloc[:5000].to_numpy()).__abs__().max()))
    print(f"total diagnostics {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refit", action="store_true", help="rebuild models/denoise/state.joblib")
    ap.add_argument("--patch", action="store_true",
                    help="keep the fitted models, recompute everything that depends on the noise model")
    args = ap.parse_args()
    if args.patch and STATE.exists() and not args.refit:
        st = joblib.load(STATE)
        tr = load("train_s")
        assert (st["ids_train_s"] == tr["id"].to_numpy()).all()
        calibrate(tr, st, m_values(tr, st))
        joblib.dump({k: v for k, v in st.items() if k != "_memo"}, STATE)
        print(f"recalibrated {STATE.relative_to(ROOT)} (models kept, noise model = common.noise_var)")
    elif args.refit or not STATE.exists():
        st = build_state(load("train_s"))
        DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({k: v for k, v in st.items() if k != "_memo"}, STATE)
        print(f"saved {STATE.relative_to(ROOT)}")
    diagnostics(joblib.load(STATE))


if __name__ == "__main__":
    main()
