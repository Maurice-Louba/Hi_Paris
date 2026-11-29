# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Family 'text': text models trained from scratch on clean_text, with the NRC means as the only teacher.

Hypothesis. The instrument behind the target reads every word of each chunk, not only the NRC lexicon
words. A linear text model trained from scratch to reproduce NRC on reliable speeches extends the lexicon to
every word and bigram ("pas bon", "très bien", "hon. Friend") and depends less on which few lexicon words a
short speech happens to contain. For French speeches the provided NRC was computed on an English machine
translation (fam_construct): a French model trained on the French clean_text re-reads the original words.
No pre-trained model, no label: hashed n-grams of the provided clean_text, NRC means of train speeches as
the regression target.

Candidates (columns <cand>__V / <cand>__A). Unless stated otherwise each one is CENTRED WITHIN PARLIAMENT
(frozen train_s out-of-fold parliament means removed, global NRC mean added back), so a leaderboard slot
measures within-parliament information only (parliament levels are the job of fam_groups):
  ridgel  main candidate. Hashed TF-IDF word 1-2-grams, one Ridge per language (French rows / English rows,
          own IDF, own penalty chosen out of fold), fitted on NRC means of reliable speeches (n_hits >= 10)
          with weights 1 / (c + s_i), s_i = sampling variance of the speech's NRC mean. Does not read the
          speech's own NRC value, but reads the same words (its errors are not independent of NRC's).
  ridge   the same with one joint model for both languages (alpha = 1): kept as a reference for ridgel.
  eb      empirical-Bayes blend w NRC + (1 - w) ridgel (not centred), w = c / (c + beta s_i), (c, beta)
          fitted on out-of-fold residuals E[(NRC - ridgel)^2] = c + beta s of reliable speeches.
  lsa     Ridge on 64 LSA axes (TruncatedSVD of the TF-IDF): topic-level expected NRC.
  expand  lexicon expansion within parliament: each n-gram's value = reliability-weighted mean of the
          parliament-centred NRC of the training speeches containing it, shrunk to 0; speech score =
          TF-IDF-weighted mean of its n-grams' values (within parliament by construction).
  exclam  (A only) exclamatory content: Ridge predicting the share of '!' sentences of French speeches from
          their words (punctuation is not a token); constant for English speeches ('!' is almost never
          transcribed in Hansard / Congressional Record).
Built and rejected during screening (not exposed here; numbers in the __main__ log of the session):
  * the word Ridge trained on all speeches (n_hits >= 1): reproduces the realized lexicon words of short
    speeches (corr 0.82-0.87 with NRC), i.e. NRC again;
  * French char_wb 3-5-gram Ridge: corr 0.90-0.92 with the French word Ridge on test, +0.02-0.03 R2 for
    NRC on reliable French speeches, 4x the hashing time (21 s / 10k rows) and 8x the fit time;
  * hand-made arousal cues from the text (interjection lists, word repetitions, '!' tokens, capitals):
    French interjection density correlates 0.77 with the provided exclamation_density, '!' counts 0.99,
    capitals are mostly US speaker tags ("Mr. HYDE."), repetitions mostly function words; the provided
    punctuation features (used by fam_nonlex / fam_construct) already carry them.

Every transform is row-wise (fixed hashing, IDF, coefficients, centring offsets and pooled noise variances
learnt on train_s): a speech's score does not depend on the other rows scored with it. The ids of
data/sample_x_test.parquet (the 10k live-check file, made of TRAIN rows) are excluded from every fit, so the
live run scores them out of sample, like the test rows.
The fitted state is persisted in models/text/state.joblib (fit from scratch ~6 min, 2 threads) and reloaded.

Usage:
    python -m src.hypotheses.fam_text          # fit (or reload) + label-free diagnostics on the test set
"""
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from .common import CACHE, DATA, DIMS, ROOT, SEED, SOURCES, corr, incremental, load, nrc

NEEDS_TEXT = True
VERSION = 2
MODEL_DIR = ROOT / "models" / "text"
STATE_PATH = MODEL_DIR / "state.joblib"
OOF_PATH = MODEL_DIR / "oof_train_s.npz"
FEAT_DIR = CACHE / "text"                    # hashed counts of the full cached splits (derived cache)
N_FEATURES = 2 ** 20
MIN_HITS = 10                                # "reliable" speeches used as teachers
ALPHA = 1.0                                  # Ridge penalty of the joint model (TF-IDF rows are l2-normalised)
ALPHAS = (0.5, 1.0, 2.0)                     # per-language penalty grid (chosen out of fold)
MISFIT = 0.4                                 # assumed text-model misfit variance, share of Var(theta)
N_LSA = 64
LSA_MIN_DF = 20                              # hashed n-grams kept for the SVD
PRIOR_EXPAND = 20.0                          # prior weight (in mean training weights) of the global mean
FRENCH = ("assemblee", "senat")
LANGS = ("fr", "en")
M0 = 3.0                                     # prior strength (words) of the pooled word variance
CENTRED = ("ridgel", "ridge", "lsa", "exclam")

DESCRIPTIONS = {
    "ridgel": "per-language (FR / EN) hashed TF-IDF word 1-2-gram Ridge trained to reproduce NRC on reliable "
              "speeches, centred within parliament: NRC extended to every word and bigram, French re-read in "
              "French (does not read the speech's own NRC value)",
    "ridge": "same as ridgel with one joint model for both languages (reference)",
    "eb": "empirical-Bayes denoised NRC: w NRC + (1 - w) ridgel with w = c / (c + beta s_i) from the "
          "speech's sampling noise",
    "lsa": "Ridge on 64 LSA axes of the word TF-IDF, centred within parliament: topic-level expected NRC",
    "expand": "lexicon expansion within parliament: n-gram values = reliability-weighted mean of the "
              "parliament-centred NRC of the speeches containing them; speech = TF-IDF-weighted mean",
    "exclam": "(arousal) exclamatory content of French speeches: words predicting the share of '!' "
              "sentences, centred within parliament; constant for English speeches",
}


# ------------------------------------------------------------------ features
def vectorizer() -> HashingVectorizer:
    return HashingVectorizer(n_features=N_FEATURES, ngram_range=(1, 2), alternate_sign=False, norm=None,
                             lowercase=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b",
                             dtype=np.float32)


def counts(df: pd.DataFrame, cache_name: str | None = None) -> sparse.csr_matrix:
    """Hashed word 1-2-gram counts of df.clean_text; reuses data/cache/text/Xw_<cache_name>.npz when its
    ids match df's (the full cached splits), otherwise hashes the text."""
    if cache_name:
        p, pid = FEAT_DIR / f"Xw_{cache_name}.npz", FEAT_DIR / f"ids_{cache_name}.npy"
        if p.exists() and pid.exists():
            ids = np.load(pid)
            if len(ids) == len(df) and (ids == df["id"].to_numpy("int64")).all():
                return sparse.load_npz(p).tocsr()
    X = vectorizer().transform(df["clean_text"].fillna("").astype(str).tolist()).tocsr()
    if cache_name:
        FEAT_DIR.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(FEAT_DIR / f"Xw_{cache_name}.npz", X)
        np.save(FEAT_DIR / f"ids_{cache_name}.npy", df["id"].to_numpy("int64"))
    return X


def idf_of(Xc: sparse.csr_matrix) -> np.ndarray:
    N = Xc.shape[0]
    dfreq = np.bincount(Xc.indices, minlength=N_FEATURES)
    return (np.log((1 + N) / (1 + dfreq)) + 1).astype(np.float32)


def tfidf(Xc: sparse.csr_matrix, idf: np.ndarray, norm: str = "l2") -> sparse.csr_matrix:
    """Sublinear TF x IDF (IDF learnt on train_s), rows normalised (l2, or l1 = weighted mean)."""
    X = Xc.copy()
    X.data = 1.0 + np.log(X.data)
    X = (X @ sparse.diags(idf.astype(np.float32))).tocsr()
    return normalize(X, norm=norm, copy=False).astype(np.float32)


def hits(df: pd.DataFrame) -> np.ndarray:
    if "n_hits" in df:
        return df["n_hits"].to_numpy(float)
    return np.expm1(df["nrc_hit_count_log"].to_numpy(float)).round()


def language(df: pd.DataFrame) -> np.ndarray:
    """'fr' for the French parliaments, 'en' otherwise."""
    return np.where(df["source"].astype(str).isin(FRENCH).to_numpy(), "fr", "en")


def pooled_word_var(df: pd.DataFrame, dim: str) -> dict:
    """Per-parliament pooled unbiased word variance (nrc_<dim>_std is a population std, see common)."""
    n = hits(df)
    ss = n * df[f"nrc_{dim}_std"].to_numpy(float) ** 2
    multi = n >= 2
    src = df["source"].astype(str).to_numpy()
    num = pd.Series(np.where(multi, ss, 0.0)).groupby(src).sum()
    den = pd.Series(np.where(multi, n - 1, 0.0)).groupby(src).sum()
    return (num / den).to_dict()


def noise_var_fixed(df: pd.DataFrame, dim: str, pooled: dict) -> np.ndarray:
    """Sampling variance of the speech's NRC mean, same formula as common.noise_var but with the pooled
    word variance frozen on train_s, so that a speech's value does not depend on the other scored rows."""
    n = hits(df)
    ss = n * df[f"nrc_{dim}_std"].to_numpy(float) ** 2
    pool = df["source"].astype(str).map(pooled).fillna(np.mean(list(pooled.values()))).to_numpy(float)
    w2 = (ss + M0 * pool) / ((n - 1).clip(0) + M0)
    return w2 / np.where(n > 0, n, np.nan)


EDGES = [1, 2, 3, 4, 6, 9, 13, 19, 28, 41, 61, 91, 141, 10_000]   # n_hits bins


def eb_params(x, T, s, n, src) -> tuple[float, float]:
    """(c, beta) of E[(NRC - T)^2] = c + beta s, fitted on (parliament, n_hits bin) cell means of the
    reliable speeches (n_hits >= MIN_HITS; very short speeches make the line meaningless). beta < 1 means
    T reproduces part of NRC's own sampling noise (same realized words)."""
    ok = (n >= MIN_HITS) & ~np.isnan(s)
    d = pd.DataFrame({"src": src[ok], "b": pd.cut(n[ok], EDGES, right=False, labels=False),
                      "r2": (x[ok] - T[ok]) ** 2, "s": s[ok]})
    g = d.groupby(["src", "b"]).agg(r2=("r2", "mean"), s=("s", "mean"), N=("s", "size"))
    beta, c = np.polyfit(g["s"], g["r2"], 1, w=np.sqrt(g["N"]))
    return max(float(c), 1e-5), max(float(beta), 0.05)


def excl_share(texts: pd.Series) -> np.ndarray:
    """Share of sentences ending with '!' (sentence = run of text closed by . ! ? or …)."""
    t = texts.fillna("").astype(str)
    n_sent = t.str.count(r"[.!?…]+").to_numpy(float).clip(1, None)
    return t.str.count(r"!+").to_numpy(float) / n_sent


def live_ids() -> set:
    """Ids of the 10k live-check file (train rows): excluded from every fit."""
    p = DATA / "sample_x_test.parquet"
    return set(pd.read_parquet(p, columns=["id"])["id"].astype("int64")) if p.exists() else set()


# ------------------------------------------------------------------ fit
def _ridge(X, y, w, rows, alpha=ALPHA):
    ww = w[rows] / w[rows].mean()
    m = Ridge(alpha=alpha, solver="sparse_cg" if sparse.issparse(X) else "auto", random_state=SEED)
    m.fit(X[rows], y[rows], sample_weight=ww)
    return m.coef_.astype(np.float32), float(m.intercept_)


def _wcorr(a, b, w) -> float:
    w = w / w.sum()
    da, db = a - (w * a).sum(), b - (w * b).sum()
    return float((w * da * db).sum() / np.sqrt((w * da ** 2).sum() * (w * db ** 2).sum()))


def _expand_values(B, yc, w, rows):
    """n-gram values = shrunk weighted mean of the (parliament-centred) NRC of the speeches containing it."""
    ww = w[rows] / w[rows].mean()
    num = B[rows].T @ (ww * yc[rows])
    den = B[rows].T @ ww
    return (num / (den + PRIOR_EXPAND)).astype(np.float32)


def _offsets(v, src, target_mean) -> dict:
    """Within-parliament centring constants: parliament mean of v minus the global NRC mean (frozen)."""
    return {s: float(m - target_mean) for s, m in pd.Series(v).groupby(src).mean().items()}


def _center(v, src, offs: dict) -> np.ndarray:
    default = float(np.mean(list(offs.values())))
    return v - pd.Series(src).map(offs).fillna(default).to_numpy(float)


def _fit(train: pd.DataFrame, verbose: bool = True) -> tuple[dict, dict]:
    t0 = time.time()
    log = (lambda *a: print(*a, f"({time.time() - t0:.0f}s)", flush=True)) if verbose else (lambda *a: None)
    Xc = counts(train, "train_s")
    keep = ~train["id"].astype("int64").isin(live_ids()).to_numpy()
    train = train.loc[keep].reset_index(drop=True)
    Xc = Xc[np.flatnonzero(keep)]
    n = hits(train)
    src = train["source"].astype(str).to_numpy()
    lang = language(train)
    N = Xc.shape[0]
    idf = idf_of(Xc)
    X = tfidf(Xc, idf)
    X1 = tfidf(Xc, idf, norm="l1")
    B = Xc.copy()
    B.data[:] = 1.0
    XL = {}
    state = {"version": VERSION, "n_train": int(N), "n_excluded": int((~keep).sum()), "idf": idf,
             "lang": {lg: {"idf": None, "ridge": {}, "alpha": {}, "fit_corr": {}} for lg in LANGS},
             "pooled": {}, "ridge": {}, "eb": {}, "lsa": {}, "expand": {}, "expand_off": {}, "expand_clip": {},
             "mean": {}, "center": {c: {} for c in CENTRED}}
    for lg in LANGS:
        rows = np.flatnonzero(lang == lg)
        state["lang"][lg]["idf"] = idf_of(Xc[rows])
        XL[lg] = (rows, tfidf(Xc[rows], state["lang"][lg]["idf"]))
    log("features", X.shape, X.nnz, f"(excluded {state['n_excluded']} live-check rows)")
    fold = np.random.default_rng(SEED).integers(0, 2, N)
    oof = {}

    # LSA axes (unsupervised: fitted on every train_s speech, no NRC involved)
    dfreq = np.bincount(Xc.indices, minlength=N_FEATURES)
    cols = np.flatnonzero(dfreq >= LSA_MIN_DF)
    svd = TruncatedSVD(n_components=N_LSA, n_iter=4, random_state=SEED).fit(X[:, cols])
    Z = svd.transform(X[:, cols]).astype(np.float32)
    state["lsa_cols"], state["svd"] = cols, svd
    log("LSA", len(cols), "columns")

    for dim in DIMS:
        x = nrc(train, dim)
        state["pooled"][dim] = pooled_word_var(train, dim)
        s = noise_var_fixed(train, dim, state["pooled"][dim])
        rel = n >= MIN_HITS
        var_t = x[n > 0].var() - np.nanmean(s)
        w = 1.0 / (MISFIT * var_t + np.nan_to_num(s, nan=np.inf))
        ybar = float(np.average(x[rel], weights=w[rel]))
        nrc_mean = float(x.mean())
        src_mean = pd.Series(x[rel]).groupby(src[rel]).mean()       # parliament means (reliable speeches)
        yc = x - pd.Series(src).map(src_mean).to_numpy(float)       # expansion works within parliament
        state["mean"][dim] = ybar

        # per-language Ridge: penalty chosen on fold 0 (trained on fold 1), then 2-fold out-of-fold predictions
        TL = np.empty(N)
        for lg in LANGS:
            rows, XX = XL[lg]
            xl, sl, nl, fl = x[rows], s[rows], n[rows], fold[rows]
            var_tl = xl[nl > 0].var() - np.nanmean(sl)
            wl = 1.0 / (MISFIT * var_tl + np.nan_to_num(sl, nan=np.inf))
            rl = nl >= MIN_HITS
            ev = rl & (fl == 0)
            preds = {}
            for a in ALPHAS:
                c, b = _ridge(XX, xl, wl, rl & (fl == 1), a)
                preds[a] = XX[fl == 0] @ c + b
            score = {a: _wcorr(p[rl[fl == 0]], xl[ev], wl[ev]) for a, p in preds.items()}
            a_best = max(score, key=score.get)
            T = np.empty(len(rows))
            T[fl == 0] = preds[a_best]
            c, b = _ridge(XX, xl, wl, rl & (fl == 0), a_best)
            T[fl == 1] = XX[fl == 1] @ c + b
            TL[rows] = T
            state["lang"][lg]["ridge"][dim] = _ridge(XX, xl, wl, rl, a_best)
            state["lang"][lg]["alpha"][dim] = float(a_best)
            state["lang"][lg]["fit_corr"][dim] = {str(a): round(v, 4) for a, v in score.items()}
            log(f"[{dim}] ridgel {lg}: held-out weighted corr with NRC (reliable) {state['lang'][lg]['fit_corr'][dim]}"
                f" -> alpha {a_best}")

        # joint Ridge, LSA Ridge and lexicon expansion, 2-fold out of fold
        T, L, E = np.empty(N), np.empty(N), np.empty(N)
        for f in (0, 1):
            trn, te = rel & (fold != f), fold == f
            c, b = _ridge(X, x, w, trn)
            T[te] = X[te] @ c + b
            c, b = _ridge(Z, x, w, trn)
            L[te] = Z[te] @ c + b
            E[te] = ybar + X1[te] @ _expand_values(B, yc, w, trn)
        state["ridge"][dim] = _ridge(X, x, w, rel)
        state["lsa"][dim] = _ridge(Z, x, w, rel)
        state["expand"][dim] = _expand_values(B, yc, w, rel)
        # expansion: frozen parliament offsets (TF-IDF weighting re-creates a between-parliament component)
        # and winsorisation bounds (single rare n-grams give heavy tails), both on train_s
        state["expand_off"][dim] = pd.Series(X1 @ state["expand"][dim]).groupby(src).mean().to_dict()
        e_in = ybar + X1 @ state["expand"][dim] - pd.Series(src).map(state["expand_off"][dim]).to_numpy(float)
        state["expand_clip"][dim] = tuple(float(q) for q in np.quantile(e_in, [0.005, 0.995]))
        E -= pd.Series(E).groupby(src).transform("mean").to_numpy() - ybar   # same centring, out of fold
        E = np.clip(E, *state["expand_clip"][dim])
        # empirical-Bayes weight of the speech's own NRC: E[(NRC - ridgel)^2] = c + beta s (out of fold)
        state["eb"][dim] = eb_params(x, TL, s, n, src)
        cc, beta = state["eb"][dim]
        wb = np.where(n > 0, cc / (cc + beta * np.nan_to_num(s)), 0.0)
        # within-parliament centring constants from the out-of-fold predictions
        for cand, v in (("ridgel", TL), ("ridge", T), ("lsa", L)):
            state["center"][cand][dim] = _offsets(v, src, nrc_mean)
        oof.update({f"ridgel__{dim}": _center(TL, src, state["center"]["ridgel"][dim]),
                    f"ridge__{dim}": _center(T, src, state["center"]["ridge"][dim]),
                    f"lsa__{dim}": _center(L, src, state["center"]["lsa"][dim]), f"expand__{dim}": E,
                    f"eb__{dim}": wb * x + (1 - wb) * TL, f"eb_w__{dim}": wb})
        log(f"[{dim}] ridge/lsa/expand fitted; eb c={cc:.2e} beta={beta:.2f}")

    # exclamatory content, learnt on French speeches only (no NRC involved)
    fr = lang == "fr"
    ex = excl_share(train["clean_text"])
    state["exclam"] = _ridge(X, ex, np.ones(N), fr)
    state["exclam_const"] = float(ex[fr].mean())
    raw = np.where(fr, X @ state["exclam"][0] + state["exclam"][1], state["exclam_const"])
    state["center"]["exclam"]["A"] = _offsets(raw, src, float(nrc(train, "A").mean()))
    oof["exclam__A"] = _center(raw, src, state["center"]["exclam"]["A"])
    log("exclam fitted (in-sample on French rows)")
    oof["ids"] = train["id"].to_numpy("int64")
    return state, oof


def fit(train: pd.DataFrame) -> dict:
    if STATE_PATH.exists():
        state = joblib.load(STATE_PATH)
        if state.get("version") == VERSION:
            return state
    state, oof = _fit(train)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(state, STATE_PATH)
    np.savez_compressed(OOF_PATH, **oof)
    return state


# ------------------------------------------------------------------ transform
def raw_ridgel(df: pd.DataFrame, Xc: sparse.csr_matrix, state: dict) -> dict:
    """Per-language Ridge predictions before centring, {dim: vector}."""
    lang = language(df)
    out = {dim: np.empty(len(df)) for dim in DIMS}
    for lg in LANGS:
        rows = np.flatnonzero(lang == lg)
        if len(rows):
            XX = tfidf(Xc[rows], state["lang"][lg]["idf"])
            for dim in DIMS:
                c, b = state["lang"][lg]["ridge"][dim]
                out[dim][rows] = XX @ c + b
    return out


def transform_counts(df: pd.DataFrame, Xc: sparse.csr_matrix, state: dict) -> pd.DataFrame:
    X = tfidf(Xc, state["idf"])
    X1 = tfidf(Xc, state["idf"], norm="l1")
    Z = state["svd"].transform(X[:, state["lsa_cols"]])
    n = hits(df)
    src = df["source"].astype(str).to_numpy()
    cen = state["center"]
    RL = raw_ridgel(df, Xc, state)
    out = {}
    for dim in DIMS:
        TL = RL[dim]
        out[f"ridgel__{dim}"] = _center(TL, src, cen["ridgel"][dim])
        c, b = state["ridge"][dim]
        out[f"ridge__{dim}"] = _center(X @ c + b, src, cen["ridge"][dim])
        c, b = state["lsa"][dim]
        out[f"lsa__{dim}"] = _center(Z @ c + b, src, cen["lsa"][dim])
        off = pd.Series(src).map(state["expand_off"][dim]).fillna(0.0).to_numpy(float)
        out[f"expand__{dim}"] = np.clip(state["mean"][dim] + X1 @ state["expand"][dim] - off,
                                        *state["expand_clip"][dim])
        s = noise_var_fixed(df, dim, state["pooled"][dim])
        cc, beta = state["eb"][dim]
        w = np.where(n > 0, cc / (cc + beta * np.nan_to_num(s)), 0.0)
        out[f"eb__{dim}"] = w * nrc(df, dim) + (1 - w) * TL
    fr = language(df) == "fr"
    c, b = state["exclam"]
    out["exclam__A"] = _center(np.where(fr, X @ c + b, state["exclam_const"]), src, cen["exclam"]["A"])
    return pd.DataFrame(out, index=df.index).astype(float)


def transform(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    return transform_counts(df, counts(df), state)


# ------------------------------------------------------------------ diagnostics
def _m_predictions(test: pd.DataFrame) -> dict:
    """Non-lexical LightGBM M (models/unsupervised_raw.joblib) on the test set, cached."""
    p = FEAT_DIR / "m_test.npz"
    if p.exists():
        z = np.load(p)
        if len(z["V"]) == len(test):
            return {d: z[d] for d in DIMS}
    import sys
    import __main__
    sys.path.insert(0, str(ROOT / "src"))
    import unsupervised as U                       # the pickle refers to __main__.Composite
    __main__.Composite = U.Composite
    art = joblib.load(ROOT / "models" / "unsupervised_raw.joblib")
    out = {}
    for d in DIMS:
        m = art[d]["model"]
        fn = m.feature_name_
        Xm = test[[f for f in fn if f != "source_cat"]].copy()
        Xm["source_cat"] = pd.Categorical(test["source"].astype(str), categories=SOURCES)
        out[d] = m.predict(Xm[fn], num_threads=2)
    np.savez(p, **out)
    return out


BINS = {"n1": (1, 2), "n2_3": (2, 4), "n4_9": (4, 10), "n10_49": (10, 50), "n50p": (50, 10 ** 9)}


def _between_share(c, src):
    c = pd.Series(np.asarray(c, float))
    return float(c.groupby(src).transform("mean").var() / c.var())


def _dummies(src):
    return [(src == s).astype(float) for s in SOURCES[1:]]


def diagnostics(c, x, n, src, s, M, extra=None) -> dict:
    """Label-free test-set diagnostics of one candidate c against the provided NRC mean x."""
    fr = np.isin(src, FRENCH)
    inc = incremental(c, x)
    resid = inc["resid"]
    d = {"corr_nrc": corr(c, x), "corr_nrc_FR": corr(c[fr], x[fr]), "corr_nrc_EN": corr(c[~fr], x[~fr])}
    for k, (lo, hi) in BINS.items():
        m = (n >= lo) & (n < hi)
        d[f"corr_nrc_{k}"] = corr(c[m], x[m])
    d["new_info"] = inc["new_info_share"]
    d["new_info_within"] = incremental(c, [x] + _dummies(src))["new_info_share"]
    d["corr_M"] = corr(c, M)
    d["new_info_vs_nrc_M"] = incremental(c, [x, M])["new_info_share"]
    d["between_share"] = _between_share(c, src)
    # where the new information sits: share of the residual variance (on NRC) from French rows / short speeches
    r2 = (resid - resid.mean()) ** 2
    d["resid_share_FR"] = float(r2[fr].sum() / r2.sum())
    d["resid_share_n<=3"] = float(r2[n <= 3].sum() / r2.sum())
    d["rows_share_n<=3"] = float(np.mean(n <= 3))
    # short-speech behaviour: dispersion of short vs long speeches, relative to NRC's (1 = like NRC, < 1 = shrinks)
    sh, lg = (n >= 1) & (n <= 3), n >= 10
    d["short_dispersion_vs_nrc"] = float((c[sh].std() / c[lg].std()) / (x[sh].std() / x[lg].std()))
    # contamination lower bound: inside a bin, a predictor independent of NRC's sampling noise e leaves at
    # least Var(e) = E[s] of residual variance; below that, it reproduces >= 1 - ratio of e (same words)
    for k, (lo, hi) in BINS.items():
        m = (n >= lo) & (n < hi) & ~np.isnan(s)
        b, a = np.polyfit(c[m], x[m], 1)
        ratio = float(np.mean((x[m] - a - b * c[m]) ** 2) / np.mean(s[m]))
        d[f"noise_reproduced_lb_{k}"] = max(0.0, 1.0 - ratio)
    for k, v in (extra or {}).items():
        d[k] = corr(c[fr], v[fr]) if k.endswith("_FR") else corr(c, v)
    return d


def main():
    t0 = time.time()
    state = fit(load("train_s", text=True))
    print(f"state ready ({time.time() - t0:.0f}s): {state['n_train']:,} train_s rows, "
          f"{state['n_excluded']} live-check rows excluded")
    for lg in LANGS:
        print(f"  ridgel {lg}: alpha {state['lang'][lg]['alpha']}; held-out weighted corr with NRC on reliable "
              f"speeches by alpha {state['lang'][lg]['fit_corr']}")
    print(f"  eb (c, beta): {state['eb']}")

    test = load("test", text=False)
    M = _m_predictions(test)
    t1 = time.time()
    out = transform_counts(test, counts(test, "test"), state)
    print(f"\n== test ({len(test):,} rows; transform from cached counts {time.time() - t1:.0f}s)")
    n = test["n_hits"].to_numpy()
    src = test["source"].astype(str).to_numpy()
    summary = {}
    for dim in DIMS:
        x = nrc(test, dim)
        s = noise_var_fixed(test, dim, state["pooled"][dim])
        print(f"\n [{dim}] NRC: between-parliament share {_between_share(x, src):.3f}; corr(NRC, M) "
              f"{corr(x, M[dim]):.3f}; E[s] / Var(NRC) = {np.nanmean(s) / x[n > 0].var():.3f}")
        extra = {}
        if dim == "A":
            extra = {"corr_excl_sentence_frac_FR": test["native_exclamation_sentence_fraction"].to_numpy(float),
                     "corr_excl_density_FR": test["exclamation_density"].to_numpy(float)}
        extra["corr_log_n_words"] = test["log_n_words"].to_numpy(float)
        for col in [c for c in out.columns if c.endswith(f"__{dim}")]:
            d = diagnostics(out[col].to_numpy(), x, n, src, s, M[dim], extra)
            if not col.startswith(("ridgel", "eb")):
                d["new_info_vs_nrc_ridgel"] = incremental(out[col].to_numpy(),
                                                          [x, out[f"ridgel__{dim}"].to_numpy()])["new_info_share"]
            summary[col] = d
            print(f"  {col:10s} " + " ".join(f"{k}={v:.3f}" for k, v in d.items()))
        cols = [c for c in out.columns if c.endswith(f"__{dim}")]
        print(f"  correlation matrix [{dim}] (with NRC):")
        print(pd.concat([out[cols], pd.Series(x, name="NRC")], axis=1).corr().round(3).to_string())
        # partial correlations between candidates' NRC residuals (what an orth slot of each would measure)
        R = pd.DataFrame({c: incremental(out[c].to_numpy(), x)["resid"] for c in cols})
        print(f"  correlation of the NRC residuals [{dim}]:")
        print(R.corr().round(3).to_string())

    tt = load("test", text=True).iloc[:10_000]
    t2 = time.time()
    transform(tt, state)
    print(f"\ntransform on 10 000 rows from raw text: {time.time() - t2:.1f}s; total {time.time() - t0:.0f}s")
    return summary


if __name__ == "__main__":
    main()
