# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Shared helpers for task-1 hypothesis testing (no labels: the leaderboard is the only feedback).

Cache (built once by `python -m src.hypotheses.common`, ~1 min, gitignored under data/cache/):
    train_s.parquet       200 000 train speeches, 50 000 per parliament (the test is balanced too),
                          all numeric features + id, source, year, n_hits
    train_s_text.parquet  id, clean_text for the same rows
    test.parquet          all 372 812 test speeches, same columns (no text)
    test_text.parquet     id, clean_text

Facts established on the leaderboard (see JOURNAL.md 4.6-4.8):
    #1 2*NRC-1 -> CCC 0.06 (V) / 0.01 (A);  #2 raw NRC -> 0.27 / 0.13;  #3 NRC stretched (SCALE3) -> pending.
    => target on the raw NRC scale; rho(NRC_V, y) ~ 0.32-0.39, rho(NRC_A, y) ~ 0.15-0.21.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CACHE = DATA / "cache"
SEED = 42
DIMS = ("V", "A")
TARGETS = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
TEXT_COLS = ["id", "clean_text", "date", "source"]

# Scale of submission #3 = raw NRC stretched around its test mean (x1.75 V, x1.5 A).
NRC_TEST = {"V": (0.5640, 0.0739), "A": (0.4593, 0.0565)}        # mean, std of raw NRC on test
SCALE3 = {"V": (0.5640, 1.75 * 0.0739), "A": (0.4593, 1.5 * 0.0565)}


# ------------------------------------------------------------------ data
def build_cache(per_source: int = 50_000) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for split, src in (("train_s", "train.parquet"), ("test", "test.parquet")):
        df = pd.read_parquet(DATA / src)
        if split == "train_s":
            df = (df.groupby("source", group_keys=False)
                    .sample(n=per_source, random_state=SEED).reset_index(drop=True))
        df["id"] = df["id"].astype("int64")
        df["source"] = df["source"].astype(str)
        df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year.astype("float32")
        df["n_hits"] = np.expm1(df["nrc_hit_count_log"].astype("float64")).round().astype("float32")
        df[["id", "clean_text"]].to_parquet(CACHE / f"{split}_text.parquet", index=False)
        df.drop(columns=["clean_text", "date"]).to_parquet(CACHE / f"{split}.parquet", index=False)
        print(f"{split}: {df.shape}")


def load(split: str, columns: list | None = None, text: bool = False) -> pd.DataFrame:
    """split = 'train_s' (200k balanced train sample) or 'test' (full test). Row order is stable."""
    df = pd.read_parquet(CACHE / f"{split}.parquet", columns=columns)
    if text:
        t = pd.read_parquet(CACHE / f"{split}_text.parquet")
        assert (t["id"].to_numpy() == pd.read_parquet(CACHE / f"{split}.parquet", columns=["id"])["id"].to_numpy()).all()
        df["clean_text"] = t["clean_text"].to_numpy()
    return df


def nrc(df: pd.DataFrame, dim: str) -> np.ndarray:
    """Raw NRC mean as provided (0.5 when the speech has no lexicon hit)."""
    return df[f"nrc_{dim}_mean"].to_numpy(float)


# ------------------------------------------------------------------ transforms / metric
def ccc(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    cov = ((a - a.mean()) * (b - b.mean())).mean()
    return float(2 * cov / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def corr(a, b) -> float:
    return float(np.corrcoef(np.asarray(a, float), np.asarray(b, float))[0, 1])


def standardize(x) -> np.ndarray:
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def rank_gauss(x) -> np.ndarray:
    """Normal scores by rank (robust to heavy tails; ties share a score)."""
    r = rankdata(np.asarray(x, float), method="average")
    return ndtri((r - 0.5) / len(r))


def to_scale(z, mean: float, std: float) -> np.ndarray:
    """Exact mean / std, clipped to [-1, 1] (target range announced by the organisers)."""
    return np.clip(mean + std * standardize(z), -1, 1)


# ------------------------------------------------------------------ label-free diagnostics
def noise_var(df: pd.DataFrame, dim: str) -> np.ndarray:
    """Sampling variance of the speech's NRC mean around its latent lexical level theta.

    s_i = word-level variance / n_i. The word-level variance is the speech's own unbiased variance,
    shrunk towards the parliament's pooled value (needed for n = 1 where the std is 0).
    The provided nrc_<dim>_std is a POPULATION std (ddof=0: std = range/2 for every 2-word speech,
    checked on 7,866 speeches), so (n-1) * unbiased variance = n * std^2.
    NaN for speeches without lexicon hit.
    """
    n = df["n_hits"].to_numpy(float)
    ss = n * df[f"nrc_{dim}_std"].to_numpy(float) ** 2          # sum of squared deviations
    dof = (n - 1).clip(0)
    src = df["source"].to_numpy()
    multi = n >= 2
    pooled = (pd.Series(np.where(multi, ss, 0.0)).groupby(src).transform("sum")
              / pd.Series(np.where(multi, dof, 0.0)).groupby(src).transform("sum")).to_numpy()
    m0 = 3.0                                   # prior strength (in degrees of freedom) of the pooled variance
    w2 = (ss + m0 * pooled) / (dof + m0)
    out = w2 / np.where(n > 0, n, np.nan)
    return out


def theta_report(c, df: pd.DataFrame, dim: str, own_weight=0.0) -> dict:
    """Label-free estimate of corr(c, theta), theta = latent lexical level that NRC measures with noise.

    Model: NRC_i = theta_i + e_i, Var(e_i) = s_i (noise_var). If c uses the speech's own NRC value with
    per-row weight w_i (dc/dNRC_i; 0 if c ignores it), cov(c, e) = E[w s]. Then
    cov(c, theta) = cov(c, NRC) - E[w s] and Var(theta) = Var(NRC) - E[s].
    `ratio_vs_nrc` = corr(c, theta) / corr(NRC, theta): the expected CCC ratio vs NRC on the leaderboard
    IF the target follows theta (not the word-sampling noise). Speeches without hit are excluded.
    """
    x, c = nrc(df, dim), np.asarray(c, float)
    s = noise_var(df, dim)
    ok = ~np.isnan(s)
    x, c, s = x[ok], c[ok], s[ok]
    w = np.broadcast_to(np.asarray(own_weight, float), ok.shape)[ok] if np.ndim(own_weight) else own_weight
    var_t = x.var() - s.mean()
    cov_ct = np.cov(c, x)[0, 1] - np.mean(w * s)
    cov_xt = x.var() - s.mean()
    r_ct = cov_ct / np.sqrt(c.var() * var_t)
    r_xt = cov_xt / np.sqrt(x.var() * var_t)
    return {"corr_with_nrc": corr(c, x), "reliability_nrc": float(r_xt ** 2),
            "corr_theta": float(r_ct), "corr_theta_nrc": float(r_xt), "ratio_vs_nrc": float(r_ct / r_xt)}


def incremental(c, basis) -> dict:
    """Share of c's variance NOT explained by the basis (e.g. NRC): what a leaderboard slot would add."""
    B = np.column_stack([np.ones(len(c))] + [np.asarray(b, float) for b in np.atleast_2d(basis)])
    c = np.asarray(c, float)
    beta, *_ = np.linalg.lstsq(B, c, rcond=None)
    resid = c - B @ beta
    return {"new_info_share": float(resid.var() / c.var()), "resid": resid}


if __name__ == "__main__":
    build_cache()
