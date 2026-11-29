# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Unsupervised valence / arousal prediction (no y_train available).

Metric: Lin's concordance correlation coefficient (CCC), which penalises
low correlation AND any mismatch of mean or scale between prediction and target.

Pipeline, per target (valence, arousal):
  1. Lexicon score: NRC lexicon mean of the speech (negation-corrected for valence).
     Speeches with no lexicon hit get no lexicon score (NaN), not 0.
  2. Composite score: first principal component of the standardised lexicon
     statistics (mean, median, quantiles, extreme fractions), mapped back to
     the scale of the lexicon score.
  3. Self-training: LightGBM learns the composite score from NON-lexical
     features only (GloVe, style, punctuation, rhetorical markers, year, parliament).
     It does not see the lexicon, so its errors are independent of lexicon noise.
  4. Precision-weighted blend: final = (n * composite + k * model) / (n + k),
     n = number of lexicon hits. k is estimated on held-out data from
     E[(composite - model)^2] = c + s / n  ->  k = s / c.
     Short speeches (few hits) lean on the model, long ones on the lexicon.
  5. Scale calibration: predictions are rescaled to the mean / std of the
     lexicon score on train (for a given correlation, CCC is maximal when the
     prediction has the target's std).

Usage:
    python src/unsupervised.py fit [--base raw|composite] [--sample 400000]   # saves models/unsupervised_<base>.joblib
    python src/unsupervised.py predict --x data/test.parquet --out submissions/selftrain.csv
    python src/unsupervised.py predict --x data/test.parquet --method nrc --out submissions/nrc.csv
    python src/unsupervised.py predict --x data/sample_x_test.parquet   # 10 000-row timing check
"""
import argparse
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def model_path(base: str) -> Path:
    return MODEL_DIR / f"unsupervised_{base}.joblib"
SEED = 42
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
TARGET_NAMES = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
NON_FEATURES = ["id", "clean_text", "date", "source"]

# Lexicon statistics summarised by the composite score (sign: +1 = more of the dimension).
COMPOSITE_COLS = {
    "V": {"lex": +1, "nrc_V_median": +1, "nrc_V_q10": +1, "nrc_V_q90": +1,
          "nrc_V_fraction_above_060": +1, "nrc_V_fraction_below_040": -1,
          "ctx_extreme_positive_fraction": +1, "ctx_extreme_negative_fraction": -1},
    "A": {"lex": +1, "nrc_A_median": +1, "nrc_A_q10": +1, "nrc_A_q90": +1,
          "nrc_A_fraction_above_060": +1, "nrc_A_fraction_below_040": -1,
          "ctx_high_arousal_fraction": +1},
}
LGB_PARAMS = dict(n_estimators=800, learning_rate=0.05, num_leaves=127, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  random_state=SEED, n_jobs=-1, verbose=-1)


# ---------------------------------------------------------------- metric
def ccc(y_true, y_pred) -> float:
    """Lin's concordance correlation coefficient."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mt, mp = y_true.mean(), y_pred.mean()
    vt, vp = y_true.var(), y_pred.var()
    cov = ((y_true - mt) * (y_pred - mp)).mean()
    return float(2 * cov / (vt + vp + (mt - mp) ** 2))


# ---------------------------------------------------------------- features
def n_hits(df: pd.DataFrame) -> np.ndarray:
    """Number of lexicon words found in the speech (column is log1p-encoded)."""
    return np.expm1(df["nrc_hit_count_log"].to_numpy(float)).round()


def lexicon_score(df: pd.DataFrame, dim: str, negation: bool = True) -> np.ndarray:
    """NRC mean of the speech; NaN when no lexicon word was found.

    Valence: words inside a negation scope are flipped around neutral (v -> 1 - v),
    i.e. the mean moves by frac * (1 - 2 * v_neg).
    """
    score = df[f"nrc_{dim}_mean"].to_numpy(float).copy()
    if dim == "V" and negation:
        frac = df["ctx_negation_scope_hit_fraction"].fillna(0).to_numpy(float)
        v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(float)
        score += frac * (1 - 2 * v_neg)
    score[n_hits(df) == 0] = np.nan
    return score


def model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Non-lexical features only: the model must not see the lexicon it is checked against."""
    cols = [c for c in df.columns
            if c not in NON_FEATURES and not c.startswith(("nrc_", "ctx_"))]
    X = df[cols].copy()
    X["year"] = df["date"].dt.year.astype("float32")
    X["source_cat"] = pd.Categorical(df["source"].astype(str), categories=SOURCES)
    return X


# ---------------------------------------------------------------- composite score
class Composite:
    """First principal component of the lexicon statistics, on the lexicon-score scale.

    base="raw": no PCA and no negation correction, the score is the provided NRC mean itself
    (isolates the smoothing hypothesis from the other two).
    """

    def __init__(self, dim: str, base: str = "composite"):
        self.dim, self.base, self.cols = dim, base, COMPOSITE_COLS[dim]

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        lex = lexicon_score(df, self.dim)
        M = np.column_stack([lex if c == "lex" else df[c].to_numpy(float) * s
                             for c, s in self.cols.items()])
        return M, lex

    def fit(self, df: pd.DataFrame) -> "Composite":
        if self.base == "raw":
            self.explained = 1.0
            return self
        M, lex = self._matrix(df)
        ok = ~np.isnan(lex)
        self.scaler = StandardScaler().fit(M[ok])
        self.pca = PCA(n_components=1, random_state=SEED).fit(self.scaler.transform(M[ok]))
        if self.pca.components_[0, 0] < 0:            # align sign with the lexicon mean
            self.pca.components_ *= -1
        self.explained = float(self.pca.explained_variance_ratio_[0])
        pc = self.pca.transform(self.scaler.transform(M[ok]))[:, 0]
        self.a, self.b = np.polyfit(pc, lex[ok], 1)  # map PC back to lexicon scale
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.base == "raw":
            return lexicon_score(df, self.dim, negation=False)
        M, lex = self._matrix(df)
        out = np.full(len(df), np.nan)
        ok = ~np.isnan(lex)
        if ok.any():
            pc = self.pca.transform(self.scaler.transform(M[ok]))[:, 0]
            out[ok] = self.a * pc + self.b
        return out


# ---------------------------------------------------------------- fit
def estimate_k(composite, model_pred, hits) -> tuple[float, float, float]:
    """Fit E[(composite - model)^2] = c + s / n on held-out rows; return k = s / c."""
    ok = (hits > 0) & ~np.isnan(composite)
    r2 = (composite[ok] - model_pred[ok]) ** 2
    s, c = np.polyfit(1.0 / hits[ok], r2, 1)
    c = max(c, 1e-8)
    return max(s, 0.0) / c, s, c


def fit(sample: int, base: str) -> None:
    t0 = time.time()
    tr = pd.read_parquet(ROOT / "data" / "train.parquet")
    print(f"train loaded: {tr.shape} ({time.time() - t0:.0f}s)")
    rng = np.random.default_rng(SEED)
    if sample and sample < len(tr):
        tr = tr.iloc[np.sort(rng.choice(len(tr), sample, replace=False))].reset_index(drop=True)
    half = rng.random(len(tr)) < 0.5            # A: train the model, B: estimate k
    X, hits = model_features(tr), n_hits(tr)
    artefacts = {}
    for dim in ("V", "A"):
        comp = Composite(dim, base).fit(tr)
        y = comp.transform(tr)
        lab = ~np.isnan(y)
        print(f"[{dim}] composite: PC1 explains {comp.explained:.1%} of lexicon-stat variance; "
              f"CCC(composite, lexicon) = {ccc(lexicon_score(tr, dim, negation=(base != 'raw'))[lab], y[lab]):.3f}")

        model = lgb.LGBMRegressor(**LGB_PARAMS)
        model.fit(X[half & lab], y[half & lab])
        pred_b = model.predict(X[~half])
        k, s, c = estimate_k(y[~half], pred_b, hits[~half])
        okb = lab[~half]
        print(f"[{dim}] self-training: held-out CCC(model, composite) = "
              f"{ccc(y[~half][okb], pred_b[okb]):.3f}; noise s={s:.2e}, model c={c:.2e}, k={k:.1f} hits")
        for src in SOURCES:
            m = (tr["source"].astype(str).to_numpy()[~half] == src) & okb
            print(f"      {src:12s} CCC = {ccc(y[~half][m], pred_b[m]):.3f}")

        lex = lexicon_score(tr, dim, negation=(base != "raw"))
        artefacts[dim] = dict(composite=comp, model=model, k=k,
                              mean=float(np.nanmean(lex)), std=float(np.nanstd(lex)))
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(artefacts, model_path(base))
    print(f"saved {model_path(base).relative_to(ROOT)} ({time.time() - t0:.0f}s total)")


# ---------------------------------------------------------------- predict
def predict(df: pd.DataFrame, artefacts: dict, method: str) -> pd.DataFrame:
    """method: 'nrc' (raw lexicon mean), 'composite', or 'selftrain' (full pipeline)."""
    out = pd.DataFrame({"id": df["id"].astype("int64").to_numpy()})
    hits = n_hits(df)
    X = model_features(df) if method == "selftrain" else None
    for dim, art in artefacts.items():
        if method == "nrc":
            p = df[f"nrc_{dim}_mean"].to_numpy(float)
            p = np.where(hits == 0, art["mean"], p)
        else:
            comp = art["composite"].transform(df)
            if method == "composite":
                p = np.where(np.isnan(comp), art["mean"], comp)
            else:
                model = art["model"].predict(X)
                w = hits / (hits + art["k"])
                p = np.where(np.isnan(comp), model, w * np.nan_to_num(comp) + (1 - w) * model)
            p = art["mean"] + (p - p.mean()) / p.std() * art["std"]   # CCC scale calibration
        out[TARGET_NAMES[dim]] = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--sample", type=int, default=400_000, help="train rows used (0 = all)")
    for q in (f, p := sub.add_parser("predict")):
        q.add_argument("--base", choices=["raw", "composite"], default="raw")
    p.add_argument("--x", type=Path, default=ROOT / "data" / "test.parquet")
    p.add_argument("--method", choices=["nrc", "composite", "selftrain"], default="selftrain")
    p.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.cmd == "fit":
        fit(args.sample, args.base)
        return
    t0 = time.time()
    df = pd.read_parquet(args.x) if args.x.suffix == ".parquet" else pd.read_csv(args.x, parse_dates=["date"])
    pred = predict(df, joblib.load(model_path(args.base)), args.method)
    print(f"{len(pred):,} predictions ({args.method}) in {time.time() - t0:.1f}s")
    print(pred.describe().loc[["mean", "std", "min", "max"]].round(4).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pred.to_csv(args.out, index=False)
        print(f"written {args.out}")


if __name__ == "__main__":
    main()
