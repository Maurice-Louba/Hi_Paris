# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Task 1 (unsupervised, CCC, targets on [-1, 1]): reliability-weighted text score.

Idea. The provided NRC means are very noisy for short speeches (1 matched word -> std 0.2, vs 0.03 for
50+ words). We therefore:
  1. S1     = 2 * nrc_mean - 1                                   (lexical score on [-1, 1])
  2. TEXT   = TF-IDF (hashed word 1-2 grams) + Ridge, trained from scratch to predict S1 on *reliable*
              speeches only (>= MIN_HITS matched words, weighted by reliability). It learns the emotional
              vocabulary in French and English, handles bigrams ("pas bon") and scores short speeches.
  3. SCORE  = (n * S1 + k * TEXT) / (n + k)                       (empirical Bayes: n = matched words, k fitted
              without labels from Var(S1 | n) = tau2 + sigma2 / n, see data_quality.shrinkage_k)
  4. Calibration: SCORE is rescaled to the mean and std of S1 on the train set (CCC needs level and spread).
No pre-trained model, no AutoML, no target used: only the provided features and clean_text.

Usage:
    python src/task1_submission.py --template ../y_test_zero.csv --out submissions/sub01_text_shrink.csv
    python src/task1_submission.py --template ... --nrows 10000      # code assessment: 10 000 test rows
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge

from data_quality import shrinkage_k

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 42
AXES = {"valence": "V", "arousal": "A"}
TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
MIN_HITS = 10            # "reliable" speeches used to train the text model
PER_SOURCE = 75_000      # training speeches per parliament (RAM-frugal)
N_FEATURES = 2 ** 20
ALPHAS = (1.0, 3.0, 10.0)
META = ["id", "source", "nrc_hit_count_log", "nrc_V_mean", "nrc_A_mean"]

VECTORIZER = HashingVectorizer(n_features=N_FEATURES, ngram_range=(1, 2), alternate_sign=False,
                               norm=None, lowercase=True, strip_accents="unicode", dtype=np.float32)


def read_meta(path: Path, nrows: int = 0) -> pd.DataFrame:
    m = pq.read_table(path, columns=META).to_pandas()
    if nrows:
        m = m.iloc[:nrows].copy()
    m["n"] = np.expm1(m["nrc_hit_count_log"]).round()
    for name, ax in AXES.items():
        m[f"s1_{name}"] = 2 * m[f"nrc_{ax}_mean"].astype("float64") - 1
    return m


def read_texts(path: Path, rows: np.ndarray | None = None, nrows: int = 0, batch_size: int = 50_000):
    """Yield (row positions, texts) by batch; keep only `rows` if given (sorted positions)."""
    start = 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["clean_text"]):
        texts = b.column(0).to_pandas().fillna("")
        pos = np.arange(start, start + len(texts))
        start += len(texts)
        keep = np.ones(len(texts), bool) if rows is None else np.isin(pos, rows)
        if nrows:
            keep &= pos < nrows
        if keep.any():
            yield pos[keep], texts[keep].tolist()
        if nrows and start >= nrows:
            break


def hashed(path: Path, rows=None, nrows: int = 0):
    pos, mats = [], []
    for p, t in read_texts(path, rows, nrows):
        pos.append(p)
        mats.append(VECTORIZER.transform(t))
    return np.concatenate(pos), sparse.vstack(mats).tocsr()


def corr(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def ccc(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    cov = ((x - x.mean()) * (y - y.mean())).mean()
    return float(2 * cov / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, required=True, help="y_test_zero.csv (column names and id order)")
    ap.add_argument("--out", type=Path, default=ROOT / "submissions" / "sub01_text_shrink.csv")
    ap.add_argument("--nrows", type=int, default=0, help="score only the first n test rows (code assessment)")
    args = ap.parse_args()
    t0 = time.time()
    report = {}

    # ---- 1. reliability constant k per (axis, parliament), fitted on train without labels
    kdf = pd.concat([shrinkage_k(DATA / "train.parquet", ax) for ax in AXES.values()])
    K = {(r.axis, r.source): r.k for r in kdf.itertuples()}
    report["k"] = {f"{a}|{s}": round(v, 1) for (a, s), v in K.items()}
    print("k:", report["k"])

    # ---- 2. text model trained on reliable train speeches
    tr = read_meta(DATA / "train.parquet")
    calib = {name: (float(tr[f"s1_{name}"].mean()), float(tr[f"s1_{name}"].std())) for name in AXES}
    report["calibration_mean_std"] = calib
    rng = np.random.default_rng(SEED)
    reliable = tr.index[tr["n"] >= MIN_HITS]
    picked = np.sort(np.concatenate([
        rng.choice(g, size=min(PER_SOURCE, len(g)), replace=False)
        for _, g in tr.loc[reliable].groupby("source", observed=True).groups.items()]))
    pos, X = hashed(DATA / "train.parquet", rows=picked)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(X)
    X = tfidf.transform(X).astype(np.float32)
    meta = tr.loc[pos]
    src = meta["source"].astype(str).to_numpy()
    print(f"text matrix {X.shape}, nnz={X.nnz:,}, {time.time() - t0:.0f}s")

    is_val = rng.random(len(pos)) < 0.15
    models = {}
    for name, ax in AXES.items():
        y = meta[f"s1_{name}"].to_numpy()
        k = np.array([K[(ax, s)] for s in src])
        w = meta["n"].to_numpy() / (meta["n"].to_numpy() + k)          # reliability of the NRC score
        best = None
        for alpha in ALPHAS:
            m = Ridge(alpha=alpha, solver="sparse_cg", random_state=SEED)
            m.fit(X[~is_val], y[~is_val], sample_weight=w[~is_val])
            r = corr(m.predict(X[is_val]), y[is_val])
            print(f"  {name} alpha={alpha}: hold-out corr with NRC score (reliable speeches) = {r:.3f}")
            if best is None or r > best[0]:
                best = (r, alpha)
        report[f"{name}_text_holdout_corr"] = round(best[0], 4)
        report[f"{name}_alpha"] = best[1]
        models[name] = Ridge(alpha=best[1], solver="sparse_cg", random_state=SEED).fit(X, y, sample_weight=w)
    del X

    # ---- 3. score the test set
    te = read_meta(DATA / "test.parquet", nrows=args.nrows)
    text_pred = {name: np.empty(len(te)) for name in AXES}
    for p, t in read_texts(DATA / "test.parquet", nrows=args.nrows):
        Xt = tfidf.transform(VECTORIZER.transform(t)).astype(np.float32)
        for name in AXES:
            text_pred[name][p] = models[name].predict(Xt)
    te_src = te["source"].astype(str).to_numpy()
    out = pd.DataFrame({"id": te["id"].astype(str).to_numpy()})
    for name, ax in AXES.items():
        n = te["n"].to_numpy()
        k = np.array([K[(ax, s)] for s in te_src])
        s1 = np.where(n > 0, te[f"s1_{name}"].to_numpy(), text_pred[name])   # no NRC word -> text model only
        score = (n * s1 + k * text_pred[name]) / (n + k)
        mu, sd = calib[name]
        final = np.clip(mu + (score - score.mean()) / score.std() * sd, -1, 1)
        out[TARGETS[name]] = final
        report[f"{name}_diag"] = {
            "corr_final_vs_S1": round(corr(final, te[f"s1_{name}"]), 3),
            "corr_text_vs_S1_long(n>=50)": round(corr(text_pred[name][n >= 50], te[f"s1_{name}"].to_numpy()[n >= 50]), 3),
            "ccc_final_vs_S1": round(ccc(final, te[f"s1_{name}"]), 3),
            "mean": round(float(final.mean()), 4), "std": round(float(final.std()), 4),
        }

    # ---- 4. write in the template's exact format (column names and id order)
    tpl = pd.read_csv(args.template, dtype={"id": str}, nrows=args.nrows or None)
    if list(tpl["id"]) != list(out["id"]):
        raise ValueError("test ids are not in the template order")
    out = out[tpl.columns.tolist()]
    if out.isna().any().any():
        raise ValueError("NaN in submission")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    report["rows"] = len(out)
    report["minutes"] = round((time.time() - t0) / 60, 1)
    (args.out.with_suffix(".json")).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
