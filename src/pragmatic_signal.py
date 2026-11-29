# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Pragmatic / register signal: valence and arousal predicted from HOW things are said, not from emotion words.

Distant supervision, no target used: a gradient-boosting model (trained from scratch) learns, on the train set, to
predict the lexical score of a speech (NRC v2.1 mean) from the NON-lexical features only: register (thanks,
confrontation, cooperation, politeness, hedging, certainty, obligation...), pronouns, punctuation, structure,
length, applause / laughter / interruption cues, source. The prediction is a "register valence / arousal":
the emotional tone the context implies, which does not depend on the emotion words themselves.
Every lexicon-derived column (nrc_*, ctx_*, glove_*) is excluded, so the model cannot copy the lexicon.

Held-out check (20% of train) printed. Output: submissions/_pragmatic_test.parquet (prag_valence, prag_arousal).

    python src/pragmatic_signal.py [--n 400000]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_PREFIX = ("nrc_", "ctx_", "glove_")


def feature_columns(schema_names):
    return [c for c in schema_names if c not in ("id", "clean_text", "date") and not c.startswith(EXCLUDE_PREFIX)]


def load(path, cols, n=None, seed=0):
    df = pq.read_table(path, columns=cols).to_pandas()
    if n and len(df) > n:
        df = df.sample(n, random_state=seed)
    return df


def prepare(df, cols, cats):
    X = df[cols].copy()
    X["source"] = pd.Categorical(X["source"].astype(str), categories=cats).codes
    return X.astype(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400_000)
    args = ap.parse_args()
    t0 = time.time()
    names = pq.read_schema(ROOT / "data" / "train.parquet").names
    cols = feature_columns(names)
    print(f"{len(cols)} non-lexical features", flush=True)
    tr = load(ROOT / "data" / "train.parquet", cols + ["nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log"], args.n)
    tr = tr[tr["nrc_hit_count_log"] > np.log1p(3)]                     # labels need >= 4 lexicon hits
    cats = sorted(tr["source"].astype(str).unique())
    X = prepare(tr, cols, cats)
    cut = int(0.8 * len(X))
    te = load(ROOT / "data" / "test.parquet", ["id"] + cols)
    Xt = prepare(te, cols, cats)
    out = pd.DataFrame({"id": te["id"].astype(str).to_numpy()})
    src_idx = cols.index("source")
    for ax, lab in (("valence", "nrc_V_mean"), ("arousal", "nrc_A_mean")):
        y = tr[lab].to_numpy(float)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200,
                                          l2_regularization=1.0, categorical_features=[src_idx], random_state=0)
        m.fit(X.iloc[:cut], y[:cut])
        r = np.corrcoef(m.predict(X.iloc[cut:]), y[cut:])[0, 1]
        print(f"{ax}: held-out corr with the lexical score {r:.3f} ({time.time() - t0:.0f}s)", flush=True)
        m.fit(X, y)
        out[f"prag_{ax}"] = m.predict(Xt)
    out.to_parquet(ROOT / "submissions" / "_pragmatic_test.parquet", index=False)
    print(f"-> submissions/_pragmatic_test.parquet ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
