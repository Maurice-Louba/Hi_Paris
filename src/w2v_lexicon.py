# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Word embeddings trained FROM SCRATCH on our own corpus + lexicon induction (Rheault et al. 2016).

1. Word2Vec (skip-gram, random initialisation) trained on the TEXTS of train + test (no target used).
2. Induced lexicon: an average of Ridge + 20-NN + MLP(256) (5-fold held-out corr with NRC: valence 0.59 -> 0.64,
   arousal 0.39 -> 0.44 vs Ridge alone) maps a word vector to its NRC VAD v2.1 score, fitted on the words that have
   a score (English words directly; French words through the v1 translation table), then applied to the WHOLE
   vocabulary: every word of the corpus gets a valence and an arousal, French words natively.
3. Speech score = mean of the induced scores of its words (weighted by IDF), on the original text.

Outputs (derived from the data, never committed): models/w2v/ (embeddings) and submissions/_w2v2_test.parquet
with w2v2_valence, w2v2_arousal (used by submission_29b_w2v_ens.csv: n26 + 0.35 x new part).

    python src/w2v_lexicon.py [--epochs 3] [--dim 100]
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from gensim.models import Word2Vec
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[1]
LEX = ROOT / "data" / "lexicons"
WORD = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ]+(?:'[a-zàâäçéèêëîïôöùûüÿœæ]+)?")


def tokens(text):
    ws = WORD.findall(text.lower().replace("’", "'"))
    return [w.split("'")[-1] for w in ws]


class Corpus:
    """Streams tokenised speeches of train + test (texts only)."""
    def __init__(self, paths):
        self.paths = paths

    def __iter__(self):
        for p in self.paths:
            for b in pq.ParquetFile(p).iter_batches(batch_size=50_000, columns=["clean_text"]):
                for t in b.column(0).to_pandas().fillna("").tolist():
                    tk = tokens(t)
                    if tk:
                        yield tk


def seed_scores():
    v2 = pd.read_csv(LEX / "v2_NRC-VAD-Lexicon-v2.1.txt", sep="\t", keep_default_na=False)
    en = {w: ((v + 1) / 2, (a + 1) / 2) for w, v, a in zip(v2["term"], v2["valence"], v2["arousal"]) if " " not in w}
    fr_df = pd.read_csv(LEX / "v1_French-NRC-VAD-Lexicon.txt", sep="\t", keep_default_na=False)
    fr = {}
    for e, v, a, f in zip(fr_df["English Word"], fr_df["Valence"], fr_df["Arousal"], fr_df["French Word"]):
        f = f.strip().lower()
        if f and " " not in f and f not in fr and f not in en:
            fr[f] = en.get(e, (v, a))
    return {**fr, **en}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    paths = [ROOT / "data" / "train.parquet", ROOT / "data" / "test.parquet"]
    model = Word2Vec(vector_size=args.dim, window=5, min_count=10, sg=1, negative=5, workers=args.workers, seed=42)
    model.build_vocab(Corpus(paths))
    print(f"vocabulary {len(model.wv):,} words ({time.time() - t0:.0f}s)", flush=True)
    model.train(Corpus(paths), total_examples=model.corpus_count, epochs=args.epochs)
    out_dir = ROOT / "models" / "w2v"; out_dir.mkdir(parents=True, exist_ok=True)
    model.wv.save(str(out_dir / "w2v.kv"))
    print(f"word2vec trained ({time.time() - t0:.0f}s)", flush=True)

    seeds = seed_scores()
    vocab = model.wv.index_to_key
    X = model.wv.vectors / np.linalg.norm(model.wv.vectors, axis=1, keepdims=True)
    has = np.array([w in seeds for w in vocab])
    Ys = np.array([seeds[w] for w in vocab if w in seeds])
    induced = {}
    for j, name in enumerate(("valence", "arousal")):
        ms = [Ridge(alpha=1.0), KNeighborsRegressor(n_neighbors=20, weights="distance"),
              MLPRegressor(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=80, early_stopping=True, random_state=0)]
        pred = np.mean([m.fit(X[has], Ys[:, j]).predict(X) for m in ms], axis=0)
        pred[has] = 0.5 * pred[has] + 0.5 * Ys[:, j]          # keep the human score where it exists
        induced[name] = dict(zip(vocab, pred))
        print(f"{name}: {has.sum():,} seed words; induced for {len(vocab):,} words", flush=True)
    counts = np.array([model.wv.get_vecattr(w, "count") for w in vocab], float)
    idf = dict(zip(vocab, np.log(counts.sum() / counts)))

    rows = []
    for b in pq.ParquetFile(ROOT / "data" / "test.parquet").iter_batches(batch_size=50_000, columns=["clean_text"]):
        for t in b.column(0).to_pandas().fillna("").tolist():
            tk = [w for w in tokens(t) if w in idf]
            if not tk:
                rows.append((0.5, 0.5)); continue
            w = np.array([idf[x] for x in tk])
            rows.append((float(np.average([induced["valence"][x] for x in tk], weights=w)),
                         float(np.average([induced["arousal"][x] for x in tk], weights=w))))
    ids = pq.read_table(ROOT / "data" / "test.parquet", columns=["id"]).column(0).to_pandas().astype(str)
    res = pd.DataFrame(rows, columns=["w2v2_valence", "w2v2_arousal"]); res.insert(0, "id", ids.to_numpy())
    res.to_parquet(ROOT / "submissions" / "_w2v2_test.parquet", index=False)
    print(f"{len(res):,} test speeches scored ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    sys.exit(main())
