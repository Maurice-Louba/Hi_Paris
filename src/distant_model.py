# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Distant supervision (Rheault, Beelen, Cochrane & Hirst 2016): a text model trained FROM SCRATCH on the train set,
on pseudo-labels from lexicons (no target, no pre-trained model).

Pseudo-labels (per language, speeches with >= 30 words, extreme 15 % on each side):
  valence = z(NRC valence mean) + z(VADER compound of NLTK)   (French: words mapped to English with the NRC v1 table)
  arousal = z(NRC arousal mean) + z(log(1 + number of "!"))
Model: hashed TF-IDF of word 1-2 grams of the ORIGINAL text + logistic regression (SGD, log loss).
Output: decision function on the test set (higher = more positive / more aroused), aligned on the template ids,
for the WHOLE text (ds_valence, ds_arousal) and for CHUNKS of 400 words averaged with weights = chunk length
(ds_valence_chunk400, ds_arousal_chunk400), as the target name `*_chunks_weighted_mean` suggests.
The fitted models are saved (models/distant/, never committed: derived from the data).

    python src/distant_model.py --output submissions/_distant_test.parquet [--per-source 100000]
    python src/distant_model.py --predict-only --output ... [--nrows 10000]     # reuse the saved models
"""
import argparse
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
LEX = ROOT / "data" / "lexicons"
FRENCH = {"assemblee", "senat"}
SEED = 42
CHUNK = 400
MODEL_DIR = ROOT / "models" / "distant"
WORD = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ]+", re.UNICODE)
VEC = HashingVectorizer(n_features=2 ** 20, ngram_range=(1, 2), alternate_sign=False, norm=None,
                        lowercase=True, strip_accents="unicode", dtype=np.float32)


def fr_to_en():
    d = pd.read_csv(LEX / "v1_French-NRC-VAD-Lexicon.txt", sep="\t", keep_default_na=False)
    out = {}
    for e, f in zip(d["English Word"], d["French Word"]):
        f = f.strip().lower()
        if f and " " not in f and f not in out:
            out[f] = e.lower()
    return out


def vader_compound(texts, langs, sia, fmap):
    out = np.empty(len(texts))
    for i, (t, lang) in enumerate(zip(texts, langs)):
        if lang == "fr":
            words = [w.split("'")[-1] for w in WORD.findall(t.lower().replace("’", "'"))]
            t = " ".join(fmap.get(w, w) for w in words) + " " + "!" * min(t.count("!"), 4)
        out[i] = sia.polarity_scores(t)["compound"]
    return out


def read_rows(path, rows):
    """clean_text of the given sorted row positions."""
    texts, start = [], 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=50_000, columns=["clean_text"]):
        s = b.column(0).to_pandas().fillna("")
        p = np.arange(start, start + len(s)); start += len(s)
        keep = np.isin(p, rows)
        texts += s[keep].tolist()
    return texts


def zscore_by(x, groups):
    s = pd.Series(x)
    return ((s - s.groupby(groups).transform("mean")) / s.groupby(groups).transform("std")).to_numpy()


def chunks(text: str, size: int = CHUNK):
    words = text.split()
    if len(words) <= size:
        return [text], [max(len(words), 1)]
    parts = [words[i:i + size] for i in range(0, len(words), size)]
    return [" ".join(p) for p in parts], [len(p) for p in parts]


def predict(tfidf, models, output: Path, nrows: int = 0):
    t0 = time.time()
    whole = {a: [] for a in models}
    chunked = {a: [] for a in models}
    n = 0
    for b in pq.ParquetFile(ROOT / "data" / "test.parquet").iter_batches(batch_size=50_000, columns=["clean_text"]):
        texts = b.column(0).to_pandas().fillna("").tolist()
        if nrows:
            texts = texts[:max(0, nrows - n)]
        if not texts:
            break
        n += len(texts)
        Xt = tfidf.transform(VEC.transform(texts)).astype(np.float32)
        pieces, weights, owner = [], [], []
        for i, t in enumerate(texts):
            ps, ws = chunks(t)
            pieces += ps; weights += ws; owner += [i] * len(ps)
        Xc = tfidf.transform(VEC.transform(pieces)).astype(np.float32)
        owner, weights = np.array(owner), np.array(weights, float)
        for a, m in models.items():
            whole[a].append(m.decision_function(Xt))
            dc = m.decision_function(Xc)
            chunked[a].append(np.bincount(owner, weights=dc * weights, minlength=len(texts)) /
                              np.bincount(owner, weights=weights, minlength=len(texts)))
        if nrows and n >= nrows:
            break
    ids = pq.read_table(ROOT / "data" / "test.parquet", columns=["id"]).column(0).to_pandas().astype(str)[:n]
    res = pd.DataFrame({"id": ids.to_numpy(),
                        "ds_valence": np.concatenate(whole["valence"]), "ds_arousal": np.concatenate(whole["arousal"]),
                        "ds_valence_chunk400": np.concatenate(chunked["valence"]),
                        "ds_arousal_chunk400": np.concatenate(chunked["arousal"])})
    res.to_parquet(output, index=False)
    print(f"{len(res):,} test speeches -> {output} ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--per-source", type=int, default=100_000)
    ap.add_argument("--share", type=float, default=0.15)
    ap.add_argument("--predict-only", action="store_true")
    ap.add_argument("--nrows", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    if args.predict_only:
        saved = joblib.load(MODEL_DIR / "distant.joblib")
        return predict(saved["tfidf"], saved["models"], args.output, args.nrows)
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    sia, fmap = SentimentIntensityAnalyzer(), fr_to_en()
    cols = ["source", "log_n_words", "nrc_V_mean", "nrc_A_mean", "exclamation_density", "log_n_tokens"]
    tr = pq.read_table(ROOT / "data" / "train.parquet", columns=cols).to_pandas()
    tr["source"] = tr["source"].astype(str)
    rng = np.random.default_rng(SEED)
    ok = np.expm1(tr["log_n_words"].to_numpy()) >= 30
    rows = np.sort(np.concatenate([rng.choice(np.where(ok & (tr["source"] == s).to_numpy())[0],
                                              min(args.per_source, int((ok & (tr["source"] == s).to_numpy()).sum())), replace=False)
                                   for s in tr["source"].unique()]))
    sub = tr.iloc[rows].reset_index(drop=True)
    texts = read_rows(ROOT / "data" / "train.parquet", rows)
    langs = np.where(sub["source"].isin(FRENCH), "fr", "en")
    print(f"train sample {len(texts):,} speeches ({time.time() - t0:.0f}s)", flush=True)
    vc = vader_compound(texts, langs, sia, fmap)
    print(f"VADER on train sample ({time.time() - t0:.0f}s)", flush=True)
    n_excl = sub["exclamation_density"].to_numpy(float) * np.expm1(sub["log_n_tokens"].to_numpy(float)) / 1000.0
    score = {"valence": zscore_by(sub["nrc_V_mean"].to_numpy(float), langs) + zscore_by(vc, langs),
             "arousal": zscore_by(sub["nrc_A_mean"].to_numpy(float), langs) + zscore_by(np.log1p(np.clip(n_excl, 0, None)), langs)}
    X = VEC.transform(texts)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(X)
    X = tfidf.transform(X).astype(np.float32)
    models = {}
    for axis, sc in score.items():
        s = pd.Series(sc)
        lo = s.groupby(langs).transform(lambda v: v.quantile(args.share)).to_numpy()
        hi = s.groupby(langs).transform(lambda v: v.quantile(1 - args.share)).to_numpy()
        pos, neg = sc >= hi, sc <= lo
        idx = np.where(pos | neg)[0]
        m = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, tol=1e-4, random_state=SEED)
        m.fit(X[idx], pos[idx].astype(int))
        models[axis] = m
        print(f"{axis}: trained on {len(idx):,} pseudo-labelled speeches ({time.time() - t0:.0f}s)", flush=True)
    del X
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"tfidf": tfidf, "models": models}, MODEL_DIR / "distant.joblib", compress=3)
    print(f"models saved ({time.time() - t0:.0f}s)", flush=True)
    predict(tfidf, models, args.output)


if __name__ == "__main__":
    main()
