# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Task 1 (unsupervised): reliability-weighted NRC score with a text-model prior, then calibration.

Why. A speech's NRC mean is the average of the scores of its n matched words. With few words it is mostly
noise: Var(NRC | true level T) = word variance / n. The best linear estimate of T is

    score = prior + w * (NRC - prior),   w = tau2 / (tau2 + word_var / n)        (empirical Bayes)

  - word_var : variance of word scores, pooled over speeches with >= 5 matched words (with 1 word the
               within-speech std is 0, which would wrongly make 1-word speeches look reliable);
  - prior    : what we expect before reading the NRC words. Two options:
               "mean" -> the parliament mean;  "text" -> a TF-IDF + Ridge model trained from scratch
               (no pre-trained model) to predict NRC on reliable speeches, so a short speech gets the
               score of its words / bigrams learned on thousands of other speeches;
  - tau2     : variance of (T - prior), estimated without labels as Var(NRC - prior) - mean(word_var / n).

Calibration. CCC rewards the right mean and spread: the score is standardised with train statistics and
mapped to the target mean / std (estimated from the leaderboard, see src/leaderboard.py).

    python src/emotion_score.py fit --prior cell                      # recommended (~10 s), see JOURNAL / sim
    python src/emotion_score.py fit --prior text                      # text-model prior (~5 min, not validated)
    python src/emotion_score.py predict --input data/test.parquet --template ../y_test_zero.csv \
        --output submissions/sub04.csv --valence 0.59 0.15 --arousal 0.47 0.09 [--nrows 10000]
    python src/emotion_score.py predict ... --raw-output submissions/scores_raw.parquet   # uncalibrated z-scores
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "emotion_score"
SEED = 42
AXES = {"valence": "V", "arousal": "A"}
TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
META = ["id", "source", "log_n_words", "nrc_hit_count_log"] + [f"nrc_{a}_{s}" for a in AXES.values() for s in ("mean", "std")]
MIN_HITS_TEXT = 10          # speeches used to train the text prior
PER_SOURCE = 75_000         # training speeches per parliament for the text prior (RAM-frugal)
ALPHA = 1.0

VECTORIZER = HashingVectorizer(n_features=2 ** 20, ngram_range=(1, 2), alternate_sign=False, norm=None,
                               lowercase=True, strip_accents="unicode", dtype=np.float32)


# ---------------------------------------------------------------- input helpers
def read_meta(path: Path, nrows: int = 0) -> pd.DataFrame:
    m = pq.read_table(path, columns=[c for c in META if c in pq.read_schema(path).names]).to_pandas()
    m = m.iloc[:nrows].reset_index(drop=True) if nrows else m
    if "source" not in m:
        m["source"] = "other"
    m["source"] = m["source"].astype(str)
    m["n"] = np.expm1(m["nrc_hit_count_log"].astype("float64")).round()
    return m


def iter_texts(path: Path, rows=None, nrows: int = 0, batch_size: int = 50_000):
    """Yield (positions, texts) in batches, optionally restricted to sorted `rows` / first `nrows`."""
    start = 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["clean_text"]):
        texts = b.column(0).to_pandas().fillna("")
        pos = np.arange(start, start + len(texts))
        start += len(texts)
        keep = np.ones(len(pos), bool) if rows is None else np.isin(pos, rows)
        if nrows:
            keep &= pos < nrows
        if keep.any():
            yield pos[keep], texts[keep].tolist()
        if nrows and start >= nrows:
            break


# ---------------------------------------------------------------- core
def pooled_word_var(m: pd.DataFrame, ax: str) -> float:
    big = m["n"] >= 5
    return float(np.average(m.loc[big, f"nrc_{ax}_std"].astype("float64") ** 2, weights=m.loc[big, "n"]))


def shrink(m: pd.DataFrame, ax: str, prior: np.ndarray, word_var: float, tau2: float) -> np.ndarray:
    s = m[f"nrc_{ax}_mean"].to_numpy("float64")
    n = m["n"].to_numpy()
    w = np.where(n > 0, tau2 / (tau2 + word_var / np.maximum(n, 1)), 0.0)   # no NRC word -> prior only
    return prior + w * (s - prior)


N_LEN_BINS = 20            # "cell" prior: parliament x length bin x number of NRC words (capped)
N_CAP = 30
MIN_CELL = 30


def word_var_by_source(m: pd.DataFrame, ax: str) -> dict:
    big = m["n"] >= 5
    return {s: float(np.average(g[f"nrc_{ax}_std"].astype("float64") ** 2, weights=g["n"]))
            for s, g in m[big].groupby("source")}


def cell_keys(m: pd.DataFrame, edges) -> dict:
    """Keys from finest to coarsest, used for the prior and its fallbacks."""
    b = np.clip(np.searchsorted(edges, m["log_n_words"].to_numpy(), side="right") - 1, 0, len(edges) - 2).astype(str)
    src = m["source"].to_numpy().astype(str)
    nn = np.minimum(m["n"].to_numpy(), N_CAP).astype(int).astype(str)
    fine = np.char.add(np.char.add(np.char.add(np.char.add(src, "|"), b), "|"), nn)
    mid = np.char.add(np.char.add(src, "|"), b)
    return {"fine": pd.Series(fine), "mid": pd.Series(mid), "src": pd.Series(src)}


def fit_cell(tr: pd.DataFrame, ax: str, edges) -> dict:
    """Per-cell mean of NRC (prior) and per-cell true variance tau2 = Var(NRC) - mean(word noise)."""
    wv = word_var_by_source(tr, ax)
    n = tr["n"].to_numpy()
    ok = n > 0
    noise = tr["source"].map(wv).to_numpy() / np.maximum(n, 1)
    s = tr[f"nrc_{ax}_mean"].to_numpy("float64")
    keys = cell_keys(tr, edges)
    levels = {}
    for level, k in keys.items():
        d = pd.DataFrame({"k": k[ok].to_numpy(), "s": s[ok], "e": noise[ok]})
        g = d.groupby("k")
        st = pd.DataFrame({"mean": g["s"].mean(), "tau2": (g["s"].var() - g["e"].mean()).clip(lower=1e-6),
                           "count": g.size()})
        levels[level] = st[st["count"] >= MIN_CELL][["mean", "tau2"]].to_dict("index")
    return {"word_var_src": wv, "levels": levels}


def apply_cell(m: pd.DataFrame, ax: str, p: dict, edges) -> np.ndarray:
    keys = cell_keys(m, edges)
    prior = np.full(len(m), np.nan)
    tau2 = np.full(len(m), np.nan)
    for level in ("fine", "mid", "src"):          # finest cell with enough train speeches
        miss = np.isnan(prior)
        if not miss.any():
            break
        tab = p["levels"][level]
        k = keys[level][miss]
        prior[miss] = k.map(lambda x: tab.get(x, {}).get("mean", np.nan)).to_numpy()
        tau2[miss] = k.map(lambda x: tab.get(x, {}).get("tau2", np.nan)).to_numpy()
    glob_mean = np.nanmean(prior)
    prior = np.where(np.isnan(prior), glob_mean, prior)
    tau2 = np.where(np.isnan(tau2), np.nanmedian(tau2), tau2)
    n = m["n"].to_numpy()
    wv = m["source"].map(p["word_var_src"]).fillna(np.median(list(p["word_var_src"].values()))).to_numpy()
    s = m[f"nrc_{ax}_mean"].to_numpy("float64")
    w = np.where(n > 0, tau2 / (tau2 + wv / np.maximum(n, 1)), 0.0)
    return prior + w * (s - prior)


def text_prior(models: dict, path: Path, n_rows: int, nrows: int = 0) -> dict:
    out = {name: np.empty(n_rows) for name in AXES}
    for pos, texts in iter_texts(path, nrows=nrows):
        X = models["tfidf"].transform(VECTORIZER.transform(texts)).astype(np.float32)
        for name in AXES:
            out[name][pos] = models[name].predict(X)
    return out


def fit(prior_kind: str, train_path: Path) -> None:
    t0 = time.time()
    tr = read_meta(train_path)
    if prior_kind == "cell":
        edges = np.unique(np.quantile(tr["log_n_words"], np.linspace(0, 1, N_LEN_BINS + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        cfg = {"prior": "cell", "edges": edges.tolist(), "axes": {}}
        for name, ax in AXES.items():
            p = fit_cell(tr, ax, edges)
            score = apply_cell(tr, ax, p, edges)
            p.update(score_mean=float(score.mean()), score_std=float(score.std()))
            cfg["axes"][name] = p
            print(f"{name}: {len(p['levels']['fine']):,} cells; score std {score.std():.4f} "
                  f"(raw NRC std {tr[f'nrc_{ax}_mean'].std():.4f})")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        (MODEL_DIR / "config.json").write_text(json.dumps(cfg))
        print(f"config -> {MODEL_DIR / 'config.json'} ({time.time() - t0:.0f}s)")
        return
    cfg = {"prior": prior_kind, "axes": {}}
    priors = {}
    unseen = np.ones(len(tr), bool)          # rows not used to train the text prior (out-of-sample)
    if prior_kind == "text":
        rng = np.random.default_rng(SEED)
        reliable = tr.index[tr["n"] >= MIN_HITS_TEXT]
        picked = np.sort(np.concatenate([rng.choice(g, size=min(PER_SOURCE, len(g)), replace=False)
                                         for _, g in tr.loc[reliable].groupby("source").groups.items()]))
        pos, mats = [], []
        for p, t in iter_texts(train_path, rows=picked):
            pos.append(p)
            mats.append(VECTORIZER.transform(t))
        pos = np.concatenate(pos)
        unseen[pos] = False
        X = __import__("scipy.sparse", fromlist=["vstack"]).vstack(mats).tocsr()
        tfidf = TfidfTransformer(sublinear_tf=True).fit(X)
        X = tfidf.transform(X).astype(np.float32)
        models = {"tfidf": tfidf}
        sub = tr.loc[pos]
        for name, ax in AXES.items():
            wv = pooled_word_var(tr, ax)
            y = sub[f"nrc_{ax}_mean"].to_numpy("float64")
            weight = sub["n"].to_numpy() / (sub["n"].to_numpy() + wv / max(tr[f"nrc_{ax}_mean"].var(), 1e-9))
            models[name] = Ridge(alpha=ALPHA, solver="sparse_cg", random_state=SEED).fit(X, y, sample_weight=weight)
        del X
        print(f"text prior trained on {len(pos):,} speeches ({time.time() - t0:.0f}s)")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(models, MODEL_DIR / "text_prior.joblib", compress=3)
        priors = text_prior(models, train_path, len(tr))
        print(f"text prior applied to train ({time.time() - t0:.0f}s)")
    for name, ax in AXES.items():
        s = tr[f"nrc_{ax}_mean"].to_numpy("float64")
        ok = (tr["n"].to_numpy() > 0) & unseen
        wv = pooled_word_var(tr, ax)
        if prior_kind == "text":
            prior = priors[name]
        else:
            means = tr[ok].groupby("source")[f"nrc_{ax}_mean"].mean()
            prior = tr["source"].map(means).fillna(s[ok].mean()).to_numpy("float64")
        noise = wv / np.maximum(tr["n"].to_numpy()[ok], 1)
        tau2 = float(max(np.var(s[ok] - prior[ok]) - noise.mean(), 1e-6))
        score = shrink(tr, ax, prior, wv, tau2)[unseen]
        cfg["axes"][name] = {"word_var": wv, "tau2": tau2, "k": wv / tau2,
                             "score_mean": float(score.mean()), "score_std": float(score.std()),
                             "source_means": None if prior_kind == "text" else means.to_dict(),
                             "global_mean": float(s[ok].mean()),
                             "noise_share_raw": float(noise.mean() / s[ok].var())}
        print(f"{name}: word_var={wv:.4f} tau2={tau2:.5f} k={wv / tau2:.1f} "
              f"raw NRC noise share={cfg['axes'][name]['noise_share_raw']:.0%}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"config -> {MODEL_DIR / 'config.json'} ({(time.time() - t0) / 60:.1f} min)")


def predict(input_path: Path, nrows: int = 0) -> pd.DataFrame:
    """Uncalibrated standardised scores (z, train statistics) per axis."""
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    m = read_meta(input_path, nrows)
    priors = None
    if cfg["prior"] == "text":
        priors = text_prior(joblib.load(MODEL_DIR / "text_prior.joblib"), input_path, len(m), nrows)
    out = pd.DataFrame({"id": m["id"].astype(str) if "id" in m else np.arange(len(m))})
    for name, ax in AXES.items():
        a = cfg["axes"][name]
        if cfg["prior"] == "cell":
            score = apply_cell(m, ax, a, cfg["edges"])
            out[name] = np.clip((score - a["score_mean"]) / a["score_std"], -4, 4)
            continue
        if priors is not None:
            prior = priors[name]
        else:
            prior = m["source"].map(a["source_means"]).fillna(a["global_mean"]).to_numpy("float64")
        score = shrink(m, ax, prior, a["word_var"], a["tau2"])
        out[name] = np.clip((score - a["score_mean"]) / a["score_std"], -4, 4)   # a few extremes must not dominate
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--prior", choices=["cell", "text", "mean"], default="cell")
    f.add_argument("--train", type=Path, default=ROOT / "data" / "train.parquet")
    p = sub.add_parser("predict")
    p.add_argument("--input", type=Path, default=ROOT / "data" / "test.parquet")
    p.add_argument("--template", type=Path, default=ROOT.parent / "y_test_zero.csv")
    p.add_argument("--output", type=Path)
    p.add_argument("--raw-output", type=Path, help="save uncalibrated z-scores (parquet)")
    p.add_argument("--valence", nargs=2, type=float, metavar=("MEAN", "STD"))
    p.add_argument("--arousal", nargs=2, type=float, metavar=("MEAN", "STD"))
    p.add_argument("--nrows", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "fit":
        return fit(args.prior, args.train)
    t0 = time.time()
    z = predict(args.input, args.nrows)
    if args.raw_output:
        args.raw_output.parent.mkdir(parents=True, exist_ok=True)
        z.to_parquet(args.raw_output, index=False)
    if args.output:
        if not (args.valence and args.arousal):
            raise SystemExit("--valence MEAN STD and --arousal MEAN STD are required to write a submission")
        sub_df = pd.DataFrame({"id": z["id"]})
        for name, (mu, sd) in (("valence", args.valence), ("arousal", args.arousal)):
            sub_df[TARGETS[name]] = np.clip(mu + sd * z[name], -1, 1)
        tpl = pd.read_csv(args.template, dtype={"id": str}, nrows=args.nrows or None)
        if list(sub_df.columns) != list(tpl.columns) or not sub_df["id"].astype(str).equals(tpl["id"]):
            raise ValueError("columns or id order differ from the template")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        sub_df.to_csv(args.output, index=False)
        print(f"{len(sub_df):,} rows -> {args.output} ({time.time() - t0:.1f}s); "
              f"{sub_df.iloc[:, 1:].agg(['mean', 'std']).round(4).to_dict()}")


if __name__ == "__main__":
    main()
