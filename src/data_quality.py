# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Data-quality flags for train / test / Italy (nothing is deleted).

Usage:
    python src/data_quality.py              # writes data/quality_{train,test,italia}.parquet + prints a summary

Each output file has one row per speech, in the same order as the source parquet
(`row` = position, plus `id` when the source has one) and these columns:

    n_words, nrc_hits      word count and number of NRC-matched words (from the provided log features)
    date_missing           date could not be parsed
    short_speech           fewer than 10 words (mostly procedural: "Très bien !", "Favorable.")
    low_nrc                at most 2 NRC-matched words -> the NRC mean is very noisy
    no_nrc                 no NRC-matched word -> NRC means are a 0.5 fallback, not a measurement
    duplicate_text         the exact text appears more than once in the same file
    exact_repeat           >= 20 words, same text, same day, same parliament, not the first occurrence
                           (likely a duplicated record; short formulas legitimately repeat within a sitting)
    analysis_keep          row kept for task-2 analyses (see KEEP_RULE)

Test rows must never be dropped (the submission needs every id): for task 1 the flags are only used to
decide how to score a speech (e.g. shrink noisy short speeches towards neutral), never to remove it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FILES = {"train": "train.parquet", "test": "test.parquet", "italia": "x_Italia.parquet"}

SHORT_WORDS = 10
REPEAT_MIN_WORDS = 20
LOW_NRC_HITS = 2
KEEP_RULE = "not date_missing and not exact_repeat and not short_speech and not low_nrc"
# native_* markers are French-specific: in the Italian file they are constant or ~always 0 -> do not use them for Italy.
ITALY_UNINFORMATIVE_PREFIX = "native_"


def text_hashes(path: Path, batch_size: int = 20_000) -> np.ndarray:
    """64-bit hash of clean_text, read in batches (the full text column does not fit in a small RAM)."""
    pf = pq.ParquetFile(path)
    parts = [pd.util.hash_pandas_object(b.column(0).to_pandas().fillna(""), index=False).to_numpy()
             for b in pf.iter_batches(batch_size=batch_size, columns=["clean_text"])]
    return np.concatenate(parts)


def quality_flags(path: Path) -> pd.DataFrame:
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    cols = [c for c in ("id", "source", "date", "log_n_words", "nrc_hit_count_log") if c in names]
    q = pf.read(columns=cols).to_pandas()
    q.insert(0, "row", np.arange(len(q)))
    if "source" not in q:
        q["source"] = path.stem
    q["n_words"] = np.expm1(q.pop("log_n_words")).round().astype("int32")
    q["nrc_hits"] = np.expm1(q.pop("nrc_hit_count_log")).round().astype("int32")
    q["date_missing"] = q["date"].isna()
    q["short_speech"] = q["n_words"] < SHORT_WORDS
    q["low_nrc"] = q["nrc_hits"] <= LOW_NRC_HITS
    q["no_nrc"] = q["nrc_hits"] == 0
    h = text_hashes(path)
    q["duplicate_text"] = pd.Series(h).duplicated(keep=False).to_numpy()
    key = pd.DataFrame({"h": h, "date": q["date"].to_numpy(), "source": q["source"].to_numpy()})
    q["exact_repeat"] = (key.duplicated(keep="first").to_numpy() & ~q["date_missing"].to_numpy()
                         & (q["n_words"] >= REPEAT_MIN_WORDS).to_numpy())
    q["analysis_keep"] = q.eval(KEEP_RULE)
    return q.drop(columns=["date"])


def shrinkage_k(path: Path, axis: str, min_hits: int = 3, max_hits: int = 300) -> pd.DataFrame:
    """Unsupervised estimate of how much to trust an NRC mean computed on n words.

    Model: observed mean of a speech with n matched words = true speech level + word noise / sqrt(n),
    so Var(score | n) = tau2 + sigma2 / n. Fitting this line across n gives k = sigma2 / tau2:
    the shrunk score (n * score + k * prior) / (n + k) weights each speech by its reliability.
    Fitted per parliament (their variances differ) and from `min_hits` words: with 1-2 words the
    variance does not follow the 1/n law (repeated formulas), and including them gives a negative tau2.
    """
    t = pq.read_table(path, columns=["source", "nrc_hit_count_log", f"nrc_{axis}_mean"]).to_pandas()
    t["n"] = np.expm1(t["nrc_hit_count_log"]).round()
    t = t[t["n"].between(min_hits, max_hits)]
    rows = []
    for source, g in t.groupby("source", observed=True):
        stats = g.groupby("n")[f"nrc_{axis}_mean"].agg(["var", "size"]).query("size >= 100")
        sigma2, tau2 = np.polyfit(1.0 / stats.index.to_numpy(), stats["var"].to_numpy(), 1,
                                  w=np.sqrt(stats["size"].to_numpy()))
        rows.append({"axis": axis, "source": source, "sigma2": sigma2, "tau2": tau2,
                     "k": sigma2 / tau2 if tau2 > 0 else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    summary = {}
    for name, fname in FILES.items():
        path = DATA / fname
        q = quality_flags(path)
        q.to_parquet(DATA / f"quality_{name}.parquet", index=False)
        flags = ["date_missing", "short_speech", "low_nrc", "no_nrc", "duplicate_text", "exact_repeat", "analysis_keep"]
        summary[name] = (q.groupby("source", observed=True)[flags].mean() * 100).round(2)
        print(f"\n=== {name}: {len(q):,} rows -> data/quality_{name}.parquet  (% of rows)")
        print(summary[name].to_string())
    print("\n=== Shrinkage for short speeches (train, unsupervised)")
    print(pd.concat([shrinkage_k(DATA / FILES["train"], a) for a in ("V", "A")]).round(5).to_string(index=False))
    it = pq.ParquetFile(DATA / FILES["italia"]).schema_arrow.names
    print(f"\nItaly: ignore {sum(c.startswith(ITALY_UNINFORMATIVE_PREFIX) for c in it)} '{ITALY_UNINFORMATIVE_PREFIX}*' columns (French-specific markers).")


if __name__ == "__main__":
    main()
