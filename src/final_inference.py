# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Task 1: standalone inference, distilled from the team's final submission.

The final submissions are blends of several signals (valence #68: src/build_final.py, arousal #71:
src/build_71.py) whose intermediate files are not versioned.
`fit` trains one LightGBM model per axis, from scratch, to reproduce THAT BLEND (our own predictions, no label, no
pre-trained model) from the provided features and the "!" counts of the text. `predict` needs only the saved models.
The result approximates the submission; it is not identical to it. `fit` prints the held-out agreement (20 % of the
speeches), which measures fidelity to the blend and NOT accuracy on the hidden target.

    python src/final_inference.py fit --input data/test.parquet \\
        --teacher-valence submissions/submission_68_final_valence.csv \\
        --teacher-arousal submissions/submission_71_finalA.csv
    python src/final_inference.py predict --input train.csv --output preds.csv --nrows 10000      # CSV or Parquet
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# --- Configuration ---
# Project root: this file is in src/, so one level up. Paths do not depend on the current directory.
ROOT = Path(__file__).resolve().parents[1]
# Checkpoint: one LightGBM text file per axis + config.json (feature order, fidelity). Not versioned.
MODELS = ROOT / "models" / "final"
# The two columns to predict, in the order of the submission template.
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
SOURCES = ["assemblee", "senat"]          # French parliaments, flagged explicitly
# Fixed seed, so that the split and the training can be reproduced.
SEED = 42
# LightGBM: squared error, at most 127 leaves per tree, at least 100 speeches per leaf (limits overfitting);
# each tree sees 60 % of the features and 80 % of the rows (regularisation and speed).
PARAMS = {"objective": "l2", "learning_rate": 0.08, "num_leaves": 127, "min_data_in_leaf": 100, "seed": SEED,
          "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1}


def read_input(path: Path, nrows: int = 0) -> pd.DataFrame:
    """Read the first `nrows` rows (0 = all) of a CSV or Parquet file without loading the rest."""
    # CSV: pandas stops after `nrows` rows. `nrows or None`: 0 means "the whole file".
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, nrows=nrows or None, low_memory=False)
    # Parquet, whole file.
    if not nrows:
        return pq.read_table(path).to_pandas()
    # Parquet, first rows only: read a single batch.
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=nrows))
    return batch.to_pandas()


def build_features(df: pd.DataFrame, columns: list | None = None) -> pd.DataFrame:
    """Provided numeric features + parliament flags + year + '!' / '?' counts of the original text."""
    # A missing text becomes an empty string (count of "!" = 0) instead of an error.
    text = df["clean_text"].fillna("").astype(str)
    # Every numeric feature provided by the organisers. The identifier, text, date and parliament are removed here:
    # they are not usable as they are, and the id must not be a feature. float32 halves the memory.
    X = df.drop(columns=["id", "clean_text", "date", "source"]).select_dtypes("number").astype("float32").copy()
    # Features added by us:
    src = df["source"].astype(str)
    # log(1 + n): the 10th "!" matters less than the first. "!" is the main arousal signal of our blends.
    # An unreadable date becomes a missing year, which LightGBM handles.
    extra = {"excl_log": np.log1p(text.str.count("!")),
             "quest_log": np.log1p(text.str.count(r"\?")),
             "year": pd.to_datetime(df["date"], errors="coerce").dt.year}
    # One 0/1 flag per parliament: punctuation and transcription conventions differ between them.
    extra.update({f"is_{s}": src == s for s in SOURCES})
    extra.update({f"is_{s}": src.str.lower().str.contains(s) for s in ("uk", "us")})
    # Add all the new columns at once (faster than one by one).
    X = pd.concat([X, pd.DataFrame(extra, index=X.index).astype("float32")], axis=1)
    # At inference, use exactly the columns of the training, in the same order.
    return X if columns is None else X[columns]


def ccc(a: np.ndarray, b: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    # 2 cov / (var_a + var_b + gap between the means squared): penalises a bad correlation, scale or level.
    return float(2 * np.mean((a - a.mean()) * (b - b.mean())) / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def load_teacher(path: Path, ids: pd.Series, target: str) -> np.ndarray:
    """Teacher values of one axis, aligned on `ids`."""
    # Align by id, never by row position.
    return pd.read_csv(path, dtype={"id": str}).set_index("id")[target].loc[ids].to_numpy(float)


def fit(input_path: Path, teachers: dict, rounds: int) -> None:
    """Distil the teacher file of each axis given; early stopping on a 10 % split, fidelity on an untouched 20 % split."""
    # 1. Load the speeches and build the features.
    df = read_input(input_path)
    ids = df["id"].astype(str).reset_index(drop=True)
    X = build_features(df)
    del df
    # 2. Random split: 70 % training, 10 % validation (early stopping), 20 % test (never used for training).
    part = np.random.default_rng(SEED).random(len(X))
    train, valid, test = part < 0.7, (part >= 0.7) & (part < 0.8), part >= 0.8
    MODELS.mkdir(parents=True, exist_ok=True)
    # Keep the previous report, so that one axis can be retrained without losing the other.
    config = MODELS / "config.json"
    report = json.loads(config.read_text()) if config.exists() else {"fidelity": {}}
    report["columns"] = list(X.columns)
    # 3. One independent model per axis. y = OUR submitted predictions (the "teacher"), not the hidden target.
    for t, path in teachers.items():
        y = load_teacher(path, ids, t)
        dtrain = lgb.Dataset(X[train], y[train])
        # Stops if the validation error has not improved for 40 trees; otherwise `rounds` trees (600 by default).
        model = lgb.train(PARAMS, dtrain, rounds, valid_sets=[lgb.Dataset(X[valid], y[valid], reference=dtrain)],
                          callbacks=[lgb.early_stopping(40, verbose=False)])
        # 4. Fidelity: agreement with the teacher on the 20 % never seen in training.
        p = model.predict(X[test])
        report["fidelity"][t] = {"ccc": ccc(y[test], p), "r": float(np.corrcoef(y[test], p)[0, 1]), "n": int(test.sum()),
                                  "teacher": path.name}
        model.save_model(MODELS / f"{t}.txt")
        print(t, report["fidelity"][t], "trees", model.num_trees(), flush=True)
    # 5. Save the feature order, required by predict_frame.
    config.write_text(json.dumps(report, indent=1))


def predict_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-processing + inference on a data frame with the organisers' columns."""
    # 1. Check the input first: a clear message rather than an obscure error later.
    missing = {"id", "clean_text", "date", "source"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    # 2. Pre-processing, with the feature order saved at training time.
    columns = json.loads((MODELS / "config.json").read_text())["columns"]
    X = build_features(df, columns)
    # 3. Inference: load each saved model and predict. No training here.
    out = pd.DataFrame({"id": df["id"].astype(str).to_numpy()})
    for t in TARGETS:
        # Trees can slightly leave [0, 1], the range of the target: clip.
        out[t] = np.clip(lgb.Booster(model_file=str(MODELS / f"{t}.txt")).predict(X), 0, 1)
    # 4. Never return an incomplete result.
    if out.isna().any().any():
        raise ValueError("missing predictions")
    return out


def predict(input_path: Path, output: Path, nrows: int) -> None:
    """Pre-processing + inference only; checks the format before writing."""
    t0 = time.time()
    out = predict_frame(read_input(input_path, nrows))
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(f"{len(out):,} speeches -> {output} ({time.time() - t0:.1f}s)")


def main():
    # Two commands: `fit` (training, done once) and `predict` (inference only).
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--input", type=Path, required=True)
    f.add_argument("--teacher-valence", type=Path)
    f.add_argument("--teacher-arousal", type=Path)
    f.add_argument("--rounds", type=int, default=600)
    p = sub.add_parser("predict")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--nrows", type=int, default=0)
    a = ap.parse_args()
    if a.command == "fit":
        # Only the axes for which a teacher file is given are trained.
        teachers = {t: p for t, p in zip(TARGETS, (a.teacher_valence, a.teacher_arousal)) if p}
        if not teachers:
            ap.error("give --teacher-valence and/or --teacher-arousal")
        fit(a.input, teachers, a.rounds)
    else:
        predict(a.input, a.output, a.nrows)


if __name__ == "__main__":
    main()
