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

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "final"
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
SOURCES = ["assemblee", "senat"]          # French parliaments, flagged explicitly
SEED = 42
PARAMS = {"objective": "l2", "learning_rate": 0.08, "num_leaves": 127, "min_data_in_leaf": 100, "seed": SEED,
          "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1}


def read_input(path: Path, nrows: int = 0) -> pd.DataFrame:
    """Read the first `nrows` rows (0 = all) of a CSV or Parquet file without loading the rest."""
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, nrows=nrows or None, low_memory=False)
    if not nrows:
        return pq.read_table(path).to_pandas()
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=nrows))
    return batch.to_pandas()


def build_features(df: pd.DataFrame, columns: list | None = None) -> pd.DataFrame:
    """Provided numeric features + parliament flags + year + '!' / '?' counts of the original text."""
    text = df["clean_text"].fillna("").astype(str)
    X = df.drop(columns=["id", "clean_text", "date", "source"]).select_dtypes("number").astype("float32").copy()
    src = df["source"].astype(str)
    extra = {"excl_log": np.log1p(text.str.count("!")),
             "quest_log": np.log1p(text.str.count(r"\?")),
             "year": pd.to_datetime(df["date"], errors="coerce").dt.year}
    extra.update({f"is_{s}": src == s for s in SOURCES})
    extra.update({f"is_{s}": src.str.lower().str.contains(s) for s in ("uk", "us")})
    X = pd.concat([X, pd.DataFrame(extra, index=X.index).astype("float32")], axis=1)
    return X if columns is None else X[columns]


def ccc(a: np.ndarray, b: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    return float(2 * np.mean((a - a.mean()) * (b - b.mean())) / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def load_teacher(path: Path, ids: pd.Series, target: str) -> np.ndarray:
    """Teacher values of one axis, aligned on `ids`."""
    return pd.read_csv(path, dtype={"id": str}).set_index("id")[target].loc[ids].to_numpy(float)


def fit(input_path: Path, teachers: dict, rounds: int) -> None:
    """Distil the teacher file of each axis given; early stopping on a 10 % split, fidelity on an untouched 20 % split."""
    df = read_input(input_path)
    ids = df["id"].astype(str).reset_index(drop=True)
    X = build_features(df)
    del df
    part = np.random.default_rng(SEED).random(len(X))
    train, valid, test = part < 0.7, (part >= 0.7) & (part < 0.8), part >= 0.8
    MODELS.mkdir(parents=True, exist_ok=True)
    config = MODELS / "config.json"
    report = json.loads(config.read_text()) if config.exists() else {"fidelity": {}}
    report["columns"] = list(X.columns)
    for t, path in teachers.items():
        y = load_teacher(path, ids, t)
        dtrain = lgb.Dataset(X[train], y[train])
        model = lgb.train(PARAMS, dtrain, rounds, valid_sets=[lgb.Dataset(X[valid], y[valid], reference=dtrain)],
                          callbacks=[lgb.early_stopping(40, verbose=False)])
        p = model.predict(X[test])
        report["fidelity"][t] = {"ccc": ccc(y[test], p), "r": float(np.corrcoef(y[test], p)[0, 1]), "n": int(test.sum()),
                                  "teacher": path.name}
        model.save_model(MODELS / f"{t}.txt")
        print(t, report["fidelity"][t], "trees", model.num_trees(), flush=True)
    config.write_text(json.dumps(report, indent=1))


def predict_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-processing + inference on a data frame with the organisers' columns."""
    missing = {"id", "clean_text", "date", "source"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    columns = json.loads((MODELS / "config.json").read_text())["columns"]
    X = build_features(df, columns)
    out = pd.DataFrame({"id": df["id"].astype(str).to_numpy()})
    for t in TARGETS:
        out[t] = np.clip(lgb.Booster(model_file=str(MODELS / f"{t}.txt")).predict(X), 0, 1)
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
        teachers = {t: p for t, p in zip(TARGETS, (a.teacher_valence, a.teacher_arousal)) if p}
        if not teachers:
            ap.error("give --teacher-valence and/or --teacher-arousal")
        fit(a.input, teachers, a.rounds)
    else:
        predict(a.input, a.output, a.nrows)


if __name__ == "__main__":
    main()
