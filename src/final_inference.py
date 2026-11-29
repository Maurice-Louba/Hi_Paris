# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Task 1: standalone inference, distilled from the team's final submission.

The final submission is a blend of several signals (src/build_final.py) whose intermediate files are not versioned.
`fit` trains one LightGBM model per axis, from scratch, to reproduce THAT BLEND (our own predictions, no label, no
pre-trained model) from the provided features and the "!" counts of the text. `predict` needs only the saved models.
The result approximates the submission; it is not identical to it. `fit` prints the held-out agreement (20 % of the
speeches), which measures fidelity to the blend and NOT accuracy on the hidden target.

    python src/final_inference.py fit --input data/test.parquet --teacher submissions/submission_68_final_valence.csv
    python src/final_inference.py predict --input data/test.parquet --output preds.csv --nrows 10000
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
    """Read the first `nrows` rows (0 = all) without loading the rest of the file."""
    if not nrows:
        return pq.read_table(path).to_pandas()
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=nrows))
    return batch.to_pandas()


def build_features(df: pd.DataFrame, columns: list | None = None) -> pd.DataFrame:
    """Provided numeric features + parliament flags + year + '!' / '?' counts of the original text."""
    text = df["clean_text"].fillna("").astype(str)
    X = df.drop(columns=["id", "clean_text", "date", "source"]).astype("float32")
    X["excl_log"] = np.log1p(text.str.count("!")).astype("float32")
    X["quest_log"] = np.log1p(text.str.count(r"\?")).astype("float32")
    X["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year.astype("float32")
    src = df["source"].astype(str)
    for s in SOURCES:
        X[f"is_{s}"] = (src == s).astype("float32")
    for s in ("uk", "us"):
        X[f"is_{s}"] = src.str.lower().str.contains(s).astype("float32")
    return X if columns is None else X[columns]


def ccc(a: np.ndarray, b: np.ndarray) -> float:
    """Lin's concordance correlation coefficient."""
    return float(2 * np.mean((a - a.mean()) * (b - b.mean())) / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def fit(input_path: Path, teacher_path: Path, rounds: int) -> None:
    """Distil the teacher file; early stopping on a 10 % split, fidelity on an untouched 20 % split."""
    df = read_input(input_path)
    teacher = pd.read_csv(teacher_path, dtype={"id": str})
    if not teacher["id"].equals(df["id"].astype(str).reset_index(drop=True)):
        teacher = teacher.set_index("id").loc[df["id"].astype(str)].reset_index()
    X = build_features(df)
    del df
    part = np.random.default_rng(SEED).random(len(X))
    train, valid, test = part < 0.7, (part >= 0.7) & (part < 0.8), part >= 0.8
    MODELS.mkdir(parents=True, exist_ok=True)
    report = {"columns": list(X.columns), "fidelity": {}}
    for t in TARGETS:
        y = teacher[t].to_numpy(float)
        dtrain = lgb.Dataset(X[train], y[train])
        model = lgb.train(PARAMS, dtrain, rounds, valid_sets=[lgb.Dataset(X[valid], y[valid], reference=dtrain)],
                          callbacks=[lgb.early_stopping(40, verbose=False)])
        p = model.predict(X[test])
        report["fidelity"][t] = {"ccc": ccc(y[test], p), "r": float(np.corrcoef(y[test], p)[0, 1]), "n": int(test.sum())}
        model.save_model(MODELS / f"{t}.txt")
        print(t, report["fidelity"][t], "trees", model.num_trees(), flush=True)
    (MODELS / "config.json").write_text(json.dumps(report, indent=1))


def predict(input_path: Path, output: Path, nrows: int) -> None:
    """Pre-processing + inference only; checks the format before writing."""
    t0 = time.time()
    columns = json.loads((MODELS / "config.json").read_text())["columns"]
    df = read_input(input_path, nrows)
    X = build_features(df, columns)
    out = pd.DataFrame({"id": df["id"].astype(str)})
    for t in TARGETS:
        out[t] = np.clip(lgb.Booster(model_file=str(MODELS / f"{t}.txt")).predict(X), 0, 1)
    if out.isna().any().any():
        raise ValueError("missing predictions")
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(f"{len(out):,} speeches -> {output} ({time.time() - t0:.1f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--input", type=Path, required=True)
    f.add_argument("--teacher", type=Path, required=True)
    f.add_argument("--rounds", type=int, default=600)
    p = sub.add_parser("predict")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--nrows", type=int, default=0)
    a = ap.parse_args()
    if a.command == "fit":
        fit(a.input, a.teacher, a.rounds)
    else:
        predict(a.input, a.output, a.nrows)


if __name__ == "__main__":
    main()
