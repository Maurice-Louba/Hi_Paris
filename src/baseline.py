# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""[REMPLACÉ par src/task1_pipeline.ipynb + src/predict.py le 28/11 — conservé pour mémoire]

Baseline: one LightGBM regressor per target, 5-fold CV stratified by parliament.

Real run (once y_train is released):
    python src/baseline.py --y path/to/y_train.csv [--targets valence arousal] [--sample 200000]
    y file must contain an `id` column + one column per target.
Pipeline check while targets are missing (proxy targets = NRC lexicon means,
all nrc_* / ctx_* columns are dropped so the proxy is not trivially leaked):
    python src/baseline.py --demo --sample 100000
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
NON_FEATURES = ["id", "clean_text", "date", "source"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["year"] = df["date"].dt.year.astype("float32")
    df["month"] = df["date"].dt.month.astype("float32")
    df["source_cat"] = df["source"].astype("category")
    return df


def metric(y_true, y_pred) -> dict:
    # Placeholder until the official metric is announced: RMSE + R2.
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--y", type=Path)
    ap.add_argument("--targets", nargs="*")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    tr = pd.read_parquet(ROOT / "data" / "train.parquet")
    te = pd.read_parquet(ROOT / "data" / "test.parquet")
    if args.sample:
        tr = tr.groupby("source", group_keys=False).sample(
            n=args.sample // 4, random_state=SEED)

    if args.demo:
        targets = ["nrc_V_mean", "nrc_A_mean"]
        Y = tr[targets].copy()
        leak = [c for c in tr.columns if c.startswith(("nrc_", "ctx_"))]
        tr, te = tr.drop(columns=leak), te.drop(columns=leak)
    else:
        y = pd.read_csv(args.y)
        targets = args.targets or [c for c in y.columns if c != "id"]
        y["id"] = y["id"].astype("string")
        tr = tr.merge(y[["id"] + targets], on="id", how="inner")
        Y = tr[targets]
        tr = tr.drop(columns=targets)
    print(f"train {tr.shape}, test {te.shape}, targets {targets}")

    tr, te = add_features(tr), add_features(te)
    feats = [c for c in tr.columns if c not in NON_FEATURES]

    params = dict(objective="regression", learning_rate=0.05, num_leaves=127,
                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=1.0, n_estimators=5000,
                  random_state=SEED, n_jobs=-1, verbose=-1)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    results, test_pred = {}, pd.DataFrame({"id": te["id"]})
    for t in targets:
        oof = np.zeros(len(tr)); pred = np.zeros(len(te)); t0 = time.time()
        for k, (i_tr, i_va) in enumerate(skf.split(tr, tr["source"])):
            m = lgb.LGBMRegressor(**params)
            m.fit(tr.iloc[i_tr][feats], Y[t].iloc[i_tr],
                  eval_set=[(tr.iloc[i_va][feats], Y[t].iloc[i_va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            oof[i_va] = m.predict(tr.iloc[i_va][feats])
            pred += m.predict(te[feats]) / args.folds
            print(f"  {t} fold {k}: {metric(Y[t].iloc[i_va], oof[i_va])} iters={m.best_iteration_}")
        overall = metric(Y[t], oof)
        per_src = {s: metric(Y[t][tr["source"] == s], oof[(tr["source"] == s).values])
                   for s in tr["source"].unique()}
        results[t] = {"overall": overall, "per_source": per_src, "minutes": round((time.time() - t0) / 60, 1)}
        print(f"{t} OOF: {overall}")
        test_pred[t] = pred
        imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
        results[t]["top_features"] = imp.head(15).index.tolist()

    tag = "demo" if args.demo else "real"
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"baseline_{tag}.json").write_text(json.dumps(results, indent=2))
    (ROOT / "submissions").mkdir(exist_ok=True)
    if not args.demo:
        test_pred.to_csv(ROOT / "submissions" / "baseline_lgbm.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
