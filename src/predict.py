# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Inférence seule (tâche 1) : charge le modèle exporté par task1_pipeline.ipynb et prédit.

C'est ce script qu'on lance pendant l'évaluation du code (prétraitement + inférence, sans réentraîner) :

    python src/predict.py --bundle chemin/vers/inference --input data/test.parquet --nrows 10000

Le dossier `inference/` est créé par task1_pipeline.ipynb dans le dossier du run, sur le Drive
(`team5/task1_outputs/run_.../inference/`) : le télécharger tel quel avant l'évaluation.
Il contient `inference_config.json`, un modèle LightGBM par cible et, si le texte est utilisé,
le vectoriseur TF-IDF et un Ridge par cible.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

NON_FEATURE_COLUMNS = {"id", "clean_text", "date", "source"}


# --- BEGIN prepare_features (code identique dans task1_pipeline.ipynb) ---
def prepare_features(frame: pd.DataFrame, source_categories: list) -> pd.DataFrame:
    """Prétraitement commun à l'entraînement et à l'inférence.

    Ajoute l'année, le mois et le parlement en variable catégorielle (catégories figées),
    passe les variables numériques en float32 et remplace les infinis par des valeurs manquantes
    (LightGBM les gère). Ne modifie pas `frame` en place.
    """
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["year"] = out["date"].dt.year.astype("float32")
    out["month"] = out["date"].dt.month.astype("float32")
    out["source"] = out["source"].astype("string")
    out["source_cat"] = pd.Categorical(out["source"].astype(str), categories=source_categories)
    numeric = [column for column in out.columns
               if column not in NON_FEATURE_COLUMNS and column != "source_cat"
               and pd.api.types.is_numeric_dtype(out[column])]
    out[numeric] = out[numeric].astype("float32").replace([np.inf, -np.inf], np.nan)
    return out
# --- END prepare_features ---


def add_ridge_features(frame: pd.DataFrame, bundle_dir: Path, config: dict) -> pd.DataFrame:
    """Ajoute la prédiction Ridge (TF-IDF du texte) de chaque cible comme variable."""
    vectorizer = joblib.load(bundle_dir / config["tfidf_file"])
    matrix = vectorizer.transform(frame["clean_text"].fillna("").astype(str))
    ridge_columns = {
        f"ridge_{target}": joblib.load(bundle_dir / ridge_file).predict(matrix).astype("float32")
        for target, ridge_file in config["ridge_files"].items()
    }
    return pd.concat([frame, pd.DataFrame(ridge_columns, index=frame.index)], axis=1)


def read_input(path: Path, nrows: int | None) -> pd.DataFrame:
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
        return frame.head(nrows) if nrows else frame
    # id lu comme texte : évite les « 295300.0 » dans le fichier de soumission.
    return pd.read_csv(path, nrows=nrows, dtype={"id": "string"})


def predict(frame: pd.DataFrame, bundle_dir: Path) -> pd.DataFrame:
    config = json.loads((bundle_dir / "inference_config.json").read_text(encoding="utf-8"))
    features = prepare_features(frame, config["source_categories"])
    if config.get("ridge_files"):
        features = add_ridge_features(features, bundle_dir, config)
    missing = [column for column in config["feature_columns"] if column not in features.columns]
    if missing:
        raise ValueError(f"Variables absentes de l'entrée : {missing[:10]}")
    X = features[config["feature_columns"]]

    submission = pd.DataFrame({"id": frame["id"].astype("string").to_numpy()})
    for target in config["targets"]:
        model_files = config["model_files"][target]
        prediction = np.zeros(len(X))
        for model_file in model_files:
            booster = lgb.Booster(model_file=str(bundle_dir / model_file))
            prediction += booster.predict(X) / len(model_files)
        submission[target] = prediction.astype("float32")
    return submission


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True, help="dossier inference/ exporté par le notebook")
    parser.add_argument("--input", type=Path, required=True, help="x_test (.parquet ou .csv)")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--nrows", type=int, default=None, help="limiter aux N premières lignes (ex. 10000)")
    args = parser.parse_args()

    start = time.time()
    frame = read_input(args.input, args.nrows)
    submission = predict(frame, args.bundle)
    if submission.isna().any().any():
        raise RuntimeError("Prédictions manquantes.")
    if not submission["id"].is_unique:
        raise RuntimeError("Identifiants dupliqués dans l'entrée.")
    submission.to_csv(args.output, index=False)
    print(f"{len(submission):,} prédictions -> {args.output} en {time.time() - start:.1f} s")
    print("Colonnes :", list(submission.columns))


if __name__ == "__main__":
    main()
