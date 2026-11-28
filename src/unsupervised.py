# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Tâche 1 non supervisée : score lexical NRC corrigé de l'effet de longueur, puis mis à l'échelle.

Constat (échantillon de 10 000 discours) : l'écart-type de nrc_V_mean vaut 0,15 pour les discours
de 5 mots ou moins et 0,026 au-delà de 100 mots. Le lexique est très bruité sur les textes courts
et écrasé vers la moyenne sur les textes longs (moyenne sur beaucoup de mots neutres). On standardise
donc le score à l'intérieur de chaque tranche de longueur, puis on le remet à l'échelle voulue.

Deux étapes, comme un modèle classique :
    python src/unsupervised.py fit --train data/train.parquet --out models/unsup_config.json
    python src/unsupervised.py predict --config models/unsup_config.json --input data/test.parquet \
        --template y_test_zero.csv --output submission.csv [--stretch 1.0] [--nrows 10000]

`fit` n'utilise aucune étiquette : seulement les statistiques des variables du train.
`predict` est l'inférence seule (évaluation du code) : rapide et déterministe.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {"valence_chunks_weighted_mean": "nrc_V_mean", "arousal_chunks_weighted_mean": "nrc_A_mean"}
N_BINS = 20


def length_bin(log_n_words: pd.Series, edges: list) -> np.ndarray:
    """Numéro de tranche de longueur (bornes figées à l'entraînement)."""
    return np.clip(np.searchsorted(edges, log_n_words.to_numpy(), side="right") - 1, 0, len(edges) - 2)


def fit(train: pd.DataFrame) -> dict:
    """Bornes des tranches (quantiles de longueur) et moyenne / écart-type du score dans chaque tranche."""
    edges = np.unique(np.quantile(train["log_n_words"], np.linspace(0, 1, N_BINS + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    bins = length_bin(train["log_n_words"], list(edges))
    no_match = train["nrc_hit_count_log"].to_numpy() == 0
    config = {"edges": [float(e) for e in edges], "targets": {}}
    for target, column in TARGETS.items():
        values = train[column].to_numpy(dtype="float64")
        stats = pd.DataFrame({"bin": bins[~no_match], "v": values[~no_match]}).groupby("bin")["v"].agg(["mean", "std"])
        config["targets"][target] = {
            "source_column": column,
            "global_mean": float(values[~no_match].mean()),
            "global_std": float(values[~no_match].std()),
            "bin_mean": stats["mean"].reindex(range(len(edges) - 1)).ffill().bfill().tolist(),
            "bin_std": stats["std"].reindex(range(len(edges) - 1)).ffill().bfill().tolist(),
        }
    return config


def predict(frame: pd.DataFrame, config: dict, stretch: float = 1.0, length_correction: bool = True) -> pd.DataFrame:
    """Score par cible : z-score dans la tranche de longueur, ramené à moyenne globale et écart-type x stretch."""
    bins = length_bin(frame["log_n_words"], config["edges"])
    no_match = frame["nrc_hit_count_log"].to_numpy() == 0
    out = pd.DataFrame({"id": frame["id"].astype("string").reset_index(drop=True)})
    for target, params in config["targets"].items():
        values = frame[params["source_column"]].to_numpy(dtype="float64")
        if length_correction:
            mean = np.asarray(params["bin_mean"])[bins]
            std = np.asarray(params["bin_std"])[bins]
        else:
            mean, std = params["global_mean"], params["global_std"]
        z = (values - mean) / std
        z[no_match] = 0.0                       # aucun mot reconnu : on ne sait rien, on prédit la moyenne
        z = np.clip(z, -4, 4)                   # quelques valeurs extrêmes ne doivent pas dominer
        out[target] = (params["global_mean"] + stretch * params["global_std"] * z).clip(0, 1).astype("float32")
    return out


def read_table(path: Path, columns=None, nrows=None) -> pd.DataFrame:
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=columns)
        return frame.head(nrows) if nrows else frame
    return pd.read_csv(path, usecols=columns, nrows=nrows, dtype={"id": "string"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_fit = sub.add_parser("fit")
    p_fit.add_argument("--train", type=Path, required=True)
    p_fit.add_argument("--out", type=Path, required=True)
    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--config", type=Path, required=True)
    p_pred.add_argument("--input", type=Path, required=True)
    p_pred.add_argument("--output", type=Path, required=True)
    p_pred.add_argument("--template", type=Path, default=None, help="y_test_zero.csv : contrôle des id et en-têtes")
    p_pred.add_argument("--stretch", type=float, default=1.0)
    p_pred.add_argument("--no-length-correction", action="store_true")
    p_pred.add_argument("--nrows", type=int, default=None)
    args = parser.parse_args()

    columns = ["id", "log_n_words", "nrc_hit_count_log"] + list(TARGETS.values())
    start = time.time()
    if args.command == "fit":
        config = fit(read_table(args.train, columns))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(config, indent=2))
        print(f"Configuration écrite : {args.out} ({time.time() - start:.1f} s)")
        return

    config = json.loads(args.config.read_text())
    frame = read_table(args.input, columns, args.nrows)
    submission = predict(frame, config, args.stretch, not args.no_length_correction)
    if args.template is not None and args.nrows is None:
        template = pd.read_csv(args.template, dtype={"id": "string"})
        if list(submission.columns) != list(template.columns):
            raise ValueError(f"En-têtes différents du gabarit : {list(template.columns)}")
        if len(submission) != len(template) or not (submission["id"].astype(str).to_numpy() == template["id"].astype(str).to_numpy()).all():
            raise ValueError("Ordre des id différent du gabarit.")
    submission.to_csv(args.output, index=False)
    stats = submission.iloc[:, 1:].agg(["mean", "std"]).round(3).to_dict()
    print(f"{len(submission):,} prédictions -> {args.output} en {time.time() - start:.1f} s ; {stats}")


if __name__ == "__main__":
    main()
