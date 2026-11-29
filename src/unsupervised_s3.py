# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Tâche 1 non supervisée : scores d'émotion construits sans étiquette, mis à l'échelle de NRC.

Modes par cible (--valence / --arousal) :
- nrc        : lexique NRC brut (standardisé sur le train) ;
- length     : H1, écart à la moyenne de la tranche de longueur rééchelonné (le lexique est très bruité
               sur les textes courts et écrasé vers la moyenne sur les longs) ; le niveau moyen de
               chaque tranche est conservé ;
- composite  : H4 (valence) / H8 (arousal), moyenne pondérée de z-scores de plusieurs variables,
               dont les marques d'emphase pour l'arousal (« ! », intensificateurs).
Option --views (modes nrc / length) : H3, moyenne du lexique et de ses prédictions par d'autres vues
du même texte (TF-IDF du texte original, variables denses sans NRC), entraînées par nous (--denoise).

Le score final est toujours ramené à la moyenne et à l'écart-type de NRC sur le train, multiplié par
--stretch-valence / --stretch-arousal (H2). Aucune étiquette n'est utilisée nulle part.

    python src/unsupervised_s3.py fit --train data/train.parquet --out models/unsup_config.json [--denoise]
    python src/unsupervised_s3.py predict --config models/unsup_config.json --input data/test.parquet \\
        --template y_test_zero.csv --output submission.csv \\
        [--valence nrc|length|composite] [--arousal nrc|length|composite] \\
        [--stretch-valence 1.0] [--stretch-arousal 1.0] [--views lexique,texte,dense] [--nrows 10000]

`predict` est l'inférence seule (évaluation du code) : toutes les statistiques viennent du train.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGETS = {"valence_chunks_weighted_mean": "nrc_V_mean", "arousal_chunks_weighted_mean": "nrc_A_mean"}
N_BINS = 20

# Composites : moyenne de z-scores par groupe, puis somme pondérée des groupes.
# Exclues volontairement : variables de transcription propres à un parlement (majuscules du Congrès,
# ponctuation répétée du Sénat), qui mesurent la façon de transcrire, pas l'émotion.
COMPOSITES = {
    "valence_chunks_weighted_mean": {
        "groupes": {
            "lexique": {"nrc_V_mean": 1, "nrc_V_fraction_above_060": 1, "nrc_V_fraction_below_040": -1,
                        "ctx_extreme_positive_fraction": 1, "ctx_extreme_negative_fraction": -1},
            "rhetorique": {"en_thanks_density": 1, "en_positive_frame_density": 1,
                           "en_negative_frame_density": -1, "en_confrontation_density": -1},
        },
        "poids": {"lexique": 2 / 3, "rhetorique": 1 / 3},
    },
    "arousal_chunks_weighted_mean": {
        "groupes": {
            "lexique": {"nrc_A_mean": 1, "ctx_high_arousal_fraction": 1},
            "emphase": {"exclamation_present": 1, "native_exclamation_sentence_fraction": 1,
                        "en_intensifier_density": 1, "en_emphasis_density": 1},
        },
        "poids": {"lexique": 0.5, "emphase": 0.5},
    },
}
COMPOSITE_COLUMNS = sorted({c for spec in COMPOSITES.values() for g in spec["groupes"].values() for c in g})
BASE_COLUMNS = ["id", "log_n_words", "nrc_hit_count_log"] + sorted(set(TARGETS.values()) | set(COMPOSITE_COLUMNS))

DENOISE_SAMPLE = 400_000             # discours du train utilisés pour entraîner les vues (mémoire d'un portable)
EXCLUDED_PREFIXES = ("nrc_", "ctx_")  # la vue dense ne voit jamais le lexique qu'elle doit débruiter
META = {"id", "clean_text", "date", "source"}


# ----------------------------------------------------------------------------- briques
def length_bin(log_n_words: pd.Series, edges: list) -> np.ndarray:
    """Numéro de tranche de longueur (bornes figées à l'entraînement)."""
    return np.clip(np.searchsorted(edges, log_n_words.to_numpy(), side="right") - 1, 0, len(edges) - 2)


def lexicon_z(frame: pd.DataFrame, config: dict, target: str, length_correction: bool) -> np.ndarray:
    """Score NRC standardisé (globalement ou dans la tranche de longueur) ; 0 si aucun mot reconnu."""
    params = config["targets"][target]
    values = frame[params["source_column"]].to_numpy(dtype="float64")
    if length_correction:
        bins = length_bin(frame["log_n_words"], config["edges"])
        mean, std = np.asarray(params["bin_mean"])[bins], np.asarray(params["bin_std"])[bins]
    else:
        mean, std = params["global_mean"], params["global_std"]
    z = (values - mean) / std
    z[frame["nrc_hit_count_log"].to_numpy() == 0] = 0.0
    return np.clip(z, -4, 4)


def composite_raw(frame: pd.DataFrame, config: dict, target: str) -> np.ndarray:
    """Somme pondérée des moyennes de z-scores (bornés à ±4) de chaque groupe."""
    spec, total = COMPOSITES[target], np.zeros(len(frame))
    for group, weight in spec["poids"].items():
        parts = []
        for column, sign in spec["groupes"][group].items():
            mean, std = config["feature_stats"][column]
            parts.append(sign * np.clip((frame[column].to_numpy(dtype="float64") - mean) / std, -4, 4))
        total += weight * np.mean(parts, axis=0)
    return total


def composite_z(frame: pd.DataFrame, config: dict, target: str) -> np.ndarray:
    mean, std = config["composite_scale"][target]
    return np.clip((composite_raw(frame, config, target) - mean) / std, -4, 4)


def dense_columns(frame: pd.DataFrame) -> list:
    return [c for c in frame.columns if c not in META and not c.startswith(EXCLUDED_PREFIXES)
            and pd.api.types.is_numeric_dtype(frame[c])]


# ----------------------------------------------------------------------------- apprentissage (sans étiquette)
def fit(train: pd.DataFrame) -> dict:
    """Statistiques du train : tranches de longueur, NRC par tranche, z-scores des composites."""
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
            "global_mean": float(values.mean()),      # échelle de référence = NRC brut (soumission S2)
            "global_std": float(values.std()),
            "bin_mean": stats["mean"].reindex(range(len(edges) - 1)).ffill().bfill().tolist(),
            "bin_std": stats["std"].reindex(range(len(edges) - 1)).ffill().bfill().tolist(),
        }
    config["feature_stats"] = {c: [float(train[c].mean()), float(train[c].std() or 1.0)] for c in COMPOSITE_COLUMNS}
    config["composite_scale"] = {}
    for target in TARGETS:
        raw = composite_raw(train, config, target)
        config["composite_scale"][target] = [float(raw.mean()), float(raw.std())]
    return config


def fit_denoise(train: pd.DataFrame, config: dict, model_dir: Path, seed: int = 42) -> dict:
    """H3 : entraîne les vues « texte » et « dense » à prédire le score lexical (pseudo-cible)."""
    sample = train.sample(n=min(DENOISE_SAMPLE, len(train)), random_state=seed).reset_index(drop=True)
    holdout = np.random.default_rng(seed).random(len(sample)) < 0.2
    text_model = make_pipeline(
        HashingVectorizer(n_features=2 ** 20, ngram_range=(1, 2), alternate_sign=False, norm=None, dtype=np.float32),
        TfidfTransformer(sublinear_tf=True))
    text_matrix = text_model.fit_transform(sample["clean_text"].fillna("").astype(str))
    columns = dense_columns(sample)
    scaler = StandardScaler().fit(sample[columns].fillna(0).to_numpy(dtype="float64"))
    dense_matrix = scaler.transform(sample[columns].fillna(0).to_numpy(dtype="float64"))
    joblib.dump(text_model, model_dir / "view_text_tfidf.joblib")
    joblib.dump(scaler, model_dir / "view_dense_scaler.joblib")
    config["denoise"] = {"text_model": "view_text_tfidf.joblib", "dense_scaler": "view_dense_scaler.joblib",
                         "dense_columns": columns, "targets": {}}
    has_words = sample["nrc_hit_count_log"].to_numpy() > 0
    for target in TARGETS:
        z = lexicon_z(sample, config, target, length_correction=True)
        report, view_stats = {}, {}
        for view, matrix, alpha in (("texte", text_matrix, 3.0), ("dense", dense_matrix, 10.0)):
            check = Ridge(alpha=alpha).fit(matrix[has_words & ~holdout], z[has_words & ~holdout])
            report[f"corr_{view}_lexique_holdout"] = float(np.corrcoef(
                check.predict(matrix[holdout & has_words]), z[holdout & has_words])[0, 1])
            model = Ridge(alpha=alpha).fit(matrix[has_words], z[has_words])
            prediction = model.predict(matrix)
            joblib.dump(model, model_dir / f"view_{view}_{target}.joblib")
            view_stats[view] = {"model": f"view_{view}_{target}.joblib",
                                "mean": float(prediction.mean()), "std": float(prediction.std())}
        config["denoise"]["targets"][target] = {"views": view_stats, "report": report}
        print(target, {k: round(v, 3) for k, v in report.items()})
    return config


# ----------------------------------------------------------------------------- inférence
def view_scores(frame: pd.DataFrame, config: dict, target: str, model_dir: Path, length_correction: bool,
                views: tuple) -> dict:
    """Scores standardisés de chaque vue demandée."""
    scores = {"lexique": lexicon_z(frame, config, target, length_correction)}
    extra = [v for v in views if v != "lexique"]
    if extra:
        info = config["denoise"]
        matrices = {}
        if "texte" in extra:
            matrices["texte"] = joblib.load(model_dir / info["text_model"]).transform(
                frame["clean_text"].fillna("").astype(str))
        if "dense" in extra:
            scaler = joblib.load(model_dir / info["dense_scaler"])
            matrices["dense"] = scaler.transform(frame[info["dense_columns"]].fillna(0).to_numpy(dtype="float64"))
        for view in extra:
            stats = info["targets"][target]["views"][view]
            prediction = joblib.load(model_dir / stats["model"]).predict(matrices[view])
            scores[view] = (prediction - stats["mean"]) / stats["std"]
    return scores


def predict(frame: pd.DataFrame, config: dict, modes: dict, stretches: dict,
            views: tuple = ("lexique",), model_dir: Path = Path(".")) -> pd.DataFrame:
    """Une colonne par cible : score standardisé, ramené à la moyenne / écart-type NRC x stretch."""
    out = pd.DataFrame({"id": frame["id"].astype("string").reset_index(drop=True)})
    for target, params in config["targets"].items():
        if modes[target] == "composite":
            z = composite_z(frame, config, target)
        else:
            scores = view_scores(frame, config, target, model_dir, modes[target] == "length", views)
            combined = np.mean([scores[v] for v in views], axis=0)
            # la moyenne de vues corrélées est moins dispersée : on la re-standardise (écart-type 1)
            z = np.clip(combined / (combined.std() or 1.0) if len(views) > 1 else combined, -4, 4)
        value = params["global_mean"] + stretches[target] * params["global_std"] * z
        if modes[target] == "length":
            # H1 corrige la dispersion, pas le niveau : on garde la moyenne NRC de chaque tranche de longueur
            # (ex. formules de procédure de 5 à 10 mots, plus neutres), seul l'écart à cette moyenne est rééchelonné.
            bins = length_bin(frame["log_n_words"], config["edges"])
            value = value + (np.asarray(params["bin_mean"])[bins] - params["global_mean"])
        out[target] = value.clip(0, 1).astype("float32")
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
    p_fit.add_argument("--denoise", action="store_true", help="entraîne aussi les vues texte et dense (H3)")
    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--config", type=Path, required=True)
    p_pred.add_argument("--input", type=Path, required=True)
    p_pred.add_argument("--output", type=Path, required=True)
    p_pred.add_argument("--template", type=Path, default=None, help="gabarit (y_test_zero / y_test_sample)")
    p_pred.add_argument("--valence", choices=["nrc", "length", "composite"], default="length")
    p_pred.add_argument("--arousal", choices=["nrc", "length", "composite"], default="length")
    p_pred.add_argument("--stretch-valence", type=float, default=1.0)
    p_pred.add_argument("--stretch-arousal", type=float, default=1.0)
    p_pred.add_argument("--views", default="lexique", help="modes nrc/length : lexique[,texte][,dense]")
    p_pred.add_argument("--nrows", type=int, default=None)
    args = parser.parse_args()

    start = time.time()
    if args.command == "fit":
        train = read_table(args.train, None if args.denoise else BASE_COLUMNS)
        config = fit(train)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.denoise:
            config = fit_denoise(train, config, args.out.parent)
        args.out.write_text(json.dumps(config, indent=2))
        print(f"Configuration écrite : {args.out} ({time.time() - start:.1f} s)")
        return

    config = json.loads(args.config.read_text())
    views = tuple(v.strip() for v in args.views.split(",") if v.strip())
    if any(v != "lexique" for v in views) and "denoise" not in config:
        raise ValueError("Vues texte/dense demandées : relancer fit avec --denoise.")
    targets = list(TARGETS)
    modes = {targets[0]: args.valence, targets[1]: args.arousal}
    stretches = {targets[0]: args.stretch_valence, targets[1]: args.stretch_arousal}
    frame = read_table(args.input, None if views != ("lexique",) else BASE_COLUMNS, args.nrows)
    submission = predict(frame, config, modes, stretches, views, args.config.parent)
    if args.template is not None and args.nrows is None:
        template = pd.read_csv(args.template, dtype={"id": "string"})
        if list(submission.columns) != list(template.columns):
            raise ValueError(f"En-têtes différents du gabarit : {list(template.columns)}")
        if len(submission) != len(template) or not (
                submission["id"].astype(str).to_numpy() == template["id"].astype(str).to_numpy()).all():
            raise ValueError("Ordre des id différent du gabarit.")
    submission.to_csv(args.output, index=False)
    stats = submission.iloc[:, 1:].agg(["mean", "std"]).round(3).to_dict()
    print(f"{len(submission):,} prédictions -> {args.output} en {time.time() - start:.1f} s")
    print(f"modes={modes} stretch={stretches} vues={views} ; {stats}")


if __name__ == "__main__":
    main()
