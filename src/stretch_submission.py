# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Test d'échelle (Tâche 1) : même signal que S2 (nrc_V_mean / nrc_A_mean bruts), étiré autour de sa moyenne.

prédiction = moyenne + facteur x (x - moyenne), puis bornée à [0, 1]. La corrélation avec la cible est
identique à S2 ; seul l'écart-type change. Si le CCC monte nettement, la cible est plus dispersée que les
nrc_* (piste « modèle ») ; s'il baisse, la cible a à peu près leur dispersion et c'est le signal qui manque.

  python src/stretch_submission.py --input data/test.parquet --factor 3 --template y_test_sample.csv --output sub.csv
  # un facteur par axe, et/ou une colonne reprise telle quelle d'une soumission existante :
  python src/stretch_submission.py --input data/test.parquet --factor-arousal 1.5 \
      --valence-from submissions/submission_L2_valL1_aroSentence.csv --template y_test_sample.csv --output sub.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {"valence_chunks_weighted_mean": "nrc_V_mean", "arousal_chunks_weighted_mean": "nrc_A_mean"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factor", type=float, default=3.0, help="facteur commun aux deux axes")
    parser.add_argument("--factor-valence", type=float, default=None)
    parser.add_argument("--factor-arousal", type=float, default=None)
    parser.add_argument("--valence-from", type=Path, default=None, help="reprendre la valence d'une soumission existante")
    parser.add_argument("--arousal-from", type=Path, default=None, help="reprendre l'arousal d'une soumission existante")
    args = parser.parse_args()

    frame = pd.read_parquet(args.input, columns=["id", "source", *TARGETS.values()])
    out = pd.DataFrame({"id": frame["id"].astype("string")})
    factors = {"valence_chunks_weighted_mean": args.factor_valence or args.factor,
               "arousal_chunks_weighted_mean": args.factor_arousal or args.factor}
    sources = {"valence_chunks_weighted_mean": args.valence_from, "arousal_chunks_weighted_mean": args.arousal_from}
    for target, column in TARGETS.items():
        if sources[target] is not None:
            other = pd.read_csv(sources[target], dtype={"id": "string"})
            if not (other["id"].astype(str).to_numpy() == out["id"].astype(str).to_numpy()).all():
                raise ValueError(f"Ordre des id différent dans {sources[target]}")
            out[target] = other[target].astype("float32").to_numpy()
            print(f"{target}: repris de {sources[target].name} (moyenne {other[target].mean():.3f}, "
                  f"écart-type {other[target].std():.3f}, min {other[target].min():.3f}, max {other[target].max():.3f})")
            continue
        x = frame[column].astype(float)
        x = x.fillna(x.mean())
        stretched = (x.mean() + factors[target] * (x - x.mean())).clip(0, 1)
        out[target] = stretched.astype("float32").to_numpy()
        print(f"{target}: facteur {factors[target]}, moyenne {stretched.mean():.3f}, écart-type {stretched.std():.3f} "
              f"(brut {x.std():.3f}), bornées à 0 ou 1 : {((stretched <= 0) | (stretched >= 1)).mean():.2%}")

    template = pd.read_csv(args.template, dtype={"id": "string"})
    if list(out.columns) != list(template.columns):
        raise ValueError(f"En-têtes différents du gabarit : {list(template.columns)}")
    if len(out) != len(template) or not (out["id"].astype(str).to_numpy() == template["id"].astype(str).to_numpy()).all():
        raise ValueError("Ordre des id différent du gabarit.")
    out.to_csv(args.output, index=False)
    print(f"{len(out):,} lignes -> {args.output}")
    print("Moyennes par parlement :\n", out.iloc[:, 1:].groupby(frame["source"].to_numpy()).mean().round(3))


if __name__ == "__main__":
    main()
