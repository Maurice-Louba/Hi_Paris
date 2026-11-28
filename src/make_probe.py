# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Fabrique une soumission-sonde : un signal existant (colonne d'un fichier de soumission) recalé sur une
moyenne et un écart-type choisis (sonde recommandée par src/lb_engine.py --probe), borné à [0, 1].

    python src/make_probe.py --valence-from submissions/submission_S2_nrc_raw.csv --valence 0.74 0.10 \
        --arousal-from submissions/submission_S2_nrc_raw.csv --arousal 0.60 0.074 \
        --template y_test_sample.csv --output submissions/probe_01.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for ax in TARGETS:
        ap.add_argument(f"--{ax}-from", nargs="+", required=True,
                        help="un ou plusieurs « source:poids » ; source = soumission CSV ou « fichier.parquet#colonne »")
        ap.add_argument(f"--{ax}", nargs=2, type=float, metavar=("MOYENNE", "ECART_TYPE"), required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    tpl = pd.read_csv(args.template, dtype={"id": str})
    out = pd.DataFrame({"id": tpl["id"]})
    for ax, col in TARGETS.items():
        x = np.zeros(len(tpl))
        for item in getattr(args, f"{ax}_from"):
            path, w = (item.rsplit(":", 1) if item.count(":") >= 1 and item.rsplit(":", 1)[1].replace(".", "", 1).lstrip("-").isdigit()
                       else (item, "1"))
            if "#" in path:                                   # colonne d'un parquet : fichier.parquet#colonne
                fpath, cname = path.split("#", 1)
                src = pd.read_parquet(fpath, columns=["id", cname])
                src["id"] = src["id"].astype(str)
                src = src.set_index("id").reindex(tpl["id"])
                if src[cname].isna().any():
                    raise ValueError(f"{src[cname].isna().sum()} id du gabarit absents de {fpath}")
                v = src[cname].to_numpy("float64")
            else:
                src = pd.read_csv(path, dtype={"id": str}, encoding="utf-8-sig")
                if not (src["id"].to_numpy() == tpl["id"].to_numpy()).all():
                    raise ValueError(f"Ordre des id différent : {path}")
                v = src[col].to_numpy("float64")
            x += float(w) * (v - v.mean()) / v.std()
        mu, sd = getattr(args, ax)
        p = np.clip(mu + sd * (x - x.mean()) / x.std(), 0, 1)
        out[col] = p.astype("float32")
        print(f"{ax}: moyenne {p.mean():.3f} (visée {mu}), écart-type {p.std():.3f} (visé {sd}), "
              f"bornées à 0 ou 1 : {((p <= 0) | (p >= 1)).mean():.2%}")
    if list(out.columns) != list(tpl.columns):
        raise ValueError("En-têtes différents du gabarit")
    out.to_csv(args.output, index=False)
    print(f"{len(out):,} lignes -> {args.output}")


if __name__ == "__main__":
    main()
