# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Signal « lexique élargi par plongements » (Tâche 1), d'après la littérature sur l'émotion parlementaire
(Rheault et al. 2016 ; Osnabrügge et al. 2021 : lexique de départ + plongements de mots -> score pour tous
les mots du domaine).

Si la cible est la moyenne, sur les mots d'un discours, d'un score de mot qui est une fonction linéaire de son
vecteur GloVe, alors la cible d'un discours est une fonction linéaire de `glove_mean_*` (fourni). On estime
cette fonction sans étiquette : régression de la moyenne NRC du discours sur `glove_mean_*` (train), pondérée
par le nombre de mots NRC reconnus. Le score obtenu couvre tous les mots, pas seulement ceux du lexique.

Variantes : régression sur tous les discours / sur les discours anglais seulement ; plusieurs cibles NRC.
Sortie : parquet du test (id + colonnes « V|… », « A|… ») pour src/shape_test.py.

    python src/glove_signal.py --train data/train.parquet --test data/test.parquet --output glove.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge

EN = {"uk_commons", "us_congress"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    names = pq.read_schema(args.train).names
    glove = [c for c in names if c.startswith("glove_mean_")]
    targets = {"V": ["nrc_V_mean", "nrc_V_q90", "nrc_V_median"], "A": ["nrc_A_mean", "nrc_A_q90", "nrc_A_median"]}
    cols = ["source", "nrc_hit_count_log"] + glove + [t for v in targets.values() for t in v]
    tr = pd.read_parquet(args.train, columns=cols)
    te = pd.read_parquet(args.test, columns=["id", "source"] + glove)
    print(f"{len(glove)} dimensions GloVe ; train {len(tr):,} ; test {len(te):,}")
    Xtr = tr[glove].to_numpy("float64")
    Xte = te[glove].to_numpy("float64")
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    hits = np.expm1(tr["nrc_hit_count_log"].to_numpy("float64"))
    out = pd.DataFrame({"id": te["id"].astype(str).to_numpy()})
    for ax, tlist in targets.items():
        for t in tlist:
            y = tr[t].to_numpy("float64")
            for scope in ("tous", "anglais"):
                keep = hits > 0
                if scope == "anglais":
                    keep &= tr["source"].astype(str).isin(EN).to_numpy()
                model = Ridge(alpha=10.0).fit(Xtr[keep], y[keep], sample_weight=np.minimum(hits[keep], 50))
                name = f"{ax}|glove~{t}|{scope}"
                out[name] = model.predict(Xte).astype("float32")
                r = np.corrcoef(model.predict(Xtr[keep]), y[keep])[0, 1]
                print(f"  {name:<32} corr. avec sa cible NRC (train) : {r:.3f}")
    out.to_parquet(args.output, index=False)
    print(f"{out.shape[1] - 1} signaux -> {args.output}")


if __name__ == "__main__":
    main()
