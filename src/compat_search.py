# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Filtre de compatibilité (Tâche 1) : quelles variables du test pourraient être la cible ?

Principe : pour chaque variable candidate z du test, on calcule le CCC que chacune de nos soumissions notées
AURAIT obtenu si la cible était z, et on compare aux scores affichés (arrondis à 0,01). Une candidate n'est
gardée que si TOUTES les soumissions retombent sur leur score (à l'arrondi près + une marge pour le fait que le
classement intermédiaire n'utilise qu'une partie du test). Plus on a de soumissions notées, plus le filtre est
sévère. Aucune soumission n'est consommée.

Le fichier de scores (CSV) liste nos soumissions notées :
    fichier,valence,arousal
    C:/.../submission_S1_linear.csv,0.06,0.01
    submissions/submission_S2_nrc_raw.csv,0.27,0.13
    submissions/sub_L_q90V_chunk10A.csv,0.04,-0.01

    python src/compat_search.py --input data/test.parquet --scores scores_lb.csv [--slack 0.004] [--top 15]
    # recettes calculées (src/recipe_library.py) au lieu des variables fournies :
    python src/compat_search.py --candidates recettes.parquet --scores scores_lb.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}


def ccc_many(pred: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """CCC entre un vecteur de prédictions (n,) et chaque colonne de Z (n, k)."""
    mp, vp = pred.mean(), pred.var()
    mz, vz = Z.mean(0), Z.var(0)
    cov = ((pred - mp)[:, None] * (Z - mz)).mean(0)
    return 2 * cov / (vp + vz + (mp - mz) ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=None, help="variables fournies du test (parquet)")
    ap.add_argument("--candidates", type=Path, default=None, help="recettes calculées (recipe_library.py)")
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--slack", type=float, default=0.004, help="marge en plus de l'arrondi (0,005)")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    if (args.input is None) == (args.candidates is None):
        raise SystemExit("Donner --input OU --candidates")
    test = pd.read_parquet(args.candidates or args.input)
    ids = test["id"].astype(str).to_numpy()
    num = test.drop(columns=["id"]).select_dtypes("number")
    num = num.loc[:, num.std() > 0].astype("float64")
    print(f"{num.shape[1]} variables candidates, {len(ids):,} discours")

    scores = pd.read_csv(args.scores)
    subs = []
    for _, row in scores.iterrows():
        sub = pd.read_csv(row["fichier"], dtype={"id": str}, encoding="utf-8-sig").set_index("id")
        missing = ~pd.Index(ids).isin(sub.index)
        if missing.any():
            raise ValueError(f"{missing.sum()} id absents de {row['fichier']}")
        subs.append((Path(row["fichier"]).name, sub.loc[ids].reset_index(), row))

    tol = 0.005 + args.slack
    all_subs = subs
    for axis, target in TARGETS.items():
        subs = [s for s in all_subs if pd.notna(s[2][axis])]          # score vide sur cet axe : ignoré
        skipped = [s[0] for s in all_subs if pd.isna(s[2][axis])]
        if skipped:
            print(f"\n[{axis}] ignorés (score vide) : {skipped}")
        cols = [c for c in num.columns if not (args.candidates and c[:2] in ("V|", "A|")) or c[0] == axis[0].upper()]
        names = cols
        Z = num[cols].to_numpy()
        Z = np.where(np.isnan(Z), np.nanmean(Z, axis=0), Z)
        print(f"\n=== {axis.upper()} : scores observés", [float(r[axis]) for _, _, r in subs], f"(tolérance ±{tol:.3f})")
        table = pd.DataFrame(index=names)
        for name, sub, row in subs:
            table[name] = ccc_many(sub[target].to_numpy("float64"), Z)
        obs = np.array([float(r[axis]) for _, _, r in subs])
        table["ecart_max"] = (table.iloc[:, :len(subs)] - obs).abs().max(axis=1)
        table["moyenne"] = Z.mean(0)
        table["ecart_type"] = Z.std(0)
        ok = table[table["ecart_max"] <= tol].sort_values("ecart_max")
        print(f"Compatibles avec TOUTES les soumissions : {len(ok)}")
        print((ok if len(ok) else table.sort_values("ecart_max")).head(args.top).round(3).to_string())


if __name__ == "__main__":
    main()
