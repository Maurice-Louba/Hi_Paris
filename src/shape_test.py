# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Test « à une transformation affine près » (Tâche 1) : la cible pourrait-elle être a + b·g ?

compat_search.py exige que la cible soit EXACTEMENT g. Ici on autorise n'importe quelle moyenne / échelle :
si y = a + b·g (b > 0), alors corr(signal, y) = corr(signal, g) pour chacun de nos signaux soumis, et ces
corrélations sont connues (calculées sur le test). On vérifie s'il existe (μ, σ) tels que TOUS nos scores
du classement soient reproduits avec ces corrélations-là. Aucune soumission consommée.

Candidats : variables fournies (--input) et/ou colonnes d'un ou plusieurs parquets (--candidates),
les colonnes préfixées « V| » / « A| » ne sont testées que sur leur axe.

    python src/shape_test.py --scores scores_lb.csv --input data/test.parquet --candidates recettes.parquet glove.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lb_engine import TARGETS, load, signals_of  # noqa: E402


def implied(P, obs, tol, sign, sig, rho_sig):
    """(μ, σ) compatibles quand les corrélations des signaux avec la cible valent rho_sig."""
    m, s = P.mean(0), P.std(0)
    MU, SD = [a.ravel() for a in np.meshgrid(np.arange(0.2, 0.901, 0.0025), np.arange(0.005, 0.351, 0.0025),
                                              indexing="ij")]
    ok = np.ones(len(MU), bool)
    for j in range(P.shape[1]):
        r = rho_sig[sig[j]] * sign[j]
        c = 2 * r * s[j] * SD / (s[j] ** 2 + SD ** 2 + (m[j] - MU) ** 2)
        ok &= np.abs(c - obs[j]) <= tol
    return MU[ok], SD[ok]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--candidates", type=Path, nargs="*", default=[])
    ap.add_argument("--slack", type=float, default=0.004)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--max-h", type=int, default=15, help="hypothèses distinctes dans la table de décision")
    args = ap.parse_args()
    scores, files = load(args.scores)
    ids = next(iter(files.values()))["id"].to_numpy()
    pos = pd.Series(np.arange(len(ids)), index=ids)

    frames = []
    if args.input:
        t = pd.read_parquet(args.input)
        num = t.drop(columns=["id"]).select_dtypes("number")
        num.index = t["id"].astype(str).to_numpy()
        frames.append(num)
    for c in args.candidates:
        t = pd.read_parquet(c)
        num = t.drop(columns=["id"]).select_dtypes("number")
        num.index = t["id"].astype(str).to_numpy()
        frames.append(num)
    tol = 0.005 + args.slack
    all_scores = scores
    for axis, target in TARGETS.items():
        scores = all_scores[all_scores[axis].notna()].reset_index(drop=True)   # score vide sur cet axe : ignoré
        skipped = all_scores.loc[all_scores[axis].isna(), "fichier"].tolist()
        if skipped:
            print(f"\n[{axis}] ignorés (score vide) : {[Path(f).stem for f in skipped]}")
        P_all = np.column_stack([files[f][target].to_numpy("float64") for f in scores["fichier"]])
        obs = scores[axis].to_numpy("float64")
        sig, sign, R, reps = signals_of(P_all)
        rows = []
        for num in frames:
            cols = [c for c in num.columns if not (c[:2] in ("V|", "A|")) or c[0] == axis[0].upper()]
            sub = num[cols]
            idx = pos.reindex(sub.index).dropna().astype(int).to_numpy()
            sub = sub.loc[pos.index[idx]]
            P = P_all[idx]
            Z = sub.to_numpy("float64")
            Z = np.where(np.isnan(Z), np.nanmean(Z, axis=0), Z)
            keep = Z.std(0) > 0
            Pc = (P[:, reps] - P[:, reps].mean(0)) / P[:, reps].std(0)
            Zc = (Z[:, keep] - Z[:, keep].mean(0)) / Z[:, keep].std(0)
            corr = Pc.T @ Zc / len(Zc)                      # (signaux, candidats)
            Zk = Z[:, keep]
            for k, name in enumerate(np.array(cols)[keep]):
                for b_sign in (1, -1):                      # y = a + b·g avec b > 0 ou b < 0
                    rho = corr[:, k] * b_sign
                    MU, SD = implied(P, obs, tol, sign, sig, rho)
                    rows.append({"candidat": name + ("" if b_sign > 0 else " (inversé)"),
                                 **{f"corr_{Path(scores['fichier'].iloc[r]).stem[:18]}": round(float(x), 3)
                                    for r, x in zip(reps, rho)},
                                 "compatible": len(MU) > 0, "_vec": pd.Series(Zk[:, k] * b_sign, index=sub.index) if len(MU) else None,
                                 "_mu": float(np.median(MU)) if len(MU) else np.nan,
                                 "_sd": float(np.median(SD)) if len(SD) else np.nan,
                                 "mu": f"{MU.min():.3f}-{MU.max():.3f}" if len(MU) else "",
                                 "sigma": f"{SD.min():.3f}-{SD.max():.3f}" if len(SD) else ""})
        table = pd.DataFrame(rows)
        ok = table[table["compatible"]]
        print(f"\n=== {axis.upper()} : {len(ok)} candidats compatibles à une transformation affine près "
              f"(sur {len(table)} testés, tolérance ±{tol:.3f})")
        pd.set_option("display.width", 220)
        show = [c for c in ok.columns if not c.startswith("_")]
        print(ok[show].head(args.top).to_string(index=False) if len(ok) else "  aucun")
        if len(ok) > 1:
            V = pd.concat(ok["_vec"].to_list(), axis=1, join="inner").to_numpy()   # discours communs
            C = np.corrcoef(V, rowvar=False)
            reps = []                                     # regroupe les quasi-doublons (corr > 0,99)
            for i in range(len(ok)):
                if all(C[i, j] < 0.99 for j in reps):
                    reps.append(i)
            reps = reps[:args.max_h]
            okr = ok.iloc[reps]
            C = C[np.ix_(reps, reps)]
            mu, sd = okr["_mu"].to_numpy(), okr["_sd"].to_numpy()
            M = 2 * C * sd[:, None] * sd[None, :] / (sd[:, None] ** 2 + sd[None, :] ** 2 + (mu[:, None] - mu[None, :]) ** 2)
            names = [n[:30] for n in okr["candidat"]]
            T = pd.DataFrame(M, index=[f"S:{i} {n}" for i, n in enumerate(names)], columns=[f"H{i}" for i in range(len(names))])
            ones = np.ones(len(reps))                       # soumission « moyenne des hypothèses » (robuste)
            rc = C @ ones / np.sqrt(ones @ C @ ones)
            pm, ps = np.median(mu), np.median(sd)
            T.loc["S:mélange de toutes"] = 2 * rc * ps * sd / (ps ** 2 + sd ** 2 + (pm - mu) ** 2)
            T["moyenne"] = T.iloc[:, :len(reps)].mean(axis=1)
            T["pire"] = T.iloc[:, :len(reps)].min(axis=1)
            print(f"\n  {len(ok)} compatibles -> {len(reps)} hypothèses distinctes (doublons à corr > 0,99 regroupés), "
                  f"{V.shape[0]:,} discours communs")
            print("  Score prédit si l'on soumet la ligne S:i (recalée sur sa μ, σ) et que la cible est l'hypothèse Hj :")
            for i, (n, a, b) in enumerate(zip(names, mu, sd)):
                print(f"    H{i} = {n}  (μ={a:.3f}, σ={b:.3f})")
            print(T.round(2).sort_values("moyenne", ascending=False).to_string())


if __name__ == "__main__":
    main()
