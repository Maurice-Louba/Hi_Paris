# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Réserve de signaux candidats (Tâche 1) et classement par information NOUVELLE, sans soumission.

1. Calcule sur le test des signaux candidats, choisis pour des raisons théoriques :
   - VADER (NLTK, autorisé) : score de sentiment avec règles de négation, d'intensité, de ponctuation et de
     majuscules ; texte entier et moyenne des phrases pondérée par leur longueur (« chunks weighted mean ») ;
     intensité |compound| et pos + neg comme candidats d'arousal. Français : mots traduits un à un par la table
     de la v1 de NRC (approximation), ponctuation conservée.
   - blocs de variables fournies : 3 premières composantes principales de chaque famille
     (nrc_, glove_, native_, en_, ctx_, autres) ;
   - longueur (log du nombre de mots).
2. Pour chaque candidat et chaque axe, à partir des corrélations (connues) avec nos soumissions notées et des
   corrélations estimées de celles-ci avec la cible (lb_engine) :
   - nouveauté = part du candidat que nos signaux actuels n'expliquent pas ;
   - fourchette possible de sa corrélation avec la cible ;
   - meilleure corrélation atteignable si on l'ajoute à nos signaux (cas favorable).
   On mesure en priorité les candidats au plus fort potentiel.

    python src/signal_pool.py --input data/test.parquet --fr <French-NRC-VAD-Lexicon.txt> --scores scores_lb.csv
        --output pool.parquet [--rows 0]
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lb_engine import TARGETS, feasible, feasible_fine, load, signals_of  # noqa: E402

FRENCH = {"assemblee", "senat"}
SENT = re.compile(r"(?<=[.!?;:…])\s+")
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
FAMILIES = {"nrc": "nrc_", "glove": "glove_", "native": "native_", "en": "en_", "ctx": "ctx_"}


def vader_signals(frame, fr_map):
    try:
        import nltk
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()
    except Exception as e:                       # pas de NLTK : on continue sans VADER
        print("VADER indisponible :", e)
        return {}

    def translate(text):
        return " ".join(fr_map.get(t.lower(), t) for t in TOKEN.findall(text.replace("’", "'")))

    out = {k: np.empty(len(frame)) for k in ("vader_compound", "vader_phrases", "vader_intensite", "vader_posneg")}
    t0 = time.time()
    for i, (text, src) in enumerate(zip(frame["clean_text"].fillna("").astype(str), frame["source"].astype(str))):
        text = translate(text) if src in FRENCH else text
        s = sia.polarity_scores(text)
        out["vader_compound"][i] = s["compound"]
        out["vader_intensite"][i] = abs(s["compound"])
        out["vader_posneg"][i] = s["pos"] + s["neg"]
        sents = [x for x in SENT.split(text) if x.strip()]
        if len(sents) > 1:
            w = np.array([len(x.split()) for x in sents], float)
            c = np.array([sia.polarity_scores(x)["compound"] for x in sents])
            out["vader_phrases"][i] = (w * c).sum() / w.sum()
        else:
            out["vader_phrases"][i] = s["compound"]
        if i and i % 50_000 == 0:
            print(f"  VADER : {i:,} discours ({time.time() - t0:.0f} s)", flush=True)
    return out


def block_signals(frame):
    num = frame.select_dtypes("number").drop(columns=["id"], errors="ignore")
    num = num.loc[:, num.std() > 0]
    out = {}
    used = set()
    for name, pref in list(FAMILIES.items()) + [("autres", None)]:
        cols = [c for c in num.columns if (c.startswith(pref) if pref else c not in used)]
        used |= set(cols)
        if len(cols) < 2:
            continue
        X = num[cols].to_numpy("float64")
        X = (X - X.mean(0)) / X.std(0)
        X = np.nan_to_num(X)
        sub = X[np.random.default_rng(0).choice(len(X), size=min(50_000, len(X)), replace=False)]
        _, _, vt = np.linalg.svd(sub - sub.mean(0), full_matrices=False)
        for k in range(min(3, len(cols))):
            out[f"bloc_{name}_pc{k + 1}"] = X @ vt[k]
    if "log_n_words" in num:
        out["longueur_log"] = num["log_n_words"].to_numpy("float64")
    for c in num.columns:                          # chaque variable fournie, prise isolément
        out[f"f_{c}"] = num[c].to_numpy("float64")
    return out


ALWAYS_SHOWN = re.compile(r"exclamation|intensifier|emphasis|question|caps")


def potential(Z, names, P, R, reps, rho_med):
    """Nouveauté, fourchette de corr(candidat, cible) et centre de la fourchette.

    centre = corrélation attendue si la part nouvelle du candidat n'est pas liée à la cible (seule estimation
    ponctuelle) ; corr_min / corr_max = cas où la part nouvelle est au plus défavorable / favorable.
    (L'ancienne colonne « meilleure_combinee » valait 1 par construction : supprimée.)"""
    S = (P[:, reps] - P[:, reps].mean(0)) / P[:, reps].std(0)
    Zs = (Z - Z.mean(0)) / Z.std(0)
    r = S.T @ Zs / len(Zs)                                   # (signaux, candidats)
    Rinv = np.linalg.inv(R + 0.05 * np.eye(len(R)))      # régularisé (signaux presque identiques)
    base = min(float(rho_med @ Rinv @ rho_med), 0.999)
    rows = []
    for k, nm in enumerate(names):
        rk = r[:, k]
        expl = float(rk @ Rinv @ rk)
        nov = max(1 - expl, 1e-9)
        c = float(rk @ Rinv @ rho_med)
        h = np.sqrt(nov * max(1 - base, 0))
        rows.append({"candidat": nm, "nouveaute": nov, "centre": c, "corr_min": c - h, "corr_max": c + h,
                     "corr_avec_signaux": np.round(rk, 2).tolist()})
    tab = pd.DataFrame(rows)
    return tab.reindex(tab["centre"].abs().sort_values(ascending=False).index)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--fr", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=0, help="0 = tout le test (nécessaire pour soumettre)")
    ap.add_argument("--no-vader", action="store_true")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--fine", action="store_true", help="corrélations de référence tirées de lb_engine --fine")
    args = ap.parse_args()

    frame = pd.read_parquet(args.input)
    if args.rows:
        frame = frame.sample(n=args.rows, random_state=0).sort_index()
    d = pd.read_csv(args.fr, sep="\t", keep_default_na=False)
    fr_map = {}
    for e, f in zip(d["English Word"], d["French Word"]):
        f = str(f).strip().lower()
        if f and " " not in f and f not in fr_map:
            fr_map[f] = str(e)
    sig = {} if args.no_vader else vader_signals(frame, fr_map)
    sig.update(block_signals(frame))
    out = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in sig.items()})
    out.insert(0, "id", frame["id"].astype(str).to_numpy())
    out.to_parquet(args.output, index=False)
    print(f"{out.shape[1] - 1} signaux candidats x {len(out):,} discours -> {args.output}")

    scores, files = load(args.scores)
    pos = pd.Series(np.arange(len(next(iter(files.values())))),
                    index=next(iter(files.values()))["id"].to_numpy())
    idx = pos.reindex(out["id"]).to_numpy().astype(int)
    Z = out.drop(columns=["id"]).to_numpy("float64")
    names = list(out.columns[1:])
    pd.set_option("display.width", 220)
    all_scores = scores
    for axis, target in TARGETS.items():
        scores = all_scores[all_scores[axis].notna()].reset_index(drop=True)   # score vide sur cet axe : ignoré
        P = np.column_stack([files[f][target].to_numpy("float64") for f in scores["fichier"]])
        obs = scores[axis].to_numpy("float64")
        sg, sign, R, reps = signals_of(P)
        res = feasible_fine(P, obs, 0.007, sg, sign, R)[0] if args.fine else feasible(P, obs, 0.007, sg, sign, R)
        rho_med = np.median(res[2], 0)
        print(f"\n=== {axis.upper()} : corrélations estimées de nos signaux avec la cible : "
              f"{dict(zip([Path(scores['fichier'].iloc[r]).stem for r in reps], np.round(rho_med, 3)))}")
        tab = potential(Z, names, P[idx], R, reps, rho_med).reset_index(drop=True)
        tab.insert(0, "rang", np.arange(1, len(tab) + 1))
        print(f"  Classement par |centre| (corrélation attendue avec la cible), {args.top} premiers :")
        print(tab.head(args.top).round(3).to_string(index=False))
        watch = tab["candidat"].str.startswith("vader_") | (tab["candidat"] == "longueur_log") | \
            tab["candidat"].str.contains(ALWAYS_SHOWN)
        print("  Toujours affichés (VADER, longueur, exclamation / intensifier / emphasis / question / caps) :")
        print(tab[watch].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
