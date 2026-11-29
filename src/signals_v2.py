# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Signaux candidats, 2ᵉ lot (Tâche 1), pour src/lb_optimize.py (soumissions #22 et #23).

  france                : 1 pour Assemblée et Sénat, 0 sinon ;
  src_<source>          : une indicatrice par parlement (assemblee, senat, uk_commons, us_congress) ;
  vader_intensity_chunk : (pos + neg) de VADER par morceaux de 400 mots, moyenne pondérée par leur longueur ;
  vader_neg_chunk       : neg de VADER, mêmes morceaux ;   vader_pos_chunk : pos de VADER, mêmes morceaux ;
  quest_log             : log(1 + nombre de « ? ») ;      interrobang_any : présence de « ?! » ou « !? ».
VADER de NLTK ; français : mots traduits un à un par la table de la v1 de NRC (comme src/vader_sat.py).
Les morceaux de 400 mots sont pris sur le texte d'origine (mots séparés par des espaces), comme dans vader_sat.py.

Sortie : un parquet (id + signaux) dans l'ordre du test. Dérivé des données : NE JAMAIS LE COMMITER.

    python src/signals_v2.py --fr lexiques/v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt
        [--input data/test.parquet] [--output submissions/_signals_v2.parquet] [--nrows 2000] [--jobs 8]
"""
import argparse
import math
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vader_sat import CHUNK, FRENCH, TOKEN, fr_table  # noqa: E402

INTERROBANG = re.compile(r"\?!|!\?")
_sia = None
_fr = None


def _init(fr_map):
    global _sia, _fr
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    _sia, _fr = SentimentIntensityAnalyzer(), fr_map


def _translate(text):
    return " ".join(_fr.get(t.lower(), t) for t in TOKEN.findall(text.replace("’", "'")))


def _one(item):
    text, french = item
    words = text.split()
    pos = neg = 0.0
    if words:
        w_tot = 0.0
        for i in range(0, len(words), CHUNK):
            part = words[i:i + CHUNK]
            chunk = " ".join(part)
            s = _sia.polarity_scores(_translate(chunk) if french else chunk)
            pos += len(part) * s["pos"]
            neg += len(part) * s["neg"]
            w_tot += len(part)
        pos, neg = pos / w_tot, neg / w_tot
    return pos + neg, neg, pos, math.log1p(text.count("?")), float(bool(INTERROBANG.search(text)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("data/test.parquet"))
    ap.add_argument("--fr", type=Path, required=True, help="French-NRC-VAD-Lexicon.txt (v1, table de traduction)")
    ap.add_argument("--output", type=Path, default=Path("submissions/_signals_v2.parquet"))
    ap.add_argument("--nrows", type=int, default=0, help="0 = tout le fichier (nécessaire pour soumettre)")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    t = pq.read_table(args.input, columns=["id", "clean_text", "source"]).to_pandas()
    if args.nrows:
        t = t.head(args.nrows)
    src = t["source"].astype(str)
    items = list(zip(t["clean_text"].fillna("").astype(str), src.isin(FRENCH)))
    t0 = time.time()
    with Pool(args.jobs, initializer=_init, initargs=(fr_table(args.fr),)) as pool:
        res = pool.map(_one, items, chunksize=500)
    out = pd.DataFrame(res, columns=["vader_intensity_chunk", "vader_neg_chunk", "vader_pos_chunk", "quest_log", "interrobang_any"])
    out.insert(0, "france", src.isin(FRENCH).to_numpy(float))
    for s in sorted(src.unique()):
        out[f"src_{s}"] = (src == s).to_numpy(float)
    out.insert(0, "id", t["id"].astype(str).to_numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"{len(out):,} discours en {time.time() - t0:.0f} s -> {args.output}")
    print(out.drop(columns="id").describe().T[["mean", "std", "min", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
