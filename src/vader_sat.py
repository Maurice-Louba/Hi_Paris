# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Signaux VADER et « ! » (Tâche 1), candidats pour src/lb_optimize.py.

Valence (VADER de NLTK, autorisé ; français : mots traduits un à un par la table de la v1 de NRC, comme
src/signal_pool.py) :
  vader_phrases : compound par phrase, moyenne pondérée par le nombre de mots (texte entier si une seule phrase) ;
  vader_chunk   : texte coupé en morceaux de 400 mots, compound par morceau, moyenne pondérée par la longueur.
Arousal (texte d'origine) :
  excl_any   : au moins un « ! » (0 / 1) ;
  excl_log   : log(1 + nombre de « ! ») ;
  excl_sent  : part des phrases qui contiennent un « ! » ;
  excl_chunk : part des morceaux de 400 mots qui contiennent un « ! », pondérée par leur longueur.

Sortie : un parquet (id + 6 colonnes) dans l'ordre du test. Dérivé des données : NE JAMAIS LE COMMITER.

    python src/vader_sat.py --input data/test.parquet --fr lexiques/v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt
        --output submissions/_vader_sat.parquet [--nrows 2000] [--jobs 8]
"""
import argparse
import math
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FRENCH = {"assemblee", "senat"}
SENT = re.compile(r"(?<=[.!?;:…])\s+")          # même découpage que src/signal_pool.py
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
CHUNK = 400
COLS = ["vader_phrases", "vader_chunk", "excl_any", "excl_log", "excl_sent", "excl_chunk"]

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
    comp = lambda t: _sia.polarity_scores(_translate(t) if french else t)["compound"]
    # valence par phrase
    sents = [s for s in SENT.split(text) if s.strip()]
    if len(sents) > 1:
        w = np.array([len(s.split()) for s in sents], float)
        c = np.array([comp(s) for s in sents])
        v_phr = float((w * c).sum() / w.sum()) if w.sum() > 0 else 0.0
    else:
        v_phr = comp(text) if text.strip() else 0.0
    # morceaux de 400 mots
    words = text.split()
    chunks = [" ".join(words[i:i + CHUNK]) for i in range(0, len(words), CHUNK)]
    if chunks:
        w = np.array([min(CHUNK, len(words) - i) for i in range(0, len(words), CHUNK)], float)
        v_chk = float((w * np.array([comp(c) for c in chunks])).sum() / w.sum())
        e_chk = float((w * np.array(["!" in c for c in chunks], float)).sum() / w.sum())
    else:
        v_chk = e_chk = 0.0
    n = text.count("!")
    e_sent = float(np.mean(["!" in s for s in sents])) if sents else 0.0
    return v_phr, v_chk, float(n > 0), math.log1p(n), e_sent, e_chk


def fr_table(path):
    d = pd.read_csv(path, sep="\t", keep_default_na=False)
    out = {}
    for e, f in zip(d["English Word"], d["French Word"]):
        f = str(f).strip().lower()
        if f and " " not in f and f not in out:
            out[f] = str(e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("data/test.parquet"))
    ap.add_argument("--fr", type=Path, required=True, help="French-NRC-VAD-Lexicon.txt (v1, table de traduction)")
    ap.add_argument("--output", type=Path, default=Path("submissions/_vader_sat.parquet"))
    ap.add_argument("--nrows", type=int, default=0, help="0 = tout le fichier (nécessaire pour soumettre)")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    t = pq.read_table(args.input, columns=["id", "clean_text", "source"]).to_pandas()
    if args.nrows:
        t = t.head(args.nrows)
    items = list(zip(t["clean_text"].fillna("").astype(str), t["source"].astype(str).isin(FRENCH)))
    t0 = time.time()
    with Pool(args.jobs, initializer=_init, initargs=(fr_table(args.fr),)) as pool:
        res = pool.map(_one, items, chunksize=500)
    out = pd.DataFrame(res, columns=COLS)
    out.insert(0, "id", t["id"].astype(str).to_numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"{len(out):,} discours en {time.time() - t0:.0f} s -> {args.output}")
    print(out[COLS].describe().T[["mean", "std", "min", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
