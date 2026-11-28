# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Bibliothèque de recettes lexicales candidates pour la cible « *_chunks_weighted_mean » (Tâche 1).

Pour chaque discours d'un échantillon du test, calcule beaucoup de variantes d'un même schéma :
  lexique (NRC VAD v2.1, v1, Warriner 2013 si fourni)
  × découpage (texte entier, phrases, morceaux de 1, 5, 10, 20, 50 mots)
  × morceau sans mot reconnu (ignoré, ou neutre = 0,5)
  × poids d'un morceau (nb de mots reconnus, nb de mots, 1)
Score d'un morceau = moyenne des mots reconnus (échelle [0, 1]). Français : mot français -> mot anglais
(table de traduction de la v1) -> score dans le lexique choisi ; élisions coupées (« l'emploi » -> « emploi »).

Sortie : un parquet (id + une colonne par variante et par axe) à passer à src/compat_search.py --candidates,
qui garde les variantes compatibles avec TOUS nos scores du classement. Aucune soumission consommée.

    python src/recipe_library.py --input data/test.parquet --v21 <NRC-VAD-Lexicon-v2.1.txt> --v1 <NRC-VAD-Lexicon.txt>
        --fr <French-NRC-VAD-Lexicon.txt> [--warriner <Ratings_Warriner_et_al.csv>] --rows 100000
        --output recettes.parquet
"""
import argparse
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

FRENCH = {"assemblee", "senat"}
WORD = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
SENT = re.compile(r"(?<=[.!?;:…])\s+")
CHUNKS = ["none", "sent", "1", "5", "10", "20", "50"]
STATS = ["moy"]                     # complété par --stats
EMPTY = ["skip", "neutre"]
WEIGHTS = ["hits", "mots", "egal"]
MAX_MWE = 4


def norm(t: str) -> str:
    return unicodedata.normalize("NFKC", str(t)).lower().replace("’", "'").replace("`", "'")


def read_v21(path):
    d = pd.read_csv(path, sep="\t", keep_default_na=False)
    return {norm(t): ((v + 1) / 2, (a + 1) / 2) for t, v, a in zip(d["term"], d["valence"], d["arousal"])}


def read_v1(path):
    d = pd.read_csv(path, sep="\t", header=None, keep_default_na=False, names=["t", "v", "a", "d"])
    if not str(d.iloc[0, 1]).replace(".", "", 1).isdigit():
        d = d.iloc[1:]
    return {norm(t): (float(v), float(a)) for t, v, a in zip(d["t"], d["v"], d["a"])}


def read_warriner(path):
    d = pd.read_csv(path, keep_default_na=False)
    return {norm(t): ((v - 1) / 8, (a - 1) / 8) for t, v, a in zip(d["Word"], d["V.Mean.Sum"], d["A.Mean.Sum"])}


def read_fr(path):
    d = pd.read_csv(path, sep="\t", keep_default_na=False)
    out = {}
    for e, f in zip(d["English Word"], d["French Word"]):
        f = norm(f).strip()
        if f and f not in out:
            out[f] = norm(e)
    return out


def tokens_by_sentence(text: str, french: bool):
    sents = []
    for s in SENT.split(norm(text)):
        ws = WORD.findall(s)
        if french:
            ws = [p for w in ws for p in w.split("'") if p]
        if ws:
            sents.append(ws)
    return sents


def hits_of(words, lex, fr_map, mwe):
    """Positions et scores (v, a) des termes reconnus."""
    pos, val, i = [], [], 0
    while i < len(words):
        hit = None
        if mwe:
            for n in range(min(MAX_MWE, len(words) - i), 1, -1):
                key = " ".join(words[i:i + n])
                if key in lex:
                    hit, step = lex[key], n
                    break
        if hit is None:
            w = words[i]
            w = fr_map.get(w, None) if fr_map is not None else w
            hit, step = (lex.get(w) if w is not None else None), 1
        if hit is not None:
            pos.append(i)
            val.append(hit)
        i += step
    return np.array(pos, dtype=np.int64), np.array(val, dtype=np.float64).reshape(-1, 2)


def chunk_stat(cid, values, n_chunks, stat):
    if stat == "moy":
        cnt = np.bincount(cid, minlength=n_chunks)
        return np.where(cnt > 0, np.bincount(cid, weights=values, minlength=n_chunks) / np.maximum(cnt, 1), 0.5)
    q = {"med": 0.5, "q10": 0.1, "q25": 0.25, "q75": 0.75, "q90": 0.9}[stat]
    out = np.full(n_chunks, 0.5)
    if len(values):                                      # quantile par morceau, vectorisé (interpolation linéaire)
        order = np.lexsort((values, cid))
        cs, vs = cid[order], values[order]
        cnt = np.bincount(cs, minlength=n_chunks)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        has = cnt > 0
        h = q * (cnt[has] - 1)
        lo = np.floor(h).astype(np.int64)
        hi = np.minimum(lo + 1, cnt[has] - 1)
        frac = h - lo
        out[has] = vs[start[has] + lo] * (1 - frac) + vs[start[has] + hi] * frac
    return out


def variants(n_tok, sent_bounds, pos, val):
    """Toutes les variantes pour un discours : dict nom -> (V, A)."""
    out = {}
    if n_tok == 0:
        for st in STATS:
            for c in CHUNKS:
                if c == "1" and st != "moy":
                    continue
                for e in EMPTY:
                    for w in WEIGHTS:
                        out[f"{st}|{c}|{e}|{w}"] = (0.5, 0.5)
        return out
    for c in CHUNKS:
        if c == "none":
            cid, n_chunks = np.zeros(len(pos), np.int64), 1
            sizes = np.array([n_tok])
        elif c == "sent":
            cid = np.searchsorted(sent_bounds, pos, side="right") - 1
            n_chunks = len(sent_bounds) - 1
            sizes = np.diff(sent_bounds)
        else:
            k = int(c)
            cid, n_chunks = pos // k, -(-n_tok // k)
            sizes = np.full(n_chunks, k)
            sizes[-1] = n_tok - k * (n_chunks - 1)
        cnt = np.bincount(cid, minlength=n_chunks).astype(float)
        has = cnt > 0
        for st in STATS:
            if c == "1" and st != "moy":
                continue
            mv = chunk_stat(cid, val[:, 0], n_chunks, st)
            ma = chunk_stat(cid, val[:, 1], n_chunks, st)
            for e in EMPTY:
                keep = has if e == "skip" else np.ones(n_chunks, bool)
                for w in WEIGHTS:
                    wt = {"hits": cnt, "mots": sizes.astype(float), "egal": np.ones(n_chunks)}[w] * keep
                    s = wt.sum()
                    out[f"{st}|{c}|{e}|{w}"] = ((mv * wt).sum() / s, (ma * wt).sum() / s) if s > 0 else (0.5, 0.5)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--v21", type=Path, required=True)
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--fr", type=Path, required=True)
    ap.add_argument("--warriner", type=Path, default=None)
    ap.add_argument("--rows", type=int, default=100_000, help="échantillon aléatoire du test (0 = tout)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stats", nargs="+", default=["moy"], choices=["moy", "med", "q10", "q25", "q75", "q90"],
                    help="statistique d'un morceau")
    ap.add_argument("--lexicons", nargs="+", default=None, help="restreindre aux lexiques (v21, v1, warr)")
    ap.add_argument("--chunks", nargs="+", default=None, help="restreindre les découpages")
    args = ap.parse_args()
    STATS[:] = args.stats
    if args.chunks:
        CHUNKS[:] = args.chunks
    t0 = time.time()

    lexicons = {"v21": read_v21(args.v21), "v1": read_v1(args.v1)}
    if args.warriner:
        lexicons["warr"] = read_warriner(args.warriner)
    if args.lexicons:
        lexicons = {k: v for k, v in lexicons.items() if k in args.lexicons}
    fr_map = read_fr(args.fr)
    print({k: len(v) for k, v in lexicons.items()}, "| traductions FR :", len(fr_map))

    frame = pd.read_parquet(args.input, columns=["id", "clean_text", "source"])
    if args.rows and args.rows < len(frame):
        frame = frame.sample(n=args.rows, random_state=0).sort_index()
    rows = {}
    for i, (text, src) in enumerate(zip(frame["clean_text"].fillna("").astype(str), frame["source"].astype(str))):
        french = src in FRENCH
        sents = tokens_by_sentence(text, french)
        words = [w for s in sents for w in s]
        bounds = np.concatenate([[0], np.cumsum([len(s) for s in sents])]).astype(np.int64)
        for name, lex in lexicons.items():
            pos, val = hits_of(words, lex, fr_map if french else None, mwe=(name == "v21" and not french))
            for k, (v, a) in variants(len(words), bounds, pos, val).items():
                rows.setdefault(f"V|{name}|{k}", []).append(v)
                rows.setdefault(f"A|{name}|{k}", []).append(a)
        if i and i % 20_000 == 0:
            print(f"  {i:,} discours ({time.time() - t0:.0f} s)", flush=True)
    lengths = {len(v) for v in rows.values()}
    if len(lengths) != 1:
        raise RuntimeError(f"Colonnes de longueurs différentes : {sorted(lengths)}")
    out = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in rows.items()})
    out.insert(0, "id", frame["id"].astype(str).to_numpy())
    out.to_parquet(args.output, index=False)
    print(f"{out.shape[1] - 1} variantes x {len(out):,} discours -> {args.output} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
