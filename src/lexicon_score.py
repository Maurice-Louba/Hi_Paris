# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Score speeches with the NRC VAD lexicon (authorised by the organisers), on the original text.

Lexicon files (NOT versioned: the licence forbids redistribution) go in data/lexicons/:
    v2_NRC-VAD-Lexicon-v2.1.txt          (Mohammad 2025, scores on [-1, 1] -> rescaled to [0, 1])
    v1_French-NRC-VAD-Lexicon.txt         (Mohammad 2018, English -> French translations)
Download: https://saifmohammad.com/WebPages/nrc-vad.html (free for non-commercial research use).

English speeches: v2 terms, longest multi-word match first. French speeches: French word -> English entry ->
v2 score (v1 score if the English word is not in v2). Elision handled (l'emploi -> emploi).

Per speech and axis (V, A): `chunk10_q90` = text cut into chunks of 10 words, 90th percentile of the matched
term scores in each chunk, averaged over chunks (weighted by matched terms); plus whole-speech mean and q90.
Speeches without any matched term get 0.5 (neutral).

    python src/lexicon_score.py --input data/test.parquet --output submissions/lexicon_test.parquet [--nrows 10000]
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
LEX = ROOT / "data" / "lexicons"
FRENCH = {"assemblee", "senat"}
CHUNK = 10
TOK = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ]+(?:'[a-zàâäçéèêëîïôöùûüÿœæ]+)?")


def load_lexicons():
    v2 = pd.read_csv(LEX / "v2_NRC-VAD-Lexicon-v2.1.txt", sep="\t", keep_default_na=False)
    en = {w: ((v + 1) / 2, (a + 1) / 2) for w, v, a in zip(v2["term"], v2["valence"], v2["arousal"])}
    fr_df = pd.read_csv(LEX / "v1_French-NRC-VAD-Lexicon.txt", sep="\t", keep_default_na=False)
    fr = {}
    for e, v, a, f in zip(fr_df["English Word"], fr_df["Valence"], fr_df["Arousal"], fr_df["French Word"]):
        f = f.strip().lower()
        if f and f not in fr:
            fr[f] = en.get(e, (v, a))
    return {"en": (en, int(v2["term"].str.count(" ").max()) + 1),
            "fr": (fr, max(len(k.split()) for k in fr))}


def matched_terms(text: str, lang: str, lexicons: dict):
    ws = TOK.findall(text.lower().replace("’", "'"))
    if lang == "fr":
        ws = [w.split("'")[-1] for w in ws]
    d, maxlen = lexicons[lang]
    out, i = [], 0                                    # (position, valence, arousal)
    while i < len(ws):
        for k in range(min(maxlen, len(ws) - i), 0, -1):
            term = " ".join(ws[i:i + k])
            if term in d:
                out.append((i, *d[term]))
                i += k
                break
        else:
            i += 1
    return out


def speech_scores(m: list) -> dict:
    if not m:
        return {f"{ax}_{k}": 0.5 for ax in "VA" for k in ("mean", "q90", f"chunk{CHUNK}_q90")} | {"n_terms": 0}
    pos = np.array([x[0] for x in m]) // CHUNK
    r = {"n_terms": len(m)}
    for ax, j in (("V", 1), ("A", 2)):
        v = np.array([x[j] for x in m])
        r[f"{ax}_mean"] = float(v.mean())
        r[f"{ax}_q90"] = float(np.quantile(v, 0.9))
        g = pd.Series(v).groupby(pos)
        r[f"{ax}_chunk{CHUNK}_q90"] = float(np.average(g.quantile(0.9), weights=g.size()))
    return r


def score_file(path: Path, nrows: int = 0) -> pd.DataFrame:
    lexicons = load_lexicons()
    names = pq.read_schema(path).names
    meta = pq.read_table(path, columns=[c for c in ("id", "source") if c in names]).to_pandas()
    meta = meta.iloc[:nrows] if nrows else meta
    langs = np.where(meta["source"].astype(str).isin(FRENCH), "fr", "en") if "source" in meta else np.full(len(meta), "en")
    rows, start = [], 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=20_000, columns=["clean_text"]):
        texts = b.column(0).to_pandas().fillna("").tolist()
        for t in texts:
            if nrows and start >= nrows:
                break
            rows.append(speech_scores(matched_terms(t, langs[start], lexicons)))
            start += 1
        if nrows and start >= nrows:
            break
    out = pd.DataFrame(rows)
    if "id" in meta:
        out.insert(0, "id", meta["id"].astype(str).to_numpy())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=ROOT / "data" / "test.parquet")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--nrows", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    out = score_file(args.input, args.nrows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"{len(out):,} speeches scored -> {args.output} ({time.time() - t0:.0f}s)")
    print(out.drop(columns=[c for c in ("id",) if c in out]).describe().loc[["mean", "std"]].round(4).to_string())


if __name__ == "__main__":
    main()
