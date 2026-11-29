# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""VADER-style rule-based scores (Hutto & Gilbert, 2014) computed with the NRC VAD lexicon.

Only the rules of VADER are re-implemented (no VADER lexicon, no pre-trained model): term scores come from
NRC VAD v2.1 (English; French through the v1 translation table), centred on 0 ([-1, 1] scale).
Per sentence:
  - booster before a term ("very", "très"...): |score| + 0.293 ; dampener ("slightly", "un peu"...): |score| - 0.293
  - word in capitals (English, len > 1): |score| + 0.733
  - negation within the 3 previous tokens: score x -0.74 (valence only)
  - "but" / "mais"...: terms before x 0.5, after x 1.5
  - sum S of term scores; exclamation marks (max 4): S + sign(S) x 0.292 per mark
  - compound = S / sqrt(S^2 + 15)
Speech score = mean of sentence compounds weighted by sentence length (in tokens), mapped to [0, 1] by (x + 1) / 2.
Arousal: same rules without the negation flip (VADER has no arousal; the emphasis rules apply to intensity).

    python src/vader_nrc.py --output submissions/vader_test.parquet [--nrows 10000]
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lexicon_score import FRENCH, load_lexicons  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BOOST = {"very", "really", "extremely", "so", "highly", "absolutely", "totally", "completely", "incredibly", "truly",
         "most", "too", "deeply", "particularly", "especially", "utterly", "entirely",
         "très", "vraiment", "tellement", "extrêmement", "absolument", "totalement", "profondément", "particulièrement",
         "trop", "si", "tout", "parfaitement", "complètement", "énormément"}
DAMP = {"slightly", "somewhat", "barely", "hardly", "little", "marginally", "partly", "kind", "sort",
        "peu", "légèrement", "guère", "plutôt", "assez", "presque"}
NEG = {"not", "no", "never", "nor", "none", "nobody", "nothing", "neither", "without", "cannot",
       "ne", "pas", "non", "jamais", "aucun", "aucune", "sans", "ni", "rien", "personne", "nullement"}
BUT = {"but", "however", "yet", "mais", "cependant", "pourtant", "toutefois", "néanmoins"}
SENT = re.compile(r"[^.!?;]+[.!?;]*")
TOK = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+(?:['’][A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+)?")


def sentence_score(sent: str, lang: str, lex) -> tuple:
    raw = TOK.findall(sent)
    if not raw:
        return None
    toks = [w.lower().replace("’", "'") for w in raw]
    if lang == "fr":
        toks = [w.split("'")[-1] for w in toks]
    d, maxlen = lex[lang]
    but_pos = max((i for i, w in enumerate(toks) if w in BUT), default=-1)
    sv = sa = 0.0
    i = 0
    found = False
    while i < len(toks):
        for k in range(min(maxlen, len(toks) - i), 0, -1):
            term = " ".join(toks[i:i + k])
            if term in d:
                v, a = (d[term][0] - 0.5) * 2, (d[term][1] - 0.5) * 2          # back to [-1, 1]
                prev = toks[max(0, i - 3):i]
                bump = 0.0
                if i > 0 and toks[i - 1] in BOOST:
                    bump += 0.293
                if i > 0 and toks[i - 1] in DAMP:
                    bump -= 0.293
                if lang == "en" and raw[i].isupper() and len(raw[i]) > 1:
                    bump += 0.733
                v = v + np.sign(v) * bump
                a = a + np.sign(a) * bump
                if any(w in NEG or w.endswith("n't") for w in prev):
                    v *= -0.74
                if but_pos >= 0:
                    f = 0.5 if i < but_pos else 1.5
                    v, a = v * f, a * f
                sv += v
                sa += a
                found = True
                i += k
                break
        else:
            i += 1
    if not found:
        return None
    excl = min(sent.count("!"), 4) * 0.292
    sv += np.sign(sv) * excl
    sa += np.sign(sa) * excl
    return sv / np.sqrt(sv * sv + 15), sa / np.sqrt(sa * sa + 15), len(toks)


def speech_score(text: str, lang: str, lex) -> tuple:
    parts = [sentence_score(s, lang, lex) for s in SENT.findall(text)]
    parts = [p for p in parts if p is not None]
    if not parts:
        return 0.5, 0.5
    w = np.array([p[2] for p in parts], float)
    v = np.average([p[0] for p in parts], weights=w)
    a = np.average([p[1] for p in parts], weights=w)
    return (v + 1) / 2, (a + 1) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=ROOT / "data" / "test.parquet")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--nrows", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    lex = load_lexicons()
    meta = pq.read_table(args.input, columns=["id", "source"]).to_pandas()
    meta = meta.iloc[:args.nrows] if args.nrows else meta
    langs = np.where(meta["source"].astype(str).isin(FRENCH), "fr", "en")
    rows, n = [], 0
    for b in pq.ParquetFile(args.input).iter_batches(batch_size=20_000, columns=["clean_text"]):
        for text in b.column(0).to_pandas().fillna("").tolist():
            if args.nrows and n >= args.nrows:
                break
            rows.append(speech_score(text, langs[n], lex))
            n += 1
        if args.nrows and n >= args.nrows:
            break
    out = pd.DataFrame(rows, columns=["vader_V", "vader_A"])
    out.insert(0, "id", meta["id"].astype(str).to_numpy()[:len(out)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"{len(out):,} speeches -> {args.output} ({time.time() - t0:.0f}s); {out[['vader_V', 'vader_A']].agg(['mean', 'std']).round(4).to_dict()}")


if __name__ == "__main__":
    main()
