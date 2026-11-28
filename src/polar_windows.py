# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Literature recipe (Vishnubhotla & Mohammad 2022, emotion dynamics) with NRC VAD v2.1, on the original text:
keep only POLAR terms (score <= 0.33 or >= 0.67 on [0, 1]), average them in rolling windows of 20 tokens
(stride 1), then average the windows. Also the polar-only mean of the whole speech. French via the v1
translation table (src/lexicon_score.py). Speeches without polar term: 0.5.

    python src/polar_windows.py --output submissions/_polar_test.parquet [--nrows 10000]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lexicon_score import FRENCH, TOK, load_lexicons  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LO, HI, WIN = 0.33, 0.67, 20


def token_values(text, lang, lex):
    ws = TOK.findall(text.lower().replace("’", "'"))
    if lang == "fr":
        ws = [w.split("'")[-1] for w in ws]
    d, maxlen = lex[lang]
    v = np.full(len(ws), np.nan)
    a = np.full(len(ws), np.nan)
    i = 0
    while i < len(ws):
        for k in range(min(maxlen, len(ws) - i), 0, -1):
            term = " ".join(ws[i:i + k])
            if term in d:
                v[i], a[i] = d[term]
                i += k
                break
        else:
            i += 1
    return v, a


def polar_scores(x):
    x = np.where((x > LO) & (x < HI), np.nan, x)
    ok = ~np.isnan(x)
    if not ok.any():
        return 0.5, 0.5
    whole = float(np.nanmean(x))
    if len(x) <= WIN:
        return whole, whole
    val, cnt = np.where(ok, x, 0.0), ok.astype(float)
    cs, cc = np.concatenate([[0], np.cumsum(val)]), np.concatenate([[0], np.cumsum(cnt)])
    s, c = cs[WIN:] - cs[:-WIN], cc[WIN:] - cc[:-WIN]
    good = c > 0
    return whole, float(np.mean(s[good] / c[good])) if good.any() else whole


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
            v, a = token_values(text, langs[n], lex)
            rows.append((*polar_scores(v), *polar_scores(a)))
            n += 1
        if args.nrows and n >= args.nrows:
            break
    out = pd.DataFrame(rows, columns=["V_polar_whole", "V_polar_win20", "A_polar_whole", "A_polar_win20"])
    out.insert(0, "id", meta["id"].astype(str).to_numpy()[:len(out)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"{len(out):,} speeches -> {args.output} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
