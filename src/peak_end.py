# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Peak-end signals (emotion-arc literature: the end of a text weighs more), NRC VAD v2.1 on the original text.
Per speech: valence / arousal mean of the matched terms in the LAST third of the tokens, minus the mean over
the whole speech (a speech with fewer than 3 matched terms gets 0). French via the v1 translation table.

    python src/peak_end.py --output submissions/_peakend_test.parquet [--nrows 10000]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lexicon_score import FRENCH, load_lexicons, matched_terms  # noqa: E402
from lexicon_score import TOK  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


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
            m = matched_terms(text, langs[n], lex)
            n_tok = len(TOK.findall(text))
            if len(m) >= 3 and n_tok > 0:
                pos = np.array([x[0] for x in m]); v = np.array([x[1] for x in m]); a = np.array([x[2] for x in m])
                last = pos >= (2 * n_tok) / 3
                rows.append(((v[last].mean() - v.mean()) if last.any() else 0.0, (a[last].mean() - a.mean()) if last.any() else 0.0))
            else:
                rows.append((0.0, 0.0))
            n += 1
        if args.nrows and n >= args.nrows:
            break
    out = pd.DataFrame(rows, columns=["V_peakend", "A_peakend"])
    out.insert(0, "id", meta["id"].astype(str).to_numpy()[:len(out)])
    out.to_parquet(args.output, index=False)
    print(f"{len(out):,} speeches -> {args.output} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
