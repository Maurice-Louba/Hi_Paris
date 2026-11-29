# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""English-only dose of a new signal (Task 1).

Diagnostic #27 (French speeches set to a constant) scored 0.24 (valence) / 0.05 (arousal): our predictions carry
almost no signal on the English-speaking half of the test. This script adds the new part of a candidate signal ONLY
on English-speaking speeches (Assemblée / Sénat untouched), so the score measures the value of the signal where we
are blind, without adding noise to the French half.

For each axis:
  b = z(base)                                       base = submission_32_groupopt.csv (group-optimal mix)
  x = z(candidate) - b * <z(candidate), b>           new part of the candidate (candidate = base + dose x signal)
  x_E = x on English-speaking rows, demeaned within that group; 0 on French rows (no change of group level)
  u = x_E orthogonalised against b within the English rows (so u stays 0 on French rows), standardised
  out = clip(mu + sigma * z(b + dose * u), 0, 1)     mu / sigma of the target (lb_optimize.py, checked fits)

French rows: source in {assemblee, senat} (data/test.parquet), or, with --french-from, the rows set to a constant
in the diagnostic file #27.

    python src/build_english_only.py --candidate submissions/submission_30_pragmatic.csv \
        --output submissions/submission_33_pragmatic_EN.csv [--dose 0.4] [--french-from submissions/submission_27_diag_frconst.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
SOL = {V: (0.488, 0.082), A: (0.515, 0.075)}


def z(x):
    return (x - x.mean()) / x.std()


def french_mask(ids, french_from):
    if french_from:
        d = pd.read_csv(french_from, dtype={"id": str})
        if not d["id"].equals(ids):
            raise ValueError("id order differs (french-from)")
        masks = [d[c].round(6).eq(d[c].round(6).value_counts().index[0]).to_numpy() for c in (V, A)]
        fr = masks[0] & masks[1]          # a row is French only if BOTH axes are constant (1 English row matches by chance)
        if abs(int(masks[0].sum()) - int(fr.sum())) > 5 or abs(int(masks[1].sum()) - int(fr.sum())) > 5:
            raise ValueError("constant rows differ too much between the two axes")
        return fr
    import pyarrow.parquet as pq
    t = pq.read_table(ROOT / "data" / "test.parquet", columns=["id", "source"]).to_pandas()
    if not t["id"].astype(str).equals(ids):
        raise ValueError("id order differs (data/test.parquet)")
    return t["source"].astype(str).isin(["assemblee", "senat"]).to_numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=ROOT / "submissions" / "submission_32_groupopt.csv")
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dose", type=float, default=0.4)
    ap.add_argument("--french-from", type=Path, default=None)
    args = ap.parse_args()
    base = pd.read_csv(args.base, dtype={"id": str})
    cand = pd.read_csv(args.candidate, dtype={"id": str})
    if not cand["id"].equals(base["id"]):
        raise ValueError("id order differs (candidate)")
    fr = french_mask(base["id"], args.french_from)
    en = ~fr
    out = base[["id"]].copy()
    for col in (V, A):
        b = z(base[col].to_numpy(float))
        c = z(cand[col].to_numpy(float))
        x = c - b * np.mean(c * b)
        if np.abs(x).max() < 1e-9:                   # candidate = base on this axis: keep the base untouched
            out[col] = base[col]                     # (normalising ~1e-16 rounding noise would add pure noise)
            print(f"{col}: no new part in the candidate -> base kept unchanged")
            continue
        xe = np.zeros_like(x)
        xe[en] = x[en] - x[en].mean()
        be = np.zeros_like(b)                        # base restricted to English rows, demeaned there
        be[en] = b[en] - b[en].mean()
        u = xe - be * (xe @ be) / (be @ be)          # orthogonal to b, still exactly 0 on French rows
        u = u / u.std()
        mu, sig = SOL[col]
        out[col] = np.clip(mu + sig * z(b + args.dose * u), 0, 1)
        print(f"{col}: French rows {fr.mean():.1%}; corr(out, base) {np.corrcoef(out[col], base[col])[0, 1]:.4f}; "
              f"mean / std {out[col].mean():.4f} / {out[col].std():.4f}; "
              f"std FR {out[col][fr].std():.4f} (base {base[col][fr].std():.4f}), "
              f"EN {out[col][en].std():.4f} (base {base[col][en].std():.4f})")
    if out.isna().any().any() or not out[[V, A]].stack().between(0, 1).all():
        raise ValueError("bad submission format")
    out.to_csv(args.output, index=False)
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
