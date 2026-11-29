# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Test 47 (arousal, English-speaking speeches only): candidate = z(nrc_A_mean) + z(vader_intensity_chunk).

Step 1 (--step cand):  submissions/_cand_arousal_en.csv  (ids of #32; valence = #32; arousal = candidate)
Step 2 (--step final): submissions/submission_47_EN_arousal.csv (arousal = _47_tmp.csv; valence = #40),
                       format checks, aggregate correlations on English-speaking rows. Prints aggregates only.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def load(name):
    return pd.read_csv(SUB / name, dtype={"id": str})


def french(ids):
    d = load("submission_27_diag_frconst.csv")
    assert d["id"].equals(ids), "id order differs (#27)"
    m = [d[c].round(6).eq(d[c].round(6).value_counts().index[0]).to_numpy() for c in (V, A)]
    return m[0] & m[1]


def signals(ids):
    t = pq.read_table(ROOT / "data" / "test.parquet", columns=["id", "nrc_A_mean"]).to_pandas()
    assert t["id"].astype(str).equals(ids), "id order differs (test.parquet)"
    s = pd.read_parquet(SUB / "_signals_v2.parquet", columns=["id", "vader_intensity_chunk"])
    assert s["id"].astype(str).equals(ids), "id order differs (_signals_v2)"
    nrc, vad = t["nrc_A_mean"].to_numpy(float), s["vader_intensity_chunk"].to_numpy(float)
    print(f"missing: nrc_A_mean {np.isnan(nrc).sum()}, vader_intensity_chunk {np.isnan(vad).sum()}")
    nrc = np.where(np.isnan(nrc), np.nanmean(nrc), nrc)
    vad = np.where(np.isnan(vad), np.nanmean(vad), vad)
    return nrc, vad


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["cand", "final"], required=True)
    step = ap.parse_args().step
    b32 = load("submission_32_groupopt.csv")
    ids = b32["id"]
    if step == "cand":
        nrc, vad = signals(ids)
        out = b32[["id", V]].copy()
        out[A] = z(nrc) + z(vad)
        out.to_csv(SUB / "_cand_arousal_en.csv", index=False)
        print(f"-> _cand_arousal_en.csv ({len(out)} rows)")
        return
    tmp, b40 = load("_47_tmp.csv"), load("submission_40_bestV_after38b.csv")
    tpl = pd.read_csv(Path.home() / "Downloads" / "y_test_sample.csv", dtype={"id": str}, nrows=0)
    for name, d in (("_47_tmp", tmp), ("#40", b40)):
        assert d["id"].equals(ids), f"id order differs ({name})"
    print(f"valence _47_tmp vs #32: max |diff| {np.abs(tmp[V] - b32[V]).max():.2e}, corr {corr(tmp[V], b32[V]):.6f}")
    out = pd.DataFrame({"id": ids, V: b40[V], A: tmp[A]})[list(tpl.columns)]
    tid = pd.read_csv(Path.home() / "Downloads" / "y_test_sample.csv", dtype={"id": str}, usecols=["id"])["id"]
    ok = (list(out.columns) == list(tpl.columns) and out["id"].equals(tid)
          and not out.isna().any().any() and out[[V, A]].stack().between(0, 1).all())
    print(f"format: columns {list(out.columns)}; ids = template order {out['id'].equals(tid)}; "
          f"NaN {int(out.isna().sum().sum())}; range V [{out[V].min():.4f}, {out[V].max():.4f}] "
          f"A [{out[A].min():.4f}, {out[A].max():.4f}] -> {'OK' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit("bad format, file not written")
    out.to_csv(SUB / "submission_47_EN_arousal.csv", index=False)
    print("-> submission_47_EN_arousal.csv")
    en = ~french(ids)
    nrc, vad = signals(ids)
    a32 = b32[A].to_numpy(float)
    print(f"English-speaking rows: {en.sum()} ({en.mean():.1%})")
    print(f"  corr(nrc_A_mean, vader_intensity_chunk) = {corr(nrc[en], vad[en]):.4f}")
    print(f"  corr(A #32, nrc_A_mean)                 = {corr(a32[en], nrc[en]):.4f}")
    print(f"  corr(A #32, vader_intensity_chunk)      = {corr(a32[en], vad[en]):.4f}")
    print(f"corr(A #47, A #32) all rows = {corr(out[A], a32):.4f}; English rows = {corr(out[A][en], a32[en]):.4f}; "
          f"French rows max |diff| = {np.abs(out[A][~en] - a32[~en]).max():.2e}")


if __name__ == "__main__":
    main()
