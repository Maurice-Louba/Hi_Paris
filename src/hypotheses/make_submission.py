# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Build a submission file from registered hypothesis families.

A family is a module src/hypotheses/fam_<family>.py exposing
    NEEDS_TEXT: bool
    DESCRIPTIONS: {candidate: one-line hypothesis}
    fit(train: DataFrame) -> state             # learnt on the cached train sample (no target exists)
    transform(df: DataFrame, state) -> DataFrame   # columns "<candidate>__V" and/or "<candidate>__A"
Built-in family "nrc": candidate "raw" (the provided NRC mean).

Each column of the file is one candidate mapped to an exact mean / std:
    --scale s3      the scale of submission #3 (raw NRC stretched x1.75 V / x1.5 A) — default
    --scale m,s     explicit mean,std (e.g. the target scale once #3 has been scored)

Usage:
    python -m src.hypotheses.make_submission --valence denoise:smooth --arousal nonlex:emphasis \
        --out submissions/sub04.csv
    python -m src.hypotheses.make_submission --valence nrc:raw --arousal nrc:raw --x sample   # 10k check
"""
import argparse
import importlib
import time

import numpy as np
import pandas as pd

from .common import CACHE, DATA, DIMS, SCALE3, TARGETS, load, nrc, to_scale

FAMILY_CACHE: dict = {}


def family(name: str):
    return importlib.import_module(f"src.hypotheses.fam_{name}")


def candidate(spec: str, df: pd.DataFrame, dim: str) -> np.ndarray:
    """Vector of candidate `family:name` for dimension dim on df (unscaled)."""
    fam, cand = spec.split(":")
    if fam == "nrc":
        assert cand == "raw", spec
        return nrc(df, dim)
    mod = family(fam)
    if fam not in FAMILY_CACHE:
        train = load("train_s", text=getattr(mod, "NEEDS_TEXT", False))
        FAMILY_CACHE[fam] = mod.fit(train)
    out = mod.transform(df, FAMILY_CACHE[fam])
    col = f"{cand}__{dim}"
    if col not in out:
        raise KeyError(f"{fam} has no column {col}; available: {list(out.columns)}")
    return out[col].to_numpy(float)


def parse_scale(arg: str, dim: str) -> tuple[float, float]:
    if arg == "s3":
        return SCALE3[dim]
    m, s = (float(v) for v in arg.split(","))
    return m, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valence", required=True, help="family:candidate (prefix '-' to flip the sign)")
    ap.add_argument("--arousal", required=True)
    ap.add_argument("--scale", default="s3", help="'s3' or 'mean,std' (applied to both, or use --scale-v/--scale-a)")
    ap.add_argument("--scale-v")
    ap.add_argument("--scale-a")
    ap.add_argument("--x", choices=["test", "sample"], default="test",
                    help="sample = data/sample_x_test.parquet (10 000 rows, code assessment)")
    ap.add_argument("--out")
    args = ap.parse_args()

    t0 = time.time()
    if args.x == "test":
        needs_text = any(getattr(family(s.lstrip("-").split(":")[0]), "NEEDS_TEXT", False)
                         for s in (args.valence, args.arousal) if not s.lstrip("-").startswith("nrc:"))
        df = load("test", text=needs_text)
    else:
        df = pd.read_parquet(DATA / "sample_x_test.parquet")
        df["id"] = df["id"].astype("int64")
        df["source"] = df["source"].astype(str)
        df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year.astype("float32")
        df["n_hits"] = np.expm1(df["nrc_hit_count_log"].astype("float64")).round().astype("float32")
    sub = pd.DataFrame({"id": df["id"].astype("int64").to_numpy()})
    for dim, spec, sc in (("V", args.valence, args.scale_v), ("A", args.arousal, args.scale_a)):
        sign = -1.0 if spec.startswith("-") else 1.0
        x = sign * candidate(spec.lstrip("-"), df, dim)
        mean, std = parse_scale(sc or args.scale, dim)
        sub[TARGETS[dim]] = to_scale(x, mean, std)
        print(f"{dim}: {spec} -> mean {mean:.4f}, std {std:.4f}")
    if args.x == "test":
        tmpl = pd.read_parquet(DATA / "y_test_zero.parquet")
        assert (sub["id"].to_numpy() == tmpl["id"].astype("int64").to_numpy()).all(), "id order != template"
        assert list(sub.columns) == list(tmpl.columns)
    assert sub.notna().all().all()
    print(sub.describe().loc[["mean", "std", "min", "max"]].round(4).to_string())
    print(f"{len(sub):,} rows in {time.time() - t0:.1f}s")
    if args.out:
        sub.to_csv(args.out, index=False)
        print(f"written {args.out}")


if __name__ == "__main__":
    main()
