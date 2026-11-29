# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Convert the challenge CSVs to compact parquet files (float32 features, zstd).

Usage:
    python src/convert_to_parquet.py                      # default: ../Hi!ckathon-Challenge -> data/
    python src/convert_to_parquet.py file1.csv file2.csv  # any CSV(s) -> data/<name>.parquet
    python src/convert_to_parquet.py file.csv --out-dir somewhere/
"""
import argparse
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "Hi!ckathon-Challenge"
OUT = ROOT / "data"

TEXT_COLS = ["id", "clean_text", "date", "source"]


def convert(src: Path, dst: Path, chunksize: int = 50_000) -> None:
    if src.suffix == ".crdownload":
        raise SystemExit(f"{src.name}: download not finished (.crdownload) - file is truncated, re-download it.")
    header = pd.read_csv(src, nrows=0).columns.tolist()
    dtypes = {c: "float32" for c in header if c not in TEXT_COLS}
    dtypes.update({c: "string" for c in ("id", "clean_text", "source") if c in header})
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    n = 0
    for chunk in pd.read_csv(src, dtype=dtypes, chunksize=chunksize):
        if "date" in chunk:
            chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(dst, table.schema, compression="zstd")
        writer.write_table(table)
        n += len(chunk)
        print(f"  {dst.name}: {n:,} rows", flush=True)
    writer.close()
    print(f"  {src.name} ({src.stat().st_size / 1e6:,.1f} MB) -> {dst} ({dst.stat().st_size / 1e6:,.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="CSV files to convert (default: challenge train/test)")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    if args.files:
        for f in args.files:
            convert(f, args.out_dir / (f.stem + ".parquet"))
    else:
        convert(RAW / "x_test_final.csv", args.out_dir / "test.parquet")
        convert(RAW / "x_train_final.csv", args.out_dir / "train.parquet")
    print("done")
