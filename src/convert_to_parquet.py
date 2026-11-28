# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Convert the challenge CSVs to compact parquet files (float32 features).

Usage: python src/convert_to_parquet.py
Reads the CSVs from the repo root (fallback: ../Hi!ckathon-Challenge) and
writes data/<name>.parquet. Files already converted are skipped.
"""
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW_DIRS = [ROOT, ROOT.parent / "Hi!ckathon-Challenge"]
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)

TEXT_COLS = ["id", "clean_text", "date", "source"]


def convert(src: Path, dst: Path, chunksize: int = 50_000) -> None:
    header = pd.read_csv(src, nrows=0).columns.tolist()
    dtypes = {c: "float32" for c in header if c not in TEXT_COLS}
    dtypes.update({c: t for c, t in {"id": "string", "clean_text": "string",
                                     "source": "string"}.items() if c in header})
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


FILES = {  # csv name -> parquet name
    "x_train_final.csv": "train.parquet",
    "x_test_final.csv": "test.parquet",
    "x_Italia.csv": "italia.parquet",
    "y_test_zero.csv": "y_test_zero.parquet",
    "sample_x_test.csv": "sample_x_test.parquet",
}


def find(name: str) -> Path | None:
    return next((d / name for d in RAW_DIRS if (d / name).exists()), None)


if __name__ == "__main__":
    for csv, pq_name in FILES.items():
        src, dst = find(csv), OUT / pq_name
        if src is None:
            print(f"skip {csv}: not found")
        elif dst.exists():
            print(f"skip {csv}: {dst.name} already exists")
        else:
            convert(src, dst)
    print("done")
