# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Convert the challenge CSVs to compact parquet files (float32 features).

Usage: python src/convert_to_parquet.py
Outputs: data/train.parquet, data/test.parquet
"""
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "Hi!ckathon-Challenge"
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)

TEXT_COLS = ["id", "clean_text", "date", "source"]


def convert(src: Path, dst: Path, chunksize: int = 50_000) -> None:
    header = pd.read_csv(src, nrows=0).columns.tolist()
    dtypes = {c: "float32" for c in header if c not in TEXT_COLS}
    dtypes.update({"id": "string", "clean_text": "string", "source": "category"})
    writer = None
    n = 0
    for chunk in pd.read_csv(src, dtype=dtypes, chunksize=chunksize):
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk["source"] = chunk["source"].astype("string")
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(dst, table.schema, compression="zstd")
        writer.write_table(table)
        n += len(chunk)
        print(f"  {dst.name}: {n:,} rows", flush=True)
    writer.close()


if __name__ == "__main__":
    convert(RAW / "sample_x_test.csv", OUT / "test.parquet")
    convert(RAW / "x_train_final.csv", OUT / "train.parquet")
    print("done")
