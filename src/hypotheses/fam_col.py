# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Family 'col': a provided feature used as-is. Spec 'col:<feature>' (same column for V and A)."""
import pandas as pd

NEEDS_TEXT = False
DESCRIPTIONS = {}
SKIP = {"id", "source", "clean_text", "date"}


def fit(train: pd.DataFrame) -> dict:
    return {}


def transform(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    cols = [c for c in df.columns if c not in SKIP and pd.api.types.is_numeric_dtype(df[c])]
    out = {}
    for c in cols:
        out[f"{c}__V"] = df[c].to_numpy(float)
        out[f"{c}__A"] = df[c].to_numpy(float)
    return pd.DataFrame(out, index=df.index)
