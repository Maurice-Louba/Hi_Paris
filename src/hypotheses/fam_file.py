# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Family 'file': an already-submitted file as a candidate, so its leaderboard score can be used.

Spec 'file:<stem>' = column of submissions/<stem>.csv (valence for V, arousal for A), aligned by id.
Rows absent from the file (e.g. the 10k live sample, made of TRAIN rows) are NaN: a final formula that
uses file candidates must be re-expressed with the generating code before the live code assessment.
"""
from pathlib import Path

import pandas as pd

from .common import ROOT, TARGETS

NEEDS_TEXT = False
SUB = ROOT / "submissions"
DESCRIPTIONS = {p.stem: f"submitted file {p.name}" for p in sorted(SUB.glob("*.csv"))}


def fit(train: pd.DataFrame) -> dict:
    return {}


def transform(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    ids = df["id"].astype("int64").to_numpy()
    out = {}
    for p in sorted(SUB.glob("*.csv")):
        f = pd.read_csv(p)
        if list(f.columns) != ["id", *TARGETS.values()]:
            continue
        f = f.set_index(f["id"].astype("int64"))
        for dim, col in TARGETS.items():
            out[f"{p.stem}__{dim}"] = f[col].reindex(ids).to_numpy()
    return pd.DataFrame(out, index=df.index)
