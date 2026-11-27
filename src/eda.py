# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""First exploration while the targets are not released.

Uses the lexicon-based NRC valence/arousal features as *proxies* of emotionality.
Usage: python src/eda.py   -> figures in reports/figures, tables printed + reports/eda_tables.md
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLS = ["date", "source", "log_n_words", "nrc_V_mean", "nrc_A_mean", "nrc_D_mean",
        "ctx_high_arousal_fraction", "ctx_extreme_negative_fraction",
        "exclamation_density", "question_density",
        "native_interruption_cue", "native_applause_cue", "native_laughter_cue",
        "en_confrontation_density", "en_negative_frame_density"]

tr = pd.read_parquet(ROOT / "data" / "train.parquet", columns=COLS)
te = pd.read_parquet(ROOT / "data" / "test.parquet", columns=COLS)
tr["year"] = tr["date"].dt.year
te["year"] = te["date"].dt.year

out = []
def section(title, df):
    txt = f"\n## {title}\n\n{df.to_markdown() if hasattr(df, 'to_markdown') else df}\n"
    print(txt)
    out.append(txt)

section("Rows per source (train / test)",
        pd.DataFrame({"train": tr["source"].value_counts(), "test": te["source"].value_counts()}))
section("Year range per source (train)", tr.groupby("source")["year"].agg(["min", "median", "max"]))
section("Missing values (train, top 10)", tr.isna().mean().sort_values(ascending=False).head(10).round(4).to_frame("na_rate"))
section("Mean of key features by source (train)",
        tr.groupby("source")[COLS[2:]].mean().T.round(4))

# --- Figures ---------------------------------------------------------------
yearly = tr.groupby(["year", "source"])[["nrc_V_mean", "nrc_A_mean", "ctx_high_arousal_fraction"]].mean().reset_index()
for col, label in [("nrc_V_mean", "Valence (NRC lexicon, proxy)"),
                   ("nrc_A_mean", "Arousal (NRC lexicon, proxy)"),
                   ("ctx_high_arousal_fraction", "Share of high-arousal words")]:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for src, g in yearly.groupby("source"):
        ax.plot(g["year"], g[col], label=src, linewidth=1.8)
    ax.set_title(f"{label} by year and parliament")
    ax.set_xlabel("year"); ax.set_ylabel(col); ax.legend(frameon=False)
    ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(FIG / f"trend_{col}.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
tr.groupby("year").size().plot(ax=ax)
ax.set_title("Speeches per year (train)"); ax.grid(alpha=.3); fig.tight_layout()
fig.savefig(FIG / "speeches_per_year.png", dpi=130); plt.close(fig)

# Train vs test year distribution (is the test a random split or a time split?)
fig, ax = plt.subplots(figsize=(9, 4.5))
tr["year"].value_counts(normalize=True).sort_index().plot(ax=ax, label="train")
te["year"].value_counts(normalize=True).sort_index().plot(ax=ax, label="test")
ax.legend(); ax.set_title("Year distribution: train vs test"); ax.grid(alpha=.3); fig.tight_layout()
fig.savefig(FIG / "year_train_vs_test.png", dpi=130); plt.close(fig)

# Emotion vs interruptions (track 4 teaser)
tr["arousal_decile"] = pd.qcut(tr["nrc_A_mean"].rank(method="first"), 10, labels=False) + 1
section("Interruption / applause / laughter cue rate by arousal decile (train)",
        tr.groupby("arousal_decile")[["native_interruption_cue", "native_applause_cue", "native_laughter_cue"]].mean().round(4))

(ROOT / "reports" / "eda_tables.md").write_text("# EDA tables (proxy targets = NRC lexicon)\n" + "".join(out))
print("figures ->", FIG)
