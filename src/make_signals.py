# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Build the candidate signals used by submissions #11-#13 (inputs of src/lb_optimize.py).

Outputs (one row per test speech, aligned on the template ids; derived from the data: NEVER commit them):
  submissions/_excl_cand.parquet       cand     = z(exclamation_density) + 0.53 z(arousal q10, whole text)
  submissions/_val_new_signals.parquet rhet     = rhetoric index (thanks, +/- framing, confrontation; train z-scores)
                                       domq10   = nrc_D_q10        vaderV = VADER-style valence (src/vader_nrc.py)
                                       fr       = 1 for Assemblée / Sénat
                                       q10prov  = provided nrc_V_q10 (organisers' English translation)
  submissions/_glove_signals.parquet   glove04, glove04_11 = z(glove_mean_04) (+ 0.38 z(glove_mean_11))
  submissions/_val_new_signals2.parquet glove_model = Ridge(alpha 1) GloVe (50 dims) -> nrc_V_mean, fitted on train (no label)
                                       rhet_vader  = (z(rhet) + z(vaderV)) / sqrt(2)
  submissions/_batch_signals.parquet   V_* / A_* candidate signals of submissions #15-#17 (rhetoric, VADER, France,
                                       GloVe model, negation, French framing, applause/laughter, questions, length,
                                       provided q10, polar windows, peak-end / VADER A, questions, uppercase,
                                       intensifiers, high-arousal words, punctuation entropy, reactions, France,
                                       arousal q10 per sentence, repeated punctuation)
Needs submissions/_recettes_full.parquet (src/recipe_library.py), submissions/vader_test.parquet (src/vader_nrc.py),
submissions/_polar_test.parquet (src/polar_windows.py) and submissions/_peakend_test.parquet (src/peak_end.py).

    python src/make_signals.py [--check]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
RHETORIC = [("en_thanks_density", 1), ("en_positive_frame_density", 1), ("en_negative_frame_density", -1),
            ("en_confrontation_density", -1)]


def z(x):
    return (x - x.mean()) / x.std()


def build() -> dict:
    cols = ["id", "source", "nrc_V_q10", "nrc_D_q10", "exclamation_density", "glove_mean_04", "glove_mean_11"] + [c for c, _ in RHETORIC]
    te = pq.read_table(ROOT / "data" / "test.parquet", columns=cols).to_pandas()
    tr = pq.read_table(ROOT / "data" / "train.parquet", columns=[c for c, _ in RHETORIC]).to_pandas()
    R = pd.read_parquet(SUB / "_recettes_full.parquet")
    VD = pd.read_parquet(SUB / "vader_test.parquet")
    ids = te["id"].astype(str)
    if not ((R["id"].astype(str).to_numpy() == ids.to_numpy()).all() and VD["id"].equals(ids)):
        raise ValueError("id order differs between inputs")
    rhet = np.mean([s * np.clip((te[c] - tr[c].mean()) / (tr[c].std() or 1), -4, 4).to_numpy() for c, s in RHETORIC], axis=0)
    g4, g11 = z(te["glove_mean_04"].to_numpy(float)), z(te["glove_mean_11"].to_numpy(float))
    G = [f"glove_mean_{i:02d}" for i in range(50)]
    gtr = pq.read_table(ROOT / "data" / "train.parquet", columns=G + ["nrc_V_mean"]).to_pandas()
    gte = pq.read_table(ROOT / "data" / "test.parquet", columns=G).to_pandas()
    glove_model = Ridge(alpha=1.0).fit(gtr[G].to_numpy(float), gtr["nrc_V_mean"].to_numpy(float)).predict(gte[G].to_numpy(float))
    bcols = ["question_density", "uppercase_word_fraction", "en_intensifier_density", "ctx_high_arousal_fraction",
             "native_punctuation_entropy", "native_applause_cue", "native_laughter_cue", "native_interruption_cue",
             "repeated_punctuation_density", "ctx_negation_scope_valence_mean", "native_positive_frame_density",
             "native_negative_frame_density", "log_n_words"]
    bte = pq.read_table(ROOT / "data" / "test.parquet", columns=bcols).to_pandas()
    btr = pq.read_table(ROOT / "data" / "train.parquet", columns=bcols).to_pandas()
    zt = lambda c: np.clip((bte[c] - btr[c].mean()) / (btr[c].std() or 1), -4, 4).to_numpy(float)
    PO = pd.read_parquet(SUB / "_polar_test.parquet"); PE = pd.read_parquet(SUB / "_peakend_test.parquet")
    if not (PO["id"].equals(ids) and PE["id"].equals(ids)):
        raise ValueError("id order differs (polar / peak-end)")
    fr = te["source"].astype(str).isin(["assemblee", "senat"]).to_numpy(float)
    batch = pd.DataFrame({"id": ids})
    batch["V_rhet"] = rhet; batch["V_vader"] = VD["vader_V"].to_numpy(float); batch["V_france"] = fr
    batch["V_glovemodel"] = glove_model; batch["V_negation"] = bte["ctx_negation_scope_valence_mean"].to_numpy(float)
    batch["V_frames_fr"] = zt("native_positive_frame_density") - zt("native_negative_frame_density")
    batch["V_applause_laughter"] = zt("native_applause_cue") + zt("native_laughter_cue")
    batch["V_questions"] = zt("question_density"); batch["V_length"] = bte["log_n_words"].to_numpy(float)
    batch["V_q10prov"] = te["nrc_V_q10"].to_numpy(float)
    batch["A_vader"] = VD["vader_A"].to_numpy(float); batch["A_questions"] = zt("question_density")
    batch["A_uppercase"] = zt("uppercase_word_fraction"); batch["A_intensifiers"] = zt("en_intensifier_density")
    batch["A_high_arousal_words"] = zt("ctx_high_arousal_fraction"); batch["A_punct_entropy"] = zt("native_punctuation_entropy")
    batch["A_reactions"] = zt("native_applause_cue") + zt("native_laughter_cue") + zt("native_interruption_cue")
    batch["A_france"] = fr; batch["A_q10_sentence"] = R["A|v21|q10|sent|skip|hits"].to_numpy(float)
    batch["A_repeated_punct"] = zt("repeated_punctuation_density")
    batch["V_polar"] = PO["V_polar_win20"].to_numpy(float); batch["V_peakend"] = PE["V_peakend"].to_numpy(float)
    return {
        "_batch_signals.parquet": batch,
        "_excl_cand.parquet": pd.DataFrame({"id": ids, "cand": z(te["exclamation_density"].to_numpy(float))
                                            + 0.53 * z(R["A|v21|q10|none|skip|hits"].to_numpy(float))}),
        "_val_new_signals.parquet": pd.DataFrame({"id": ids, "rhet": rhet, "domq10": te["nrc_D_q10"].to_numpy(float),
                                                  "vaderV": VD["vader_V"].to_numpy(float),
                                                  "fr": te["source"].astype(str).isin(["assemblee", "senat"]).to_numpy(float),
                                                  "q10prov": te["nrc_V_q10"].to_numpy(float)}),
        "_glove_signals.parquet": pd.DataFrame({"id": ids, "glove04": g4, "glove04_11": g4 + 0.38 * g11}),
        "_val_new_signals2.parquet": pd.DataFrame({"id": ids, "glove_model": glove_model,
                                                   "rhet_vader": (z(rhet) + z(VD["vader_V"].to_numpy(float))) / np.sqrt(2)}),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the existing files instead of writing")
    args = ap.parse_args()
    for name, df in build().items():
        path = SUB / name
        if args.check and path.exists():
            old = pd.read_parquet(path)
            diff = max(np.abs(old[c].to_numpy(float) - df[c].to_numpy(float)).max() for c in df.columns if c != "id")
            print(f"{name}: max difference {diff:.2e}")
        else:
            df.to_parquet(path, index=False)
            print(f"{name}: {df.shape[1] - 1} signal(s) written")


if __name__ == "__main__":
    main()
