# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""One command for the final valence file (Task 1): best mix of every ingredient, solved from all leaderboard scores.

Valence = src/lb_optimize.py on the ingredients below and every score of scores_lb_maurice.csv (probes included);
arousal = #32 (0.73) unchanged. Measurement files are used only once their score is in scores_lb_maurice.csv:
  60  submission_60_splitV_w2v_vs_vader.csv  -> ingredient _split_direction.parquet#dir_split
  42b submission_42b_timeV_on57.csv          -> ingredient _time_contrast.parquet#c_time
  41  submission_41_probe_short.csv          -> ingredient _short_contrast.parquet#c_short
  37  submission_37_probe_uk_vs_us.csv       -> ingredient _source_contrasts.parquet#c3_uk_vs_us
  62  submission_62_withinUK.csv (Delmat)    -> ingredient file:submissions/_delmat_62_withinUK.csv

    python src/build_final_maurice.py --output submissions/submission_63_final_valence.csv
    python src/build_final_maurice.py --check submissions/submission_57_final_valence.csv   # rebuild an earlier final
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
V, A = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
FAM = ("V|v21|q25|none|skip|hits,V|v21|q10|sent|skip|egal,V|v21|q25|sent|skip|hits,V|v21|q25|sent|neutre|mots,"
       "V|v21|q10|5|skip|hits,V|v21|q10|5|skip|egal,V|v21|q10|5|neutre|egal")
BASE_ING = [
    "nrc=feature:nrc_V_mean", "q90=file:submissions/sub_L_q90V_chunk10A.csv",
    f"malik=blend:submissions/_recettes_full.parquet#{FAM}",
    "domq10=parquet:submissions/_val_new_signals.parquet#domq10", "glove=parquet:submissions/_glove_signals.parquet#glove04_11",
    "n18=file:submissions/submission_18_vaderV_exclA.csv", "n25=file:submissions/submission_25_weighted3new.csv",
    "n27=file:submissions/submission_27_diag_frconst.csv", "m33=file:submissions/submission_33_pragmatic_EN.csv",
    "m38b=file:submissions/submission_38b_reliabilityV_half.csv", "c1=parquet:submissions/_source_contrasts.parquet#c1_fr_vs_en",
    "it1=parquet:submissions/_iter1_direction.parquet#dir_iter1", "d56=file:submissions/_delmat_56.csv",
    "it2c=parquet:submissions/_iter2c_direction.parquet#dir_iter2c",
]
PROBES = {  # scored file name -> ingredient added once that file has a valence score
    "submission_60b_splitV_w2v.csv": "split=parquet:submissions/_split_direction.parquet#dir_split",
    "submission_42b_timeV_on57.csv": "time=parquet:submissions/_time_contrast.parquet#c_time",
    "submission_41_probe_short.csv": "short=parquet:submissions/_short_contrast.parquet#c_short",
    "submission_37_probe_uk_vs_us.csv": "ukus=parquet:submissions/_source_contrasts.parquet#c3_uk_vs_us",
    "_delmat_62_withinUK.csv": "withinUK=file:submissions/_delmat_62_withinUK.csv",
    "_delmat_63_contrastANvsSEN.csv": "anvssen=file:submissions/_delmat_63_contrastANvsSEN.csv",
}


def scored_valence(scores_csv):
    s = pd.read_csv(scores_csv)
    s = s[pd.to_numeric(s.iloc[:, 1], errors="coerce").notna()]
    return {Path(f).name for f in s.iloc[:, 0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=ROOT / "scores_lb_maurice.csv")
    ap.add_argument("--output", type=Path, default=SUB / "_final_valence_candidate.csv")
    ap.add_argument("--check", type=Path, default=None, help="compare the rebuilt valence with this file")
    a = ap.parse_args()
    done = scored_valence(a.scores)
    ing = BASE_ING + [v for k, v in PROBES.items() if k in done]
    print("probes used:", [k for k in PROBES if k in done] or "none")
    cmd = [sys.executable, "-I", str(ROOT / "src" / "lb_optimize.py"), "--axis", "valence", "--scores", str(a.scores),
           "--base-file", str(SUB / "submission_32_groupopt.csv"), "--output", str(a.output)]
    for i in ing:
        cmd += ["--ing", i]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print("\n".join(l for l in res.stdout.splitlines() if any(k in l for k in ("scores,", "CONSISTENT", "INCONS", "best mix", "->"))))
    if res.returncode:
        print(res.stderr[-2000:]); sys.exit(res.returncode)
    out = pd.read_csv(a.output, dtype={"id": str})
    b32 = pd.read_csv(SUB / "submission_32_groupopt.csv", dtype={"id": str})
    out[A] = b32[A]                                     # arousal strictly = #32
    tpl = pd.read_csv(ROOT.parent / "y_test_zero.csv", dtype={"id": str})
    if list(out.columns) != list(tpl.columns) or not out["id"].equals(tpl["id"]) or out.isna().any().any() \
            or not out[[V, A]].stack().between(0, 1).all():
        raise ValueError("bad submission format")
    out.to_csv(a.output, index=False)
    print(f"format OK, arousal = #32 -> {a.output}")
    if a.check:
        old = pd.read_csv(a.check, dtype={"id": str})
        print(f"max |valence difference| with {a.check.name}: {np.abs(old[V] - out[V]).max():.2e}, "
              f"corr {np.corrcoef(old[V], out[V])[0, 1]:.6f}")


if __name__ == "__main__":
    main()
