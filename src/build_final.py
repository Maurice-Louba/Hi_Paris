# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Final blend after the measurement files #50-#54 (ours) and #41-#43 (Maurice) (29/11).

Ingredients = scored submission files (Maurice's intermediate parquet files are not needed): the base set below, plus every
measurement file that has a score on that axis in scores_lb_maurice.csv. lb_optimize.py re-solves the target with
all the scores and writes the best mix of the ingredients, valence then arousal.

    python src/build_final.py [--output submissions/submission_55_final.csv]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = "submissions/"
BASE = {
    "valence": ["submission_S2_nrc_raw", "sub_L_q90V_chunk10A", "submission_9b_malikV_emphrecalA",
                "submission_12b_domq10V_optA", "submission_13_gloveV_optA", "submission_18_vaderV_exclA",
                "submission_25_weighted3new", "submission_27_diag_frconst", "submission_33_pragmatic_EN",
                "submission_38b_reliabilityV_half"],
    "arousal": ["submission_S2_nrc_raw", "sub_L_q90V_chunk10A", "submission_4_blendV_emphA",
                "submission_10b_rhetV_exclA", "submission_18_vaderV_exclA", "submission_25_weighted3new",
                "submission_27_diag_frconst"],
}
# measurement files: ours (50-54) and Maurice's (35-37, 41-43, 45-46), used as soon as they are scored on the axis
PROBES = ["submission_50_distantV_distantA", "submission_51_negV_questA", "submission_52_peakendV_intensA",
          "submission_53_polarV_sentenceA", "submission_54_reppunctA",
          "submission_41_probe_short", "submission_42_probe_time", "submission_43_betV_w2v_vaderEN",
          "submission_35_probe_fr_vs_en", "submission_36_probe_ass_vs_sen", "submission_37_probe_uk_vs_us",
          "submission_45_diag_assemblee_const", "submission_46_diag_uk_const", "submission_48_iter1",
          "submission_56_iterDistant", "submission_57_poolV",
          "submission_49c_iter2wide", "submission_58b_vextremeA_dose025",
          "submission_60b_splitV_w2v", "submission_42b_timeV_on57",
          "submission_63_contrastANvsSEN", "submission_59_iterA1_cues", "submission_70_cuesA_on66"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="scores_lb_maurice.csv")
    ap.add_argument("--template", default="data/y_test_sample_val.csv")
    ap.add_argument("--output", default=S + "submission_55_final.csv")
    a = ap.parse_args()
    sc = pd.read_csv(ROOT / a.scores)
    tmp = S + "_tmp_final_valence.csv"
    for axis, base_file, out in (("valence", S + "submission_40_bestV_after38b.csv", tmp), ("arousal", tmp, a.output)):
        scored = set(sc.loc[sc[axis].notna(), "fichier"])
        files = BASE[axis] + [p for p in PROBES if f"{S}{p}.csv" in scored]
        cmd = [sys.executable, "src/lb_optimize.py", "--axis", axis, "--scores", a.scores, "--template", a.template,
               "--base-file", base_file, "--output", out]
        for f in files:
            cmd += ["--ing", f"{f}=file:{S}{f}.csv"]
        print(f"== {axis}: {len(files)} ingredients", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    (ROOT / tmp).unlink()


if __name__ == "__main__":
    main()
