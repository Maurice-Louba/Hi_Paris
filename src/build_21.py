# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Submission #21: the mix of #20 (submission_20_bestmix.csv, scored 0.52 / 0.66) + dose 1.0 of the
distant-supervision text model (src/distant_model.py), on each axis. Measurement file.

Per axis:
  1. solve the target (mu, sigma, covariances) from all scored submissions with src/lb_optimize.py's model
     (ingredients: the same as for #20, the #18 file carrying VADER / excl_log);
  2. base = z(column of submission_20_bestmix.csv)  -- exactly the #20 mix;
  3. new = distant-model column, minus its part explained by ALL the ingredients and by the base;
  4. submission = clip(mu + sigma * z(base + DOSE * new / sd(new)), 0, 1).
Prints the prediction table (written BEFORE any submission) and the checks.

    python src/build_21.py --signal chunk400 [--dose 1.0] [--output submissions/submission_21_distantV_distantA.csv]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lb_optimize import COL, load, solve, z  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions"
FAM = ("V|v21|q25|none|skip|hits,V|v21|q10|sent|skip|egal,V|v21|q25|sent|skip|hits,V|v21|q25|sent|neutre|mots,"
       "V|v21|q10|5|skip|hits,V|v21|q10|5|skip|egal,V|v21|q10|5|neutre|egal")
ING = {
    "valence": [("nrc", "feature:nrc_V_mean"), ("q90", f"file:{SUB / 'sub_L_q90V_chunk10A.csv'}"),
                ("malik", f"blend:{SUB / '_recettes_full.parquet'}#{FAM}"),
                ("domq10", f"parquet:{SUB / '_val_new_signals.parquet'}#domq10"),
                ("glove", f"parquet:{SUB / '_glove_signals.parquet'}#glove04_11"),
                ("n18", f"file:{SUB / 'submission_18_vaderV_exclA.csv'}")],
    "arousal": [("nrc", "feature:nrc_A_mean"), ("chunk10", f"file:{SUB / 'sub_L_q90V_chunk10A.csv'}"),
                ("emph", f"file:{SUB / 'submission_4_blendV_emphA.csv'}"),
                ("cand", f"parquet:{SUB / '_excl_cand.parquet'}#cand"),
                ("n18", f"file:{SUB / 'submission_18_vaderV_exclA.csv'}")],
}


def axis_build(axis, ids, scores, signal, dose, rng):
    ing = {n: load(s, axis, ids) for n, s in ING[axis]}
    B = np.column_stack([v - v.mean() for v in ing.values()])
    sc = scores[scores[axis].notna()]
    terms = []
    for f in sc["fichier"]:
        p = load(f"file:{ROOT / f}", axis, ids)
        coef, *_ = np.linalg.lstsq(B, p - p.mean(), rcond=None)
        terms.append((p.mean(), p.var(), coef))
    res, sols, S = solve(B, terms, sc[axis].to_numpy(float), 120, rng)
    mu = float(np.median([s[0] for s in sols])); sig = float(np.median([s[1] for s in sols]))
    base = load(f"file:{SUB / 'submission_20_bestmix.csv'}", axis, ids)
    cb, *_ = np.linalg.lstsq(B, base - base.mean(), rcond=None)
    R0 = np.array([(cb @ s[2]) / (base.std() * s[1]) for s in sols])          # corr(#20, target)
    zb = z(base)
    x = load(f"parquet:{SUB / '_distant_test.parquet'}#ds_{axis}{signal}", axis, ids)
    cx, *_ = np.linalg.lstsq(B, x - x.mean(), rcond=None)
    rp = x - x.mean() - B @ cx
    new_share = rp.var() / x.var()
    rp = rp - zb * np.mean(rp * zb)
    pred = np.clip(mu + sig * z(zb + dose * rp / rp.std()), 0, 1)
    return dict(pred=pred, mu=mu, sig=sig, R0=float(np.median(R0)), fit=res, new_share=new_share,
                clipped=float(((pred <= 0) | (pred >= 1)).mean()), corr_base=float(np.corrcoef(pred, base)[0, 1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signal", choices=["chunk400", "whole"], default="chunk400")
    ap.add_argument("--dose", type=float, default=1.0)
    ap.add_argument("--scores", type=Path, default=ROOT / "scores_lb_maurice.csv")
    ap.add_argument("--template", type=Path, default=ROOT.parent / "y_test_zero.csv")
    ap.add_argument("--output", type=Path, default=SUB / "submission_21_distantV_distantA.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    tpl = pd.read_csv(args.template, dtype={"id": str})
    scores = pd.read_csv(args.scores)
    suffix = "_chunk400" if args.signal == "chunk400" else ""
    out = tpl[["id"]].copy()
    for axis in ("valence", "arousal"):
        r = axis_build(axis, tpl["id"], scores, suffix, args.dose, rng)
        out[COL[axis]] = r["pred"]
        print(f"[{axis}] fit residual {r['fit']:.4f} | target mean {r['mu']:.3f} std {r['sig']:.3f} | corr(#20, target) {r['R0']:.3f} "
              f"| new info in the model {r['new_share']:.0%} | corr with #20 {r['corr_base']:.3f} "
              f"(theory {1 / np.sqrt(1 + args.dose ** 2):.3f}) | clipped {r['clipped']:.3%}")
        for rr in (0.0, 0.1, 0.2, 0.3, 0.5):
            print(f"     new part corr {rr:.1f}: this file ~{(r['R0'] + args.dose * rr) / np.sqrt(1 + args.dose ** 2):.2f}, "
                  f"next at ideal dose ~{np.sqrt(r['R0'] ** 2 + rr ** 2):.2f}")
    ok = (list(out.columns) == list(tpl.columns) and out["id"].equals(tpl["id"]) and not out.isna().any().any()
          and out.iloc[:, 1:].stack().between(0, 1).all())
    if not ok:
        raise ValueError("bad submission format")
    out.to_csv(args.output, index=False)
    print(f"format OK -> {args.output}")


if __name__ == "__main__":
    main()
