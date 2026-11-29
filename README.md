# Hi!ckathon 2026 — Team 5 · AI & Democracy

> The present code is developed during a contest called « HI!CKATHON » organized at the request of
> HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
> License: LGPL v3

Predicting the emotionality (valence and arousal) of parliamentary speeches: Assemblée nationale, Sénat, UK House of
Commons, US Congress. No labels are available: everything is unsupervised, without pre-trained models.

## Code assessment: pre-processing + inference on 10,000 rows
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python exam.py            # reads train.csv (first 10,000 rows), writes preds_10k.csv
```
The input is a CSV or Parquet file with the organisers' columns; only the first 10,000 rows are read. The checkpoint
must be in `models/final/`.
The organisers' data, the submission files and the fitted models (`models/final/`) are not versioned.

### What this model is
The leaderboard submissions are blends of signals, optimised with the leaderboard scores: valence 68
(`src/build_final.py`, `src/lb_optimize.py`) and arousal 71 (`src/build_71.py`, `src/arousal_probe_solver.py`).
`src/final_inference.py` is a **distillation** of those two files: one LightGBM per
axis, trained from scratch on our own predictions. It **approximates** the submitted files. On the 74,460 speeches
held out from the distillation, its CCC is 0.967 **with submission 68** (valence) and 0.988 **with submission 71** (arousal). This measures
fidelity to our blends, not accuracy on the hidden target.

## Files
| File | Role |
|---|---|
| `src/final_inference.py` | Standalone inference (and distillation) |
| `src/convert_to_parquet.py` | CSV to Parquet |
| `src/lb_optimize.py`, `src/build_final.py`, `scores_lb_maurice.csv` | Blend of the signals, calibrated on the leaderboard |
| `src/vader_sat.py`, `vader_nrc.py`, `lexicon_score.py`, `recipe_library.py`, `signals_v2.py`, `make_signals.py`, `peak_end.py`, `polar_windows.py`, `pragmatic_signal.py`, `build_english_only.py` | Signals |
| `src/distant_model.py`, `src/w2v_lexicon.py` | Text models trained from scratch (distant supervision, Word2Vec) |
| `src/arousal_probe_solver.py`, `build_58b.py`, `build_65.py`, `build_66.py`, `build_68.py`, `build_69.py`, `build_70.py`, `build_71.py` | Arousal probes and final blend |
| `src/unsupervised_s3.py` | Earlier lexicon-based strategy, fast fallback (`models/unsup_config.json`) |
| `src/task2_themes.ipynb` | Task 2: themes and fixed-effect regressions |
| `docs/` | Method note and literature |

The signal scripts need the NRC VAD lexicon (`data/lexicons/`, non-commercial licence, not redistributed) and NLTK VADER.
