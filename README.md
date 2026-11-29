# Hi!ckathon 2026 — Team 5 · AI & Democracy

> The present code is developed during a contest called « HI!CKATHON » organized at the request of
> HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
> License: LGPL v3

Predicting the emotionality (valence and arousal) of parliamentary speeches: Assemblée nationale, Sénat, UK House of
Commons, US Congress. No labels are available: everything is unsupervised, without pre-trained models.

## Code assessment: pre-processing + inference on 10,000 rows
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/convert_to_parquet.py        # only if data/test.parquet does not exist yet
.venv/bin/python src/final_inference.py predict --input data/test.parquet --output preds.csv --nrows 10000
```
The organisers' data, the submission files and the fitted models (`models/final/`) are not versioned.

### What this model is
The leaderboard submission is a blend of signals, optimised with the leaderboard scores (`src/build_final.py`,
`src/lb_optimize.py`). `src/final_inference.py` is a **distillation** of that blend (submission 68): one LightGBM per
axis, trained from scratch on our own predictions. It **approximates** the submitted file. On the 74,460 speeches
held out from the distillation, its CCC **with submission 68** is 0.967 (valence) and 0.992 (arousal). This measures
fidelity to our blend, not accuracy on the hidden target.

## Files
| File | Role |
|---|---|
| `src/final_inference.py` | Standalone inference (and distillation) |
| `src/convert_to_parquet.py` | CSV to Parquet |
| `src/lb_optimize.py`, `src/build_final.py`, `scores_lb_maurice.csv` | Blend of the signals, calibrated on the leaderboard |
| `src/vader_sat.py`, `vader_nrc.py`, `lexicon_score.py`, `recipe_library.py`, `signals_v2.py`, `make_signals.py`, `peak_end.py`, `polar_windows.py`, `pragmatic_signal.py`, `build_english_only.py` | Signals |
| `src/distant_model.py`, `src/w2v_lexicon.py` | Text models trained from scratch (distant supervision, Word2Vec) |
| `src/unsupervised_s3.py` | Earlier lexicon-based strategy, fast fallback (`models/unsup_config.json`) |
| `src/task2_themes.ipynb` | Task 2: themes and fixed-effect regressions |
| `docs/` | Method note and literature |

The signal scripts need the NRC VAD lexicon (`data/lexicons/`, non-commercial licence, not redistributed) and NLTK VADER.
