# Hi!ckathon 2026 — Team 5 · AI & Democracy

> The present code is developed during a contest called « HI!CKATHON » organized at the request of
> HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
> License: LGPL v3

Predicting the emotionality (valence & arousal) of parliamentary speeches
(Assemblée nationale, Sénat, UK House of Commons, US Congress).

## Setup
```bash
python3 -m venv .venv && .venv/bin/pip install pandas pyarrow scikit-learn lightgbm xgboost shap matplotlib seaborn openpyxl tabulate
```
Place the organisers' files in `../Hi!ckathon-Challenge/` (they are **not** versioned — confidential, rules art. 7 bis & 13), then:
```bash
.venv/bin/python src/convert_to_parquet.py   # CSV -> data/*.parquet (float32)
.venv/bin/python src/eda.py                  # tables + figures in reports/
.venv/bin/python src/baseline.py --y <y_train.csv>   # LightGBM, 5-fold CV stratified by parliament
```
