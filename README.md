# Hi!ckathon 2026 — Team 5 · AI & Democracy

> The present code is developed during a contest called « HI!CKATHON » organized at the request of
> HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
> License: LGPL v3

Predicting the emotionality (valence & arousal) of parliamentary speeches
(Assemblée nationale, Sénat, UK House of Commons, US Congress).

## Setup
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Place the organisers' files in `../Hi!ckathon-Challenge/` (they are **not** versioned — confidential, rules art. 7 bis & 13), then:
```bash
.venv/bin/python src/convert_to_parquet.py   # CSV -> data/*.parquet (float32)
.venv/bin/python src/eda.py                  # tables + figures in reports/
.venv/bin/python src/baseline.py --y <y_train.csv>   # LightGBM, 5-fold CV stratified by parliament
```

## Conversion CSV → parquet float32 (`src/convert_to_parquet.py`)

`x_train_final.csv` fait 2 Go (869 896 discours × 218 colonnes) : le recharger à chaque essai est lent et gourmand en RAM.
Le script le convertit **une seule fois** en `data/train.parquet` (≈ 480 Mo) et `data/test.parquet`.

Comment il procède :
1. **Lecture de l'en-tête seul** (`pd.read_csv(..., nrows=0)`) pour connaître les colonnes.
2. **Types imposés à la lecture** (`dtype=`) :
   - les 214 variables numériques → `float32` (au lieu du `float64` par défaut de pandas) ;
   - `id`, `clean_text` → `string`, `source` → catégorie.
3. **Lecture par blocs de 50 000 lignes** (`chunksize=50_000`) : on ne charge jamais les 2 Go d'un coup.
4. Pour chaque bloc : `date` → `datetime`, puis écriture dans le fichier parquet (`pyarrow.ParquetWriter`, compression zstd).

Pourquoi `float32` :
- **2 fois moins de mémoire** que `float64` (4 octets au lieu de 8 par valeur) : ≈ 0,7 Go au lieu de ≈ 1,5 Go pour les variables numériques du train ;
- **aucune perte utile** : `float32` garde ~7 chiffres significatifs, bien plus que la précision des variables (fréquences, moyennes de lexique) et que ce dont les modèles à base d'arbres ont besoin ;
- LightGBM et XGBoost travaillent de toute façon en `float32` en interne.

Pourquoi parquet : format en colonnes, compressé, qui conserve les types → rechargement en quelques secondes,
et possibilité de ne lire que certaines colonnes (`pd.read_parquet(path, columns=[...])`).

Pour reproduire la même conversion sur un autre fichier dans un notebook :
```python
import pandas as pd
cols = pd.read_csv(src, nrows=0).columns
dtypes = {c: "float32" for c in cols if c not in ["id", "clean_text", "date", "source"]}
df = pd.read_csv(src, dtype=dtypes, parse_dates=["date"])   # ou chunksize=... si le fichier est gros
df.to_parquet("data/mon_fichier.parquet", index=False)
```
