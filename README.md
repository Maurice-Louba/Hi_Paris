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
Les fichiers des organisateurs ne sont **jamais** versionnés (confidentiels, règlement art. 7 bis et 13).

## Organisation des dossiers (Drive ou local)
```
<racine>/                      # MyDrive sur Colab, ou TEAM5_DRIVE_ROOT en local
├── Hi!ckathon-Challenge/      # fichiers des organisateurs (x_train_final.csv, x_test_final.csv, y_test_zero.csv, y_train.csv…)
└── team5/
    ├── data/                  # Parquet produits par test.ipynb
    ├── task1_outputs/run_*/   # modèles, soumission, dossier inference/
    └── task2_outputs/         # tableaux et figures de la tâche 2
```

## Enchaînement
| Étape | Fichier | Ce qu'il fait |
|---|---|---|
| 1 | `src/test.ipynb` | CSV → Parquet (float32) + vérification ligne à ligne |
| 2 | `src/unsupervised_s3.py` | **Tâche 1 (non supervisée, depuis le 28/11)** : `fit` sur le train sans étiquette, puis `predict` = inférence seule (évaluation du code). Stratégie : `docs/TACHE1_NON_SUPERVISEE.md` |
| 3 | `src/task1_pipeline.ipynb`, `src/predict.py` | Pipeline supervisé préparé avant l'annonce « pas d'étiquettes » ; conservé pour mémoire |
| 4 | `src/task2_themes.ipynb` | Tâche 2 : repérage des thèmes, régressions à effets fixes (section 10), robustesse |

Les notebooks tournent sur Colab ou en local (`TEAM5_DRIVE_ROOT=<racine>`). **Vider les sorties avant chaque commit** si elles contiennent autre chose que des agrégats.

Historique et justification de chaque choix : `JOURNAL.md` (corrections du 28/11 : section 7). Plan de l'article : `ARTICLE_PLAN.md`.

Anciens scripts conservés pour mémoire : `src/convert_to_parquet.py`, `src/eda.py`, `src/baseline.py` (remplacé par `task1_pipeline.ipynb`).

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
