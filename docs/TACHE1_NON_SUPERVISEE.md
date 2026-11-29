# Tâche 1 — Stratégie non supervisée (Team 5)

> Document de travail à relire par l'équipe. Chaque affirmation chiffrée indique d'où elle vient.
> Code : `src/unsupervised.py`. Historique des décisions : `JOURNAL.md`, sections 7 et 9.
> Dernière mise à jour : samedi 28/11, 12h25.
>
> **⚠️ Mise à jour 12h20 : le lexique NRC VAD est autorisé et le budget est de 20 soumissions. Les prédictions doivent être dans [0, 1] (organisateurs, 12h16). La priorité devient le recalcul de la cible avec `src/lexicon_scores.py` (voir `JOURNAL.md` § 10). Les hypothèses ci-dessous (H1 à H8) deviennent le plan de repli.**

## 1. Ce qui a changé samedi matin

| Avant (vendredi soir) | Maintenant (samedi 10h30, consignes des organisateurs) |
|---|---|
| On attendait `y_train` pour entraîner un modèle supervisé | **Aucune étiquette n'est fournie** : apprentissage non supervisé |
| Métrique inconnue | **CCC de Lin**, calculé séparément pour la valence et pour l'arousal |
| Un leaderboard | **Deux leaderboards** (Valence, Arousal), chacun avec ses soumissions |
| — | Classement intermédiaire sur un sous-ensemble du test ; **classement final sur un autre sous-ensemble** |
| — | Les scores affichés n'ont que **2 décimales** |

`y_test_sample.csv` (reçu le 28/11) n'est pas un échantillon étiqueté : 372 812 lignes à zéro, même gabarit que `y_test_zero.csv`.

Conséquence : le pipeline supervisé (`task1_pipeline.ipynb` : LightGBM, Ridge empilé, validation groupée) **ne s'applique plus à la tâche 1**. On garde ses acquis : prétraitement, contrôles de format, principe « entraînement puis inférence seule » pour l'évaluation du code.

## 2. La métrique : ce qu'il faut optimiser

```
CCC = 2·ρ·σx·σy / (σx² + σy² + (μx − μy)²)  =  ρ × facteur d'échelle
```

- ρ : corrélation entre prédiction et cible (qualité du **signal**).
- Le facteur d'échelle vaut 1 quand moyenne et écart-type des prédictions égalent ceux de la cible.
- **Le meilleur CCC atteignable avec un signal donné est sa corrélation ρ**, obtenue en calant moyenne et écart-type.
- Donc deux leviers indépendants : améliorer le signal, et améliorer l'échelle.

Leçon de S1 : un signal identique à S2 mais sur l'échelle −1 à 1 a obtenu 0,06 au lieu de 0,27. **L'échelle compte autant que le signal.**

## 3. D'où vient probablement la cible

Le nom `*_chunks_weighted_mean` suggère : texte découpé en morceaux, note par morceau (probablement un modèle), moyenne pondérée. Hypothèse, non confirmée par les organisateurs.

Indices :
- NRC brut n'obtient que 0,27 (valence) et 0,13 (arousal) : la cible n'est pas le lexique NRC (sinon CCC proche de 1).
- Les travaux d'Y. Algan sur l'émotion à l'Assemblée (note CEPREMAP « La Fièvre parlementaire », 2025) utilisent des LLM, pas un lexique.

## 4. Constats tirés des données (échantillon de 10 000 discours)

| Constat | Chiffres | Ce que ça implique |
|---|---|---|
| Le lexique est hétéroscédastique selon la longueur | Écart-type de `nrc_V_mean` : 0,134 (≤ 5 mots) → 0,027 (> 100 mots) | Bruit énorme sur les textes courts, écrasement vers la moyenne sur les longs (H1) |
| Les exclamations sont françaises et concentrées dans les textes courts | « ! » présent dans 24 % des discours FR, ≈ 0 % UK/US ; 55 % des discours ≤ 5 mots | L'arousal NRC ignore l'emphase (corrélation 0,06 avec les « ! ») et classe la France sous UK/US (H8) |
| D'autres vues du texte prédisent bien le lexique | Ridge sur TF-IDF du texte original → NRC : r = 0,75 (V), 0,79 (A) ; GloVe : 0,67 | On peut débruiter NRC avec des modèles entraînés par nous (H3) |
| Formules de procédure | Valence NRC plus basse pour les discours de 5 à 10 mots (0,53 contre 0,56) | La correction de longueur garde le niveau de chaque tranche |

## 5. Hypothèses et plan d'expériences

| # | Hypothèse | Mode dans `unsupervised.py` | Statut |
|---|---|---|---|
| H1 | Le lexique est trop bruité sur les textes courts et écrasé sur les longs | `--valence length` / `--arousal length` | Testé en S3 (valence) |
| H2 | La cible est plus dispersée que NRC | `--stretch-valence k` / `--stretch-arousal k` | Tour 4 (idée de l'équipe : `S3_stretch`, ×1,7 V, ×1,5 A) |
| H3 | Débruiter NRC par d'autres vues du texte | `fit --denoise` puis `--views lexique,texte,dense` | Tour 5 |
| H4 | La valence d'un modèle réagit aux mots chargés, pas aux neutres | `--valence composite` | En réserve |
| H5/H8 | L'arousal suit l'intensité et l'emphase (« ! », intensificateurs) | `--arousal composite` | Testé en S3 (arousal) |
| H6 | Écarts entre parlements dus à la traduction | à coder si besoin | Incertaine |
| H7 | La moyenne de la cible diffère de celle de NRC | — | **Seulement si les organisateurs autorisent le calage sur le leaderboard** (art. 7 bis v) |

**Une hypothèse par leaderboard et par envoi** : chaque leaderboard ne lit que sa colonne, donc un même fichier teste une hypothèse en valence et une autre en arousal.

**Règle de décision** : on garde un changement seulement s'il gagne au moins +0,01 (2 décimales affichées) ; sinon retour à la meilleure version connue.

## 6. Détail exact de chaque mode

Toutes les statistiques sont calculées par `fit` sur le **train** (869 896 discours, aucune étiquette). `predict` les applique telles quelles : le résultat ne dépend pas de la taille du fichier d'entrée (même calcul sur 10 000 lignes en évaluation du code).

Dans tous les modes, le score standardisé `z` (borné à ±4) est remis à l'échelle de NRC brut :
`prédiction = moyenne_NRC + stretch × écart-type_NRC × z`, puis bornée à [0, 1].

- **`nrc`** : `z = (NRC − moyenne) / écart-type` sur tout le train. Discours sans mot reconnu : `z = 0`.
- **`length`** (H1) : 20 tranches de longueur (quantiles de `log_n_words` du train). `z = (NRC − moyenne de la tranche) / écart-type de la tranche`. La moyenne NRC de la tranche est ensuite rajoutée : on corrige la **dispersion**, pas le **niveau**.
- **`composite`** : moyenne de z-scores par groupe, puis somme pondérée, re-standardisée sur le train.
  - Valence (H4) : groupe lexique ⅔ (`nrc_V_mean`, `nrc_V_fraction_above_060`, −`nrc_V_fraction_below_040`, `ctx_extreme_positive_fraction`, −`ctx_extreme_negative_fraction`) ; groupe rhétorique ⅓ (`en_thanks_density`, `en_positive_frame_density`, −`en_negative_frame_density`, −`en_confrontation_density`).
  - Arousal (H8) : groupe lexique ½ (`nrc_A_mean`, `ctx_high_arousal_fraction`) ; groupe emphase ½ (`exclamation_present`, `native_exclamation_sentence_fraction`, `en_intensifier_density`, `en_emphasis_density`).
  - Exclues volontairement : majuscules (convention du Congrès), ponctuation répétée (Sénat) : elles mesurent la transcription.
- **`--views`** (H3, modes `nrc`/`length`) : moyenne du z lexical et des prédictions de deux Ridge entraînés à prédire ce z sans voir NRC : TF-IDF (hachage, mots + paires) du **texte original**, et variables denses hors `nrc_*`/`ctx_*`. Entraînés sur 400 000 discours du train.

## 7. Journal des soumissions

| # | Heure | Fichier | Valence | Arousal | Score V | Score A | Conclusion |
|---|---|---|---|---|---|---|---|
| S1 | ≈ 10h45 | `submission_S1_linear.csv` | 2 × NRC − 1 | 2 × NRC − 1 | 0,06 | — | Échelle −1 à 1 fausse |
| S2 | 11h07 | `submission_S2_nrc_raw.csv` | NRC brut | NRC brut | 0,27 | 0,13 | Base confirmée, identique aux autres équipes |
| S3 | suspendue | `submission_3_stretchV_emphA.csv` | étirement ×1,7 | `composite` (H8) | | | Suspendue (§ 10 du journal) |

Repères des autres équipes (11h37) : valence 0,43 (1er), 0,38, 0,35 ; arousal 0,52 (1er), 0,32, 0,24.

## 8. Reproduire

```bash
python src/unsupervised.py fit --train data/train.parquet --out models/unsup_config.json
python src/unsupervised.py predict --config models/unsup_config.json --input data/test.parquet \
    --template y_test_sample.csv --output submissions/submission_S3_lenV_emphA.csv \
    --valence length --arousal composite
```
Attendu : 372 812 prédictions ; valence moyenne 0,564, écart-type 0,067 ; arousal moyenne 0,463, écart-type 0,056. Temps : environ 2 s.

## 9. Points de vigilance pour la relecture

1. **Pas de réglage fin sur le classement intermédiaire** : le classement final utilise un autre sous-ensemble.
2. **Calage sur le leaderboard (H7)** : comparer quelques variantes est de la sélection de modèle ; calculer exactement la moyenne et l'écart-type de la cible à partir des scores relève de l'art. 7 bis v. Attente de la réponse des organisateurs.
3. **Aucun modèle pré-entraîné** : NRC et GloVe sont des variables fournies par les organisateurs ; les Ridge de H3 sont entraînés par nous, sur des pseudo-cibles, sans étiquette.
4. Les poids des composites sont **choisis a priori**, pas appris (pas d'étiquette) : ils sont un point faible assumé, à documenter dans les limites.
5. Question ouverte décisive : **quelle soumission compte pour le classement final (la dernière ou la meilleure) ?**
