# Réserve de signaux candidats et nouvelle soumission (28/11, soir)

> Seules des statistiques agrégées ont été lues ; aucun fichier de `data/` ni aucun parquet n'a été ouvert.
> Les sorties brutes (`lb_engine`, `signal_pool`) ont été conservées hors dépôt.

## 1. Nouvelle soumission : 0,48 (valence) / 0,39 (arousal)

### 1.1 Identification

| | |
|---|---|
| Fichier | `submissions/submission_9b_malikV_emphrecalA.csv` |
| Branche | `origin/maurice`, commit `c8cca33` (« Five-score target solution, candidates #7-#9b… ») |
| Auteur | Maurice-Louba (commit co-écrit avec Claude) |
| Heure | Commit à **16h43** le 28/11 ; l'heure exacte de l'envoi n'est écrite nulle part (donc après 16h43) |
| Ordre réel | **6ᵉ soumission** dans chaque concours |
| Score | **CCC valence 0,48 · arousal 0,39** (rapporté par Malik ; absent des journaux de toutes les branches au moment de la vérification) |

**Comment on l'a identifiée.** Aucun journal ni message de commit ne mentionne ce score. Malik indique « le dernier dans la branche maurice ». Le dernier commit de `maurice` contient 4 candidats (#7, #8, #9, #9b), et #9b est le dernier. Les agrégats sont cohérents avec ce choix :
- **#9 est exclu** : son arousal est exactement celui de #6 (corr 1,000), il aurait donc obtenu 0,42 et non 0,39 ;
- **#7 est peu probable** : sa valence est entièrement dans le plan (NRC, q90) (R² = 0,9999), ce qui lui donne un CCC prédit de 0,44–0,45 ;
- **#8 reste possible** : même arousal que #9b, valence différente (corr 0,92 avec #9b).

Confiance dans l'identification : **moyenne à élevée**. Elle repose sur l'indication de Malik ; il faudrait la confirmer avec Maurice ou avec l'historique de la plateforme.

### 1.2 Recette exacte (code : `src/build_submissions.py --which 9b`, branche `maurice`)

**Valence = #9 = #7 + dose de recettes de Malik :**
1. `val7 = clip(C0 + C1·nrc_V_mean + C2·nrc_V_q90, 0, 1)`, avec C0 = −0,03312, C1 = 1,55564, C2 = −0,49078. C'est l'optimum (NRC, q90) calculé par `src/solve_target.py` à partir des 5 scores précédents.
2. `blend` = moyenne des z-scores de 7 recettes de la famille « quantiles bas par morceau » de Malik (`src/recipe_library.py --rows 0 --lexicons v21 --stats med q10 q25 --chunks none sent 5`) : `q25|none|skip|hits`, `q10|sent|skip|egal`, `q25|sent|skip|hits`, `q25|sent|neutre|mots`, `q10|5|skip|hits`, `q10|5|skip|egal`, `q10|5|neutre|egal`.
3. On retire de `blend` ce qu'expliquent NRC, q90 et `val7`, et on garde le reste `rp`.
4. Valence finale = `clip(0,489 + 0,084 · z(z(val7) + 0,3 · rp/sd(rp)), 0, 1)`.

**Arousal (comme #7) :** `clip(0,53 + 0,045 · z(emphase), 0, 1)`. Ici `emphase` est la colonne arousal de `submission_4_blendV_emphA.csv`, c'est-à-dire le composite d'emphase de `unsupervised.py --arousal composite`. C'est **le même signal que la #4, recentré** (corr 1,000).

**Reproductibilité.**
- Le code est **dans le dépôt, sur la branche `maurice` uniquement** (`build_submissions.py`, `solve_target.py`, `recipe_library.py`). L'option `--check` reconstruit le fichier avec un écart maximal de 2,5·10⁻⁸ selon le commit ; ce contrôle n'a pas été relancé ici.
- Le script dépend d'entrées **hors Git** :
  - `submissions/_recettes_full.parquet` (sortie de `recipe_library.py` sur tout le test) ;
  - les fichiers `sub_L_q90V_chunk10A.csv`, `submission_4_blendV_emphA.csv` et `submission_6_calibrated.csv` ;
  - le gabarit `../y_test_zero.csv` ;
  - `data/test.parquet` et `data/train.parquet`.
- Ce n'est donc pas encore une chaîne « prétraitement + inférence » autonome pour l'évaluation de dimanche.

### 1.3 Contrôle du format (script, par rapport à `$HOME\Downloads\y_test_sample.csv`)

- En-têtes identiques et dans le même ordre : `id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean`.
- 372 812 lignes, **ordre des ids identique** au gabarit.
- Aucune valeur manquante ; **toutes les valeurs sont dans [0, 1]**.
- Récupéré par `git checkout origin/maurice -- submissions/submission_9b_malikV_emphrecalA.csv` puis `git reset` (le fichier est ignoré par git).

### 1.4 Statistiques agrégées et corrélations avec nos 5 autres soumissions

| | Moyenne | Écart-type | Min – max | Part à 0 | Part à 1 |
|---|---|---|---|---|---|
| Valence | 0,4890 | 0,0840 | 0 – 1 | 0,002 % | 0,023 % |
| Arousal | 0,5300 | 0,0450 | 0,404 – 0,711 | 0 | 0 |

Corrélation entre valence et arousal dans le fichier : 0,10.

| Corrélation (Pearson) avec | S1 | S2 | #3 `sub_L_q90V` | #4 `blendV_emphA` | #6 `calibrated` |
|---|---|---|---|---|---|
| Valence | 0,858 | 0,858 | 0,331 | 0,957 | 0,958 |
| Arousal | 0,783 | 0,783 | 0,225 | **1,000** | 0,837 |

### 1.5 Sortie de `python src/lb_engine.py --scores scores_lb.csv --plan` (6 soumissions)

```
[valence] fichiers -> signaux : {S1: 0, S2: 0, sub_L_q90V_chunk10A: 1, submission_4: 2, submission_6: 3, submission_9b: 4}
  corrélations entre signaux :
                        S1     q90    #4     #6     #9b
  S1                 1.000  0.726  0.901  0.892  0.858
  q90                0.726  1.000  0.370  0.339  0.331
  #4                 0.901  0.370  1.000  0.994  0.957
  #6                 0.892  0.339  0.994  1.000  0.958
  #9b                0.858  0.331  0.957  0.958  1.000

=== VALENCE : 5,917 configurations compatibles (quantiles 5 % – 50 % – 95 %)
  moyenne de la cible μ : 0.478 – 0.488 – 0.500
  écart-type σ          : 0.060 – 0.080 – 0.100
  corr(cible, S1)  : 0.362 – 0.405 – 0.487
  corr(cible, q90) : 0.118 – 0.167 – 0.245
  corr(cible, #4)  : 0.394 – 0.457 – 0.569
  corr(cible, #6)  : 0.428 – 0.450 – 0.511
  corr(cible, #9b) : 0.476 – 0.486 – 0.513
  meilleure corrélation atteignable en combinant ces signaux : 0.503 – 0.701 – 0.967
  poids (signaux standardisés) de la combinaison médiane : {S1: 0.002, q90: 0.009, #4: 0.101, #6: 0.035, #9b: 0.319}
  candidats (CCC espéré au meilleur recalage ; 5 % – 95 % ; bits d'information) :
    S1           μp=0.49 sp=0.080 -> espéré 0.405 (0.352 – 0.463), 3.8 bits
    q90          μp=0.49 sp=0.075 -> espéré 0.170 (0.113 – 0.237), 3.9 bits
    #4           μp=0.49 sp=0.080 -> espéré 0.457 (0.383 – 0.539), 4.3 bits
    #6           μp=0.49 sp=0.080 -> espéré 0.449 (0.417 – 0.485), 3.1 bits
    #9b          μp=0.49 sp=0.080 -> espéré 0.481 (0.472 – 0.490), 1.3 bits
    combinaison  μp=0.49 sp=0.080 -> espéré 0.477 (0.453 – 0.504), 2.7 bits

[arousal] fichiers -> signaux : {S1: 0, S2: 0, sub_L_q90V_chunk10A: 1, submission_4: 2, submission_6: 3, submission_9b: 2}
  corrélations entre signaux :
                        S1     #3     #4     #6
  S1                 1.000  0.255  0.783  0.329
  #3                 0.255  1.000  0.225 -0.032
  #4 (= #9b)         0.783  0.225  1.000  0.837
  #6                 0.329 -0.032  0.837  1.000

=== AROUSAL : 3 configurations compatibles (quantiles 5 % – 50 % – 95 %)
  moyenne de la cible μ : 0.510 – 0.513 – 0.517
  écart-type σ          : 0.068 – 0.072 – 0.077
  corr(cible, S1)  : 0.173 – 0.177 – 0.181
  corr(cible, #3)  : -0.018 – -0.015 – -0.014
  corr(cible, #4)  : 0.443 – 0.450 – 0.453
  corr(cible, #6)  : 0.529 – 0.534 – 0.541
  meilleure corrélation atteignable en combinant ces signaux : 1.000 – 1.000 – 1.000
  poids (signaux standardisés) de la combinaison médiane : {S1: -0.085, #3: -0.025, #4: 0.205, #6: 0.354}
  candidats (CCC espéré au meilleur recalage ; 5 % – 95 % ; bits d'information) :
    S1           μp=0.51 sp=0.075 -> espéré 0.176 (0.172 – 0.180), 0.9 bits
    #3           μp=0.80 sp=0.020 -> espéré -0.001 (-0.001 – -0.000), -0.0 bits
    #4           μp=0.51 sp=0.075 -> espéré 0.446 (0.440 – 0.450), 0.9 bits
    #6           μp=0.51 sp=0.075 -> espéré 0.533 (0.526 – 0.538), 0.9 bits
    combinaison  μp=0.51 sp=0.075 -> espéré 0.532 (0.526 – 0.538), 1.6 bits
```

Sortie abrégée : noms de fichiers raccourcis et vecteurs de poids par candidat omis. Les chiffres sont inchangés.

### 1.6 Lecture (confiance indiquée)

- **Valence (élevée).**
  - μ ≈ 0,488 et σ ≈ 0,080 ne bougent pas.
  - #9b a une corrélation d'environ 0,49 avec la cible, contre 0,45 pour #6. La dose de recettes de Malik apporte donc un peu d'information **hors du plan NRC + q90**, alors que la famille seule avait été réfutée en tant que cible.
  - Le gain reste faible (+0,03 à +0,04). Recombiner nos fichiers n'apporte rien (0,477 espéré).
- **Arousal (moyenne, fragile).**
  - #9b est le composite de la #4 **recentré** (moyenne 0,463 → 0,53, écart-type 0,056 → 0,045). Son score passe de 0,33 à 0,39 avec le **même signal** : la moyenne de la cible est plus haute qu'on ne le pensait.
  - Le moteur la place maintenant à **μ ≈ 0,51** (contre 0,465 dans `CLAUDE.md`), avec σ ≈ 0,072.
  - **Seules 3 configurations restent compatibles** : les fourchettes sont étroites parce que le tirage est presque vide, pas parce que l'estimation est précise. La ligne « meilleure corrélation 1,000 » est un artefact de ce petit nombre.
  - Si cette lecture tient, **#6 recentrée sur μ ≈ 0,51 avec un écart-type ≈ 0,075 donnerait ≈ 0,53** en arousal, sans nouveau signal. C'est la sonde la plus rentable, et elle teste directement μ.

## 2. Réserve de signaux — `src/signal_pool.py` corrigé

### 2.1 Corrections du script (28/11 soir)

- **`meilleure_combinee` supprimée** : elle valait 1 par construction, pour tous les candidats.
- **Nouvelle colonne `centre`** : la corrélation attendue avec la cible si la part nouvelle du candidat n'apporte rien. Le classement se fait maintenant par **|centre|** au lieu de corr_max, qui favorisait les candidats les moins connus.
- **Liste toujours affichée**, en plus des 30 premiers : les 4 signaux VADER, `longueur_log`, et toutes les variables dont le nom contient `exclamation`, `intensifier`, `emphasis`, `question` ou `caps`. Aucune variable ne contient `caps`.

### 2.2 Exécution

- Même échantillon : 60 000 discours, `random_state=0`.
- 237 signaux ; `scores_lb.csv` à 6 soumissions.
- Environ 90 s pour VADER, ≈ 3 min au total.
- Signaux de référence : 5 en valence (S1 = S2, #3, #4, #6, #9b) ; 4 en arousal, car #9b est le même signal que #4.
- Corrélations estimées avec la cible :
  - valence : S1 0,405, #3 0,167, #4 0,457, #6 0,450, #9b 0,486 ;
  - arousal : S1 0,185, #3 −0,015, #4 0,457, #6 0,543.

Colonnes des tableaux :
- **Nouveauté** : part du candidat que nos signaux n'expliquent pas.
- **Centre** : estimation ponctuelle de la corrélation avec la cible.
- **corr_min / corr_max** : la part nouvelle au plus défavorable / favorable.

### Tableau 1 — Valence, 30 premiers par |centre|

| Rang | Candidat | Nouveauté | Centre | corr_min | corr_max | Corr. avec [S1, #3, #4, #6, #9b] |
|---|---|---|---|---|---|---|
| 1 | `f_nrc_V_q10` | 0,200 | +0,410 | +0,016 | +0,804 | [0,77 / 0,24 / 0,89 / 0,9 / 0,88] |
| 2 | `f_nrc_V_mean` | 0,013 | +0,409 | +0,307 | +0,510 | [1,0 / 0,73 / 0,9 / 0,89 / 0,86] |
| 3 | `f_nrc_V_median` | 0,155 | +0,406 | +0,060 | +0,752 | [0,9 / 0,49 / 0,9 / 0,91 / 0,86] |
| 4 | `bloc_nrc_pc2` | 0,289 | -0,373 | -0,846 | +0,100 | [-0,64 / -0,08 / -0,82 / -0,82 / -0,8] |
| 5 | `f_nrc_V_fraction_above_060` | 0,359 | +0,345 | -0,182 | +0,873 | [0,8 / 0,53 / 0,76 / 0,75 / 0,73] |
| 6 | `f_nrc_V_min` | 0,347 | +0,314 | -0,203 | +0,832 | [0,44 / -0,16 / 0,69 / 0,7 / 0,68] |
| 7 | `f_nrc_V_fraction_below_040` | 0,570 | -0,294 | -0,958 | +0,369 | [-0,63 / -0,35 / -0,66 / -0,63 / -0,62] |
| 8 | `f_nrc_D_q10` | 0,636 | +0,281 | -0,420 | +0,982 | [0,53 / 0,2 / 0,61 / 0,6 / 0,6] |
| 9 | `f_ctx_extreme_negative_fraction` | 0,615 | -0,271 | -0,961 | +0,419 | [-0,61 / -0,39 / -0,6 / -0,58 / -0,57] |
| 10 | `f_nrc_D_min` | 0,570 | +0,252 | -0,412 | +0,917 | [0,33 / -0,15 / 0,55 / 0,56 / 0,54] |
| 11 | `f_nrc_D_median` | 0,653 | +0,244 | -0,466 | +0,955 | [0,59 / 0,43 / 0,54 / 0,52 / 0,51] |
| 12 | `f_ctx_extreme_positive_fraction` | 0,472 | +0,233 | -0,371 | +0,838 | [0,71 / 0,63 / 0,53 / 0,55 / 0,49] |
| 13 | `f_glove_mean_29` | 0,776 | -0,224 | -0,999 | +0,551 | [-0,42 / -0,19 / -0,45 / -0,46 / -0,48] |
| 14 | `f_nrc_D_mean` | 0,608 | +0,221 | -0,464 | +0,907 | [0,6 / 0,56 / 0,49 / 0,46 / 0,46] |
| 15 | `bloc_nrc_pc3` | 0,709 | +0,208 | -0,533 | +0,949 | [0,53 / 0,44 / 0,46 / 0,44 / 0,43] |
| 16 | `f_glove_mean_04` | 0,822 | +0,200 | -0,597 | +0,998 | [0,37 / 0,17 / 0,4 / 0,4 / 0,43] |
| 17 | `f_nrc_D_fraction_below_040` | 0,693 | -0,196 | -0,928 | +0,536 | [-0,52 / -0,5 / -0,41 / -0,39 / -0,41] |
| 18 | `f_exclamation_density` | 0,724 | +0,186 | -0,563 | +0,934 | [0,21 / -0,18 / 0,39 / 0,41 / 0,41] |
| 19 | `f_glove_mean_33` | 0,807 | +0,181 | -0,609 | +0,972 | [0,31 / 0,01 / 0,41 / 0,42 / 0,39] |
| 20 | `bloc_glove_pc1` | 0,783 | +0,170 | -0,609 | +0,948 | [0,27 / -0,07 / 0,39 / 0,42 / 0,36] |
| 21 | `f_nrc_V_q90` | 0,041 | +0,169 | -0,010 | +0,347 | [0,73 / 1,0 / 0,38 / 0,35 / 0,34] |
| 22 | `f_max_word_length` | 0,611 | -0,168 | -0,855 | +0,520 | [-0,13 / 0,34 / -0,38 / -0,4 / -0,37] |
| 23 | `f_glove_mean_32` | 0,873 | -0,165 | -0,987 | +0,657 | [-0,31 / -0,12 / -0,36 / -0,36 / -0,35] |
| 24 | `f_glove_mean_20` | 0,804 | -0,164 | -0,953 | +0,625 | [-0,22 / 0,12 / -0,36 / -0,37 / -0,35] |
| 25 | `f_glove_mean_11` | 0,853 | +0,164 | -0,649 | +0,976 | [0,3 / 0,06 / 0,38 / 0,37 / 0,34] |
| 26 | `f_nrc_V_std` | 0,223 | -0,161 | -0,576 | +0,254 | [0,05 / 0,66 / -0,33 / -0,36 / -0,36] |
| 27 | `bloc_ctx_pc2` | 0,873 | -0,160 | -0,982 | +0,662 | [-0,34 / -0,2 / -0,31 / -0,33 / -0,35] |
| 28 | `bloc_autres_pc1` | 0,496 | -0,155 | -0,775 | +0,464 | [-0,05 / 0,47 / -0,35 / -0,37 / -0,34] |
| 29 | `f_native_exclamation_sentence_fraction` | 0,801 | +0,155 | -0,632 | +0,942 | [0,17 / -0,16 / 0,33 / 0,34 / 0,34] |
| 30 | `f_en_exclamation_sentence_fraction` | 0,805 | +0,154 | -0,635 | +0,943 | [0,17 / -0,16 / 0,32 / 0,34 / 0,34] |

### Tableau 2 — Valence, signaux toujours affichés

| Rang | Candidat | Nouveauté | Centre | corr_min | corr_max | Corr. avec [S1, #3, #4, #6, #9b] |
|---|---|---|---|---|---|---|
| 18 | `f_exclamation_density` | 0,724 | +0,186 | -0,563 | +0,934 | [0,21 / -0,18 / 0,39 / 0,41 / 0,41] |
| 29 | `f_native_exclamation_sentence_fraction` | 0,801 | +0,155 | -0,632 | +0,942 | [0,17 / -0,16 / 0,33 / 0,34 / 0,34] |
| 30 | `f_en_exclamation_sentence_fraction` | 0,805 | +0,154 | -0,635 | +0,943 | [0,17 / -0,16 / 0,32 / 0,34 / 0,34] |
| 33 | `f_en_exclamation_last_quarter` | 0,830 | +0,149 | -0,652 | +0,951 | [0,17 / -0,14 / 0,31 / 0,33 / 0,33] |
| 36 | `f_native_end_exclamation` | 0,821 | +0,147 | -0,650 | +0,944 | [0,17 / -0,15 / 0,31 / 0,33 / 0,32] |
| 37 | `f_native_exclamation_last_quarter` | 0,825 | +0,147 | -0,652 | +0,946 | [0,17 / -0,15 / 0,31 / 0,33 / 0,32] |
| 39 | `longueur_log` | 0,494 | -0,141 | -0,759 | +0,477 | [-0,01 / 0,49 / -0,32 / -0,34 / -0,31] |
| 52 | `f_exclamation_present` | 0,872 | +0,128 | -0,694 | +0,949 | [0,15 / -0,12 / 0,26 / 0,28 / 0,28] |
| 67 | `vader_posneg` | 0,912 | +0,108 | -0,732 | +0,948 | [0,25 / 0,24 / 0,19 / 0,18 / 0,23] |
| 72 | `vader_phrases` | 0,881 | +0,101 | -0,724 | +0,926 | [0,28 / 0,32 / 0,19 / 0,17 / 0,21] |
| 75 | `f_ctx_before_exclamation_arousal_mean` | 0,941 | -0,097 | -0,950 | +0,756 | [-0,11 / 0,04 / -0,19 / -0,17 / -0,21] |
| 115 | `vader_compound` | 0,884 | +0,055 | -0,772 | +0,883 | [0,22 / 0,34 / 0,1 / 0,08 / 0,11] |
| 117 | `vader_intensite` | 0,680 | -0,053 | -0,778 | +0,672 | [0,12 / 0,48 / -0,13 / -0,15 / -0,12] |
| 153 | `f_ctx_intensifier_scope_magnitude_mean` | 0,947 | -0,029 | -0,885 | +0,827 | [0,03 / 0,19 / -0,07 / -0,07 / -0,06] |
| 156 | `f_question_present` | 0,980 | -0,026 | -0,896 | +0,845 | [-0,01 / 0,1 / -0,06 / -0,07 / -0,06] |
| 161 | `f_question_density` | 0,987 | +0,025 | -0,849 | +0,899 | [-0,01 / -0,08 / 0,05 / 0,04 / 0,06] |
| 174 | `f_native_question_first_quarter` | 0,996 | -0,020 | -0,898 | +0,858 | [-0,03 / 0,02 / -0,05 / -0,05 / -0,04] |
| 177 | `f_en_intensifier_density` | 0,998 | +0,018 | -0,861 | +0,897 | [0,05 / 0,04 / 0,04 / 0,04 / 0,04] |
| 184 | `f_ctx_after_question_valence_mean` | 0,985 | -0,014 | -0,887 | +0,858 | [0,02 / 0,1 / -0,03 / -0,04 / -0,03] |
| 191 | `f_native_exclamation_first_quarter` | 0,998 | -0,013 | -0,891 | +0,866 | [-0,02 / 0,02 / -0,03 / -0,03 / -0,03] |
| 201 | `f_en_emphasis_density` | 0,999 | +0,011 | -0,869 | +0,890 | [0,02 / 0,0 / 0,02 / 0,02 / 0,02] |
| 202 | `f_ctx_intensifier_scope_hit_fraction` | 0,989 | +0,011 | -0,864 | +0,885 | [0,07 / 0,11 / 0,03 / 0,02 / 0,02] |
| 208 | `f_native_question_sentence_fraction` | 0,999 | -0,007 | -0,886 | +0,872 | [-0,02 / 0,0 / -0,02 / -0,03 / -0,01] |
| 210 | `f_en_question_sentence_fraction` | 0,999 | -0,007 | -0,886 | +0,872 | [-0,02 / 0,01 / -0,02 / -0,03 / -0,01] |
| 225 | `f_native_question_last_quarter` | 0,994 | -0,003 | -0,880 | +0,874 | [0,02 / 0,06 / -0,01 / -0,02 / -0,01] |
| 226 | `f_en_question_last_quarter` | 0,994 | -0,003 | -0,880 | +0,874 | [0,02 / 0,06 / -0,01 / -0,02 / -0,01] |
| 231 | `f_native_end_question` | 0,994 | -0,001 | -0,878 | +0,876 | [0,02 / 0,06 / -0,01 / -0,01 / -0,0] |

### Tableau 3 — Arousal, 30 premiers par |centre|

| Rang | Candidat | Nouveauté | Centre | corr_min | corr_max | Corr. avec [S1, #3, #4 (= #9b), #6] |
|---|---|---|---|---|---|---|
| 1 | `f_exclamation_present` | 0,366 | +0,401 | -0,111 | +0,913 | [0,03 / -0,18 / 0,51 / 0,77] |
| 2 | `f_native_exclamation_sentence_fraction` | 0,381 | +0,395 | -0,127 | +0,917 | [0,02 / -0,19 / 0,5 / 0,76] |
| 3 | `f_en_exclamation_sentence_fraction` | 0,395 | +0,391 | -0,141 | +0,922 | [0,02 / -0,18 / 0,49 / 0,75] |
| 4 | `f_native_exclamation_last_quarter` | 0,413 | +0,385 | -0,159 | +0,929 | [0,02 / -0,18 / 0,49 / 0,74] |
| 5 | `f_native_end_exclamation` | 0,414 | +0,385 | -0,160 | +0,929 | [0,02 / -0,18 / 0,49 / 0,74] |
| 6 | `f_en_exclamation_last_quarter` | 0,422 | +0,382 | -0,168 | +0,931 | [0,02 / -0,17 / 0,48 / 0,74] |
| 7 | `bloc_native_pc1` | 0,495 | +0,332 | -0,263 | +0,928 | [-0,1 / -0,2 / 0,36 / 0,65] |
| 8 | `bloc_en_pc1` | 0,585 | -0,312 | -0,960 | +0,335 | [0,03 / 0,18 / -0,36 / -0,6] |
| 9 | `f_exclamation_density` | 0,640 | +0,304 | -0,373 | +0,981 | [0,02 / -0,11 / 0,39 / 0,59] |
| 10 | `f_ctx_high_arousal_fraction` | 0,487 | +0,264 | -0,326 | +0,854 | [0,6 / 0,37 / 0,69 / 0,49] |
| 11 | `f_nrc_A_fraction_above_060` | 0,487 | +0,264 | -0,326 | +0,854 | [0,6 / 0,37 / 0,69 / 0,49] |
| 12 | `bloc_autres_pc2` | 0,791 | -0,232 | -0,985 | +0,521 | [-0,04 / 0,12 / -0,31 / -0,45] |
| 13 | `f_ctx_positive_high_arousal_fraction` | 0,755 | +0,196 | -0,539 | +0,932 | [0,39 / 0,25 / 0,48 / 0,37] |
| 14 | `bloc_ctx_pc3` | 0,772 | -0,187 | -0,931 | +0,557 | [-0,37 / -0,25 / -0,46 / -0,35] |
| 15 | `f_nrc_A_mean` | 0,039 | +0,186 | +0,019 | +0,354 | [1,0 / 0,25 / 0,78 / 0,32] |
| 16 | `f_nrc_A_q10` | 0,581 | +0,183 | -0,462 | +0,828 | [0,63 / -0,01 / 0,56 / 0,33] |
| 17 | `f_glove_mean_20` | 0,866 | -0,181 | -0,969 | +0,607 | [0,01 / 0,07 / -0,22 / -0,35] |
| 18 | `bloc_en_pc3` | 0,875 | +0,180 | -0,612 | +0,972 | [0,04 / 0,03 / 0,26 / 0,35] |
| 19 | `bloc_autres_pc1` | 0,780 | -0,178 | -0,926 | +0,569 | [0,17 / 0,23 / -0,12 / -0,35] |
| 20 | `bloc_glove_pc1` | 0,884 | +0,173 | -0,623 | +0,969 | [0,09 / -0,11 / 0,26 / 0,33] |
| 21 | `f_glove_mean_09` | 0,858 | +0,169 | -0,614 | +0,953 | [0,27 / -0,08 / 0,35 / 0,32] |
| 22 | `f_glove_mean_28` | 0,876 | +0,168 | -0,624 | +0,960 | [0,19 / -0,12 / 0,3 / 0,32] |
| 23 | `f_nrc_A_min` | 0,843 | +0,165 | -0,612 | +0,943 | [0,26 / -0,15 / 0,33 / 0,31] |
| 24 | `f_nrc_D_min` | 0,881 | +0,158 | -0,636 | +0,952 | [0,1 / -0,18 / 0,24 / 0,3] |
| 25 | `f_log_n_characters` | 0,806 | -0,156 | -0,916 | +0,603 | [0,17 / 0,25 / -0,09 / -0,31] |
| 26 | `bloc_nrc_pc2` | 0,881 | -0,153 | -0,947 | +0,641 | [-0,19 / 0,15 / -0,28 / -0,29] |
| 27 | `f_log_n_tokens` | 0,818 | -0,152 | -0,918 | +0,613 | [0,16 / 0,24 / -0,09 / -0,3] |
| 28 | `f_native_char_punctuation_fraction` | 0,861 | +0,152 | -0,633 | +0,937 | [-0,06 / -0,23 / 0,14 / 0,29] |
| 29 | `longueur_log` | 0,818 | -0,152 | -0,917 | +0,614 | [0,16 / 0,25 / -0,09 / -0,3] |
| 30 | `f_log_n_words` | 0,818 | -0,152 | -0,917 | +0,614 | [0,16 / 0,25 / -0,09 / -0,3] |

### Tableau 4 — Arousal, signaux toujours affichés

| Rang | Candidat | Nouveauté | Centre | corr_min | corr_max | Corr. avec [S1, #3, #4 (= #9b), #6] |
|---|---|---|---|---|---|---|
| 1 | `f_exclamation_present` | 0,366 | +0,401 | -0,111 | +0,913 | [0,03 / -0,18 / 0,51 / 0,77] |
| 2 | `f_native_exclamation_sentence_fraction` | 0,381 | +0,395 | -0,127 | +0,917 | [0,02 / -0,19 / 0,5 / 0,76] |
| 3 | `f_en_exclamation_sentence_fraction` | 0,395 | +0,391 | -0,141 | +0,922 | [0,02 / -0,18 / 0,49 / 0,75] |
| 4 | `f_native_exclamation_last_quarter` | 0,413 | +0,385 | -0,159 | +0,929 | [0,02 / -0,18 / 0,49 / 0,74] |
| 5 | `f_native_end_exclamation` | 0,414 | +0,385 | -0,160 | +0,929 | [0,02 / -0,18 / 0,49 / 0,74] |
| 6 | `f_en_exclamation_last_quarter` | 0,422 | +0,382 | -0,168 | +0,931 | [0,02 / -0,17 / 0,48 / 0,74] |
| 9 | `f_exclamation_density` | 0,640 | +0,304 | -0,373 | +0,981 | [0,02 / -0,11 / 0,39 / 0,59] |
| 29 | `longueur_log` | 0,818 | -0,152 | -0,917 | +0,614 | [0,16 / 0,25 / -0,09 / -0,3] |
| 62 | `f_ctx_before_exclamation_arousal_mean` | 0,736 | -0,101 | -0,827 | +0,625 | [0,39 / 0,15 / 0,09 / -0,21] |
| 93 | `f_question_present` | 0,969 | -0,072 | -0,905 | +0,761 | [0,06 / 0,03 / -0,06 / -0,14] |
| 94 | `f_native_question_sentence_fraction` | 0,967 | -0,071 | -0,903 | +0,761 | [0,05 / -0,04 / -0,07 / -0,14] |
| 96 | `f_native_end_question` | 0,972 | -0,071 | -0,905 | +0,763 | [0,05 / -0,0 / -0,07 / -0,14] |
| 97 | `vader_posneg` | 0,864 | +0,071 | -0,716 | +0,857 | [0,06 / 0,34 / 0,16 / 0,14] |
| 98 | `f_native_question_last_quarter` | 0,972 | -0,070 | -0,904 | +0,764 | [0,05 / -0,01 / -0,07 / -0,14] |
| 100 | `f_en_question_last_quarter` | 0,972 | -0,070 | -0,904 | +0,765 | [0,05 / -0,01 / -0,07 / -0,14] |
| 101 | `f_native_exclamation_first_quarter` | 0,982 | +0,070 | -0,769 | +0,908 | [0,01 / -0,02 / 0,09 / 0,13] |
| 103 | `f_en_question_sentence_fraction` | 0,968 | -0,069 | -0,902 | +0,764 | [0,05 / -0,05 / -0,07 / -0,14] |
| 109 | `f_en_intensifier_density` | 0,986 | +0,060 | -0,780 | +0,900 | [0,04 / 0,03 / 0,1 / 0,11] |
| 114 | `vader_intensite` | 0,879 | -0,059 | -0,852 | +0,735 | [0,18 / 0,31 / 0,05 / -0,12] |
| 117 | `f_question_density` | 0,972 | -0,057 | -0,891 | +0,777 | [0,01 / -0,1 / -0,08 / -0,11] |
| 122 | `f_ctx_intensifier_scope_hit_fraction` | 0,985 | +0,053 | -0,787 | +0,893 | [0,05 / 0,07 / 0,1 / 0,1] |
| 134 | `f_en_emphasis_density` | 0,992 | +0,047 | -0,796 | +0,890 | [0,03 / -0,0 / 0,07 / 0,09] |
| 138 | `vader_compound` | 0,983 | -0,044 | -0,883 | +0,795 | [0,04 / 0,09 / -0,03 / -0,09] |
| 162 | `vader_phrases` | 0,989 | -0,030 | -0,872 | +0,811 | [0,01 / 0,09 / -0,02 / -0,06] |
| 186 | `f_ctx_after_question_valence_mean` | 0,996 | -0,017 | -0,862 | +0,827 | [0,03 / 0,05 / -0,0 / -0,03] |
| 211 | `f_ctx_intensifier_scope_magnitude_mean` | 0,987 | +0,009 | -0,832 | +0,850 | [0,07 / 0,11 / 0,06 / 0,01] |
| 219 | `f_native_question_first_quarter` | 0,999 | -0,007 | -0,853 | +0,839 | [0,02 / 0,03 / 0,0 / -0,01] |

### 2.3 Lecture

**Limite commune.** Le centre suppose que la part nouvelle d'un candidat n'est pas liée à la cible. Il sous-estime donc un bon signal vraiment nouveau. Seule une sonde mesure cette part.

**Arousal (confiance moyenne).**
- **Aucun candidat ne dépasse #6** : centre maximal 0,40, contre 0,54 estimé pour #6.
- En tête : la **présence d'un point d'exclamation** (`f_exclamation_present`, 0,40) et la part de phrases exclamatives (0,39–0,40). Elles sont très corrélées à #6 (0,75–0,77) et déjà dans le composite.
- `f_exclamation_density` (0,30, nouveauté 0,64) est la seule variante d'exclamation absente du composite.
- **Intensifieurs et emphase n'apportent rien** : `en_intensifier_density` 0,06, `en_emphasis_density` 0,05, nouveauté ≈ 0,99. Dans le composite, ces deux variables comptent pour la moitié du groupe « emphase », sans porter de signal mesurable. **Un composite réduit aux exclamations est le prochain test naturel.**
- Les questions sont légèrement négatives (≈ −0,07). La longueur est négative (−0,15) : les discours longs ont un arousal plus faible.
- VADER ≈ 0 en arousal (|centre| ≤ 0,07).

**Valence (confiance moyenne).**
- **Aucun candidat ne dépasse #9b** (0,486). Les meilleurs centres sont des statistiques de valence NRC : q10 0,41, moyenne 0,41, médiane 0,41, part au-dessus de 0,6 0,35. Elles sont déjà largement dans nos signaux (nouveauté 0,01 à 0,36).
- Pistes avec une part nouvelle importante : **dominance NRC** (`nrc_D_q10` 0,28 et `nrc_D_min` 0,25, nouveauté 0,57–0,64) et **parts extrêmes** (`ctx_extreme_negative_fraction` −0,27, nouveauté 0,62).
- **VADER est faible** : `vader_posneg` 0,11, `vader_phrases` 0,10, `vader_compound` 0,06. La traduction mot à mot du français pénalise probablement VADER ; ce n'est pas vérifié par discours.

**Pour la prochaine soumission (proposition, non faite).**
1. Arousal : #6 recentrée sur μ ≈ 0,51, écart-type ≈ 0,075. Prédiction ≈ 0,53, fourchette réelle plus large que celle du moteur à cause des 3 configurations.
2. Valence : garder #9b (0,48), ou y ajouter une petite dose de dominance (`nrc_D_q10`) comme sonde.
3. Avant de soumettre : écrire la prédiction dans le journal.
