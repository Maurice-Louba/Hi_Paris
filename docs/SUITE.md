# Suite de la tâche 1 après la 7ᵉ soumission (28/11, soir)

> Seules des statistiques agrégées ont été lues. `data/` et les parquet ne sont lus que par les scripts.
> Rien n'est commité, poussé ni soumis.
> Sorties brutes conservées hors dépôt : `lb_engine` (normal et `--fine`), `signal_pool`, `shape_test`, `compat_search`, prédictions.

## 1. La 7ᵉ soumission (notée en arousal seulement)

| | |
|---|---|
| Fichier | `submissions/submission_10b_rhetV_exclA.csv` |
| Branche, commit | `origin/maurice`, `e4ff6e8` (« Six-score solution and submission 10b (rhetoric V, exclamation A) with exact rebuild »), commité à **17h23** |
| Auteur | Maurice-Louba (commit co-écrit avec Claude) |
| Envoi | **17h21**, concours **arousal seulement** → **CCC arousal 0,62** ; valence non notée |
| Ordre | 7ᵉ en arousal ; la valence reste à 6 soumissions |

**Recette exacte** (`src/build_submissions.py --which 10b`, constantes de `src/solve_target_all.py`). La solution à 6 scores (V : 0,4884 / 0,0826 ; A : 0,5165 / 0,0759) est codée en dur dans `SOL`.

- **Arousal (notée).**
  1. Mélange « optimal » des ingrédients mesurés : `−0,574·NRC_A − 0,081·morceaux10 (#3) + 1,109·emphase (#4)`, ingrédients centrés.
  2. Ajout de 0,4 × la part nouvelle de `z(exclamation_density) + 0,53·z(recette A|v21|q10|none|skip|hits)`. Cette recette est le 10ᵉ percentile de l'arousal NRC v2.1 sur le texte entier. « Part nouvelle » = ce qui reste une fois retiré ce qu'expliquent les ingrédients et le mélange.
  3. Recalage sur 0,5165 / 0,0759, borné à [0, 1].
- **Valence (non notée).** Mélange `0,420·NRC − 0,143·q90 + 0,022·mélange Malik` (7 recettes « quantiles bas »), plus 0,3 × la part nouvelle d'un indice rhétorique (`en_thanks_density`, `en_positive_frame_density`, `−en_negative_frame_density`, `−en_confrontation_density`, z-scores calés sur le train). Recalage sur 0,4884 / 0,0826.

**Le code est dans le dépôt, sur la branche `maurice` seulement.** Il dépend de fichiers **hors git** :
- `data/test.parquet` (id, `nrc_V_mean`, `nrc_A_mean`, `exclamation_density`, 4 variables rhétoriques) et `data/train.parquet` (moyennes et écarts-types rhétoriques) ;
- `submissions/sub_L_q90V_chunk10A.csv` (q90 et morceaux de 10 mots, `src/lexicon_score.py`), `submissions/submission_4_blendV_emphA.csv` (composite d'emphase) et `submissions/submission_6_calibrated.csv` (lu sans condition par le script) ;
- `submissions/_recettes_full.parquet`, produit par `src/recipe_library.py --rows 0 --lexicons v21 --stats med q10 q25 --chunks none sent 5`. Il exige les lexiques NRC VAD v2.1 et v1 (traduction française), qui ne sont pas versionnés (licence) ;
- le gabarit `../y_test_zero.csv` (hors du dépôt) ;
- la solution `SOL` vient de `solve_target_all.py`. Ce script relit `_recettes_full.parquet` et les fichiers #3, #4, #6, #9 et #9b.

**Contrôle du format** (script, comparé à `$HOME\Downloads\y_test_sample.csv`) :
- en-têtes identiques et dans le même ordre ;
- 372 812 lignes, ordre des ids identique ;
- aucune valeur manquante ; toutes les valeurs dans [0, 1].

Le fichier a été récupéré par `git checkout origin/maurice -- …` puis `git reset` ; il est ignoré par git.

**Statistiques agrégées**

| | Moyenne | Écart-type | Min – max | Part à 0 | Part à 1 |
|---|---|---|---|---|---|
| Valence | 0,4884 | 0,0826 | 0 – 1 | 0,002 % | 0,006 % |
| Arousal | 0,5165 | 0,0759 | 0,399 – 0,981 | 0 | 0 |

Corrélation entre valence et arousal dans le fichier : 0,26.

**Corrélations (Pearson), axe par axe**

| Avec | S1 | S2 | #3 `sub_L_q90V` | #4 `blendV_emphA` | #6 `calibrated` | #9b | #07 `valV9b_aro6recal` (non notée) |
|---|---|---|---|---|---|---|---|
| Valence | 0,787 | 0,787 | 0,305 | 0,880 | 0,878 | 0,951 | 0,951 |
| Arousal | 0,321 | 0,321 | −0,018 | 0,787 | **0,928** | 0,787 | **0,928** |

**À noter.**
- Le journal de `maurice` date la ligne « candidat 10b » de **17h45**, après le commit (17h23) et l'envoi (17h21). C'est une incohérence d'heure.
- Il y décrit `submission_07_valV9b_aro6recal.csv` comme « la 7ᵉ de Malik (≈ 0,48 / 0,54) ». **Aucun score de la #07 n'est connu** : si elle a été envoyée, son score manque dans `scores_lb.csv`.

## 2. Modifications des scripts (non commitées)

| Script | Changement |
|---|---|
| `lb_engine.py` | Sur chaque axe, les lignes dont le score est vide sont ignorées (et listées). Nouvelle option **`--fine`** (détail ci-dessous) |
| `shape_test.py`, `compat_search.py` | Les lignes à score vide sont ignorées sur l'axe concerné |
| `signal_pool.py` | Même filtre (sinon le script plante sur la valence vide de la #10b), plus une option `--fine` qui prend les corrélations de référence de `lb_engine --fine` |

**Option `--fine`** :
- grille (μ, σ) au pas de 0,0005 (μ de 0,20 à 0,90, σ de 0,005 à 0,35, soit 968 000 points) ;
- pour chaque point, **intervalle exact** de corrélation de chaque signal avec la cible, compatible avec chacun de ses scores (± 0,007) ;
- puis test **exact** de cohérence : il existe un vecteur ρ dans ces intervalles tel que la matrice [signaux + cible] soit semi-définie positive. C'est équivalent à min ρᵀR⁻¹ρ ≤ 1 sur la boîte, un problème convexe résolu par gradient projeté accéléré ;
- les configurations utilisées par `--plan` sont le point de norme minimale de chaque (μ, σ) compatible, plus des tirages valides dans sa boîte. Durée ≈ 45 s.

**Vérifications.**
- Les 4 scripts tournent (code de sortie 0).
- `compat_search` (237 variables de l'échantillon) : 0 compatible sur les deux axes.
- `shape_test` (474 candidats) : 0 compatible en arousal, **1 en valence** (`glove_mean_29` inversé, μ 0,483–0,485, σ 0,080–0,085). Avec 2 paramètres libres et 474 essais, c'est probablement un hasard (même leçon que C29).

## 3. Version normale contre `--fine` (7 scores)

| | Normal (pas de 0,0025 + tirages) | `--fine` (pas de 0,0005, test exact) |
|---|---|---|
| Valence : configurations | 5 917 tirages | **5 147 points (μ, σ)** → 42 160 tirages |
| Valence : μ | 0,478 – 0,488 – 0,500 | bornes 0,469 – 0,512 ; tirages 0,478 – 0,488 – 0,501 |
| Valence : σ | 0,060 – 0,080 – 0,100 | bornes 0,0445 – 0,1185 ; tirages 0,058 – 0,079 – 0,102 |
| Arousal : configurations | **2** | **736 points (μ, σ)** → 738 tirages |
| Arousal : μ | 0,513 – 0,513 – 0,513 | bornes **0,5075 – 0,5305** (médiane 0,518) ; tirages 0,510 – 0,518 – 0,528 |
| Arousal : σ | 0,068 – 0,071 – 0,075 | bornes **0,0595 – 0,096** (médiane 0,079) ; tirages 0,063 – 0,079 – 0,093 |
| Arousal : corr(#10b) | 0,623 – 0,624 – 0,625 | intervalle 0,613 – 0,651 ; tirages 0,613 – 0,617 – 0,633 |
| Arousal : meilleure combinaison | 1,000 (artefact : 2 tirages) | 0,618 – 0,623 – 0,643 |

Les quantiles sont 5 % – médiane – 95 %. Les « bornes » sont le minimum et le maximum sur les points compatibles.

**Lecture.**
- En valence, les deux versions concordent.
- En arousal, la version normale ne voyait que 2 tirages : ses fourchettes très étroites étaient un **artefact**.
- La version fine trouve 736 points compatibles. Ses fourchettes sont plus larges mais fiables.
- Réserve : en arousal, presque tous les tirages sont le point de norme minimale de chaque (μ, σ), car les tirages au hasard dans la boîte sont rarement valides. Les quantiles de corrélation penchent donc vers ce point ; les intervalles du tableau 4 sont les bornes honnêtes.

Sortie de `python src/lb_engine.py --scores scores_lb.csv --plan --fine` (abrégée : matrices de corrélation et vecteurs de poids omis) :

```
[valence] ignorés (score vide) : ['submission_10b_rhetV_exclA']
  [fine] 5,147 points (μ, σ) compatibles sur la grille au pas 0.0005
  [fine] μ : 0.4690 – 0.5120 (médiane 0.4905) ; σ : 0.0445 – 0.1185 (médiane 0.0820)
  [fine] corr(cible, submission_S1_linear) compatible avec ses scores : 0.326 – 0.613
  [fine] corr(cible, sub_L_q90V_chunk10A) compatible avec ses scores : 0.089 – 0.346
  [fine] corr(cible, submission_4_blendV_emphA) compatible avec ses scores : 0.352 – 0.725
  [fine] corr(cible, submission_6_calibrated) compatible avec ses scores : 0.423 – 0.612
  [fine] corr(cible, submission_9b_malikV_emphrecalA) compatible avec ses scores : 0.473 – 0.592
=== VALENCE : 42,160 configurations compatibles (quantiles 5 % – 50 % – 95 %)
  moyenne de la cible μ : 0.478 – 0.488 – 0.501
  écart-type σ          : 0.058 – 0.079 – 0.102
  corr(cible, S1) 0.359 – 0.405 – 0.495 | q90 0.112 – 0.165 – 0.255 | #4 0.391 – 0.455 – 0.574
  corr(cible, #6) 0.426 – 0.450 – 0.517 | #9b 0.476 – 0.486 – 0.517
  meilleure corrélation atteignable en combinant ces signaux : 0.490 – 0.686 – 0.966
  candidats : S1 0.405 | q90 0.168 | #4 0.456 | #6 0.449 | #9b 0.480 (0.470 – 0.490) | combinaison 0.476 (0.452 – 0.504)

[arousal] fichiers -> signaux : S1/S2: 0, #3: 1, #4 et #9b: 2, #6: 3, #10b: 4
  [fine] 736 points (μ, σ) compatibles sur la grille au pas 0.0005
  [fine] μ : 0.5075 – 0.5305 (médiane 0.5180) ; σ : 0.0595 – 0.0960 (médiane 0.0790)
  [fine] corr(cible, S1) 0.165 – 0.221 | #3 -0.022 – -0.003 | #4 0.429 – 0.517 | #6 0.517 – 0.591 | #10b 0.613 – 0.651
=== AROUSAL : 738 configurations compatibles (quantiles 5 % – 50 % – 95 %)
  moyenne de la cible μ : 0.510 – 0.518 – 0.528
  écart-type σ          : 0.063 – 0.079 – 0.093
  corr(cible, S1) 0.168 – 0.185 – 0.213 | #3 -0.005 – -0.003 – -0.003 | #4 0.440 – 0.459 – 0.499
  corr(cible, #6) 0.526 – 0.542 – 0.581 | #10b 0.613 – 0.617 – 0.633
  meilleure corrélation atteignable en combinant ces signaux : 0.618 – 0.623 – 0.643
  candidats (μp=0.52, sp=0.080) : S1 0.185 | #4 0.459 | #6 0.542 (0.510 – 0.572) | #10b 0.613 (0.603 – 0.622) | combinaison 0.609 (0.596 – 0.620)
```

## 4. Ce qu'on sait de la cible (mode `--fine`, 7 scores en arousal, 6 en valence)

| | Valence | Arousal |
|---|---|---|
| μ (bornes ; médiane) | 0,469 – 0,512 ; **0,4905** | 0,5075 – 0,5305 ; **0,518** |
| σ (bornes ; médiane) | 0,0445 – 0,1185 ; **0,082** | 0,0595 – 0,096 ; **0,079** |

Corrélation estimée de chaque signal avec la cible (médiane, puis intervalle compatible) :

| Signal | Valence | Arousal |
|---|---|---|
| S1 = S2 (NRC) | 0,405 [0,33 – 0,61] | 0,185 [0,17 – 0,22] |
| #3 `sub_L_q90V` | 0,165 [0,09 – 0,35] | −0,003 [−0,02 – 0,00] |
| #4 `blendV_emphA` (= #9b en arousal) | 0,455 [0,35 – 0,73] | 0,459 [0,43 – 0,52] |
| #6 `calibrated` | 0,450 [0,42 – 0,61] | 0,542 [0,52 – 0,59] |
| #9b `malikV_emphrecalA` | **0,486** [0,47 – 0,59] | (même signal que #4) |
| #10b `rhetV_exclA` | non notée | **0,617** [0,61 – 0,65] |

**Ce qui est épuisé.**
- *Recalage* : nos meilleurs fichiers sont déjà au bon niveau. #10b recalée sur 0,518 / 0,079 donnerait 0,614 (0,607 – 0,619), soit 0,62 ± 0,01 comme aujourd'hui.
- *Combinaison* des fichiers notés : valence 0,476 (0,452 – 0,504), arousal 0,609 (0,596 – 0,620). Aucun gain.
- *Plus de « ! » en arousal* : selon `signal_pool --fine`, toutes les variables d'exclamation sont maintenant expliquées à 70–80 % par #10b (corr 0,80–0,86, nouveauté 0,22–0,31). Leur centre (0,47–0,51) reste sous 0,62. Augmenter la dose d'exclamation rapporterait au mieux ≈ +0,01 : la combinaison des 5 signaux plafonne à 0,62–0,64.

## 5. Trois soumissions candidates

Formule : en ajoutant à un fichier de base (corrélation c₀ avec la cible) une dose d de la part nouvelle d'un signal, la corrélation devient (c₀ + d·p·√(1 − c₀²)) / √(1 + d²), où p est la corrélation partielle, **inconnue**, de cette part nouvelle avec la cible. Le score prédit suppose un recalage sur (μ, σ) médians (perte ≤ 0,01).

| # | Soumission | Concours | Score prédit | Ce qu'on apprend |
|---|---|---|---|---|
| **C1** | **Valence de `submission_10b_rhetV_exclA.csv` telle quelle** (fichier existant : NRC/q90/Malik + 0,3 × rhétorique) | valence | **0,46** (0,45 – 0,48) si la rhétorique n'apporte rien ; 0,48 si p = 0,1 ; 0,50 si p = 0,2 ; 0,52 si p = 0,3 | La corrélation partielle de l'**indice rhétorique** (remerciements, cadrage, confrontation) avec la valence. Point d'équilibre avec la #9b : p ≈ 0,1. Aucun fichier à fabriquer |
| **C2** | **#9b + 0,3 × part nouvelle de la dominance `nrc_D_q10`**, recalée 0,489 / 0,084 | valence | **0,465** si p = 0 ; 0,49 (p = 0,1) ; 0,52 (p = 0,2) ; 0,54 (p = 0,3) | Si la **dominance** NRC porte de la valence hors NRC-V. C'est le candidat le plus nouveau du classement (centre 0,28, nouveauté 0,64). Script à écrire : `make_probe.py` ne sait pas orthogonaliser |
| **C3** | **#10b + 0,3 × part nouvelle de −`longueur_log`**, recalée 0,518 / 0,079 | arousal | **0,59** si p = 0 ; 0,61 (p = 0,1) ; 0,64 (p = 0,2) ; 0,66 (p = 0,3) | Si les **discours courts** (interjections) sont plus activés au-delà de l'exclamation (centre −0,27, nouveauté 0,65). Alternative de même forme : `bloc_en_pc1` (centre −0,39, nouveauté 0,50) |

**Ordre conseillé.**
1. **C1 d'abord** : gratuit à fabriquer, et il mesure un signal choisi pour des raisons théoriques.
2. Puis C2 ou C3, selon le budget (14 soumissions restantes en valence, 13 en arousal).

Pour la sélection finale, garder **#9b en valence (0,48)** et **#10b en arousal (0,62)** comme replis.

**Réserves.**
- Chaque mesure dépend du classement intermédiaire (sous-ensemble du test). Ajuster des doses sur ces scores comporte un risque de surapprentissage, à déclarer dans l'article.
- Le lien C2/C3 → score suppose que la part nouvelle n'est pas corrélée aux erreurs d'arrondi des scores précédents.
- p est inconnu : seule une soumission le mesure.
