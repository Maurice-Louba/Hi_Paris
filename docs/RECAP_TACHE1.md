# Récapitulatif Tâche 1 — état au samedi 28/11, 19h45

Document de référence pour toute l'équipe et ses assistants. Détail des recettes et commandes : `JOURNAL.md`. Raisonnement des 18–19 : `docs/STRATEGIE_18_19.md`.

## 1. Cadre
- Prédire `valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean` (échelle [0, 1] en pratique) pour 372 812 discours. **Pas de y_train** : non supervisé. Métrique : CCC de Lin, affichée à 2 décimales.
- Règles : **modèles pré-entraînés interdits** ; NLTK (VADER) et NRC VAD autorisés ; aucun fichier d'une autre équipe.
- Clôture des soumissions : **dimanche 29/11, 16h00**. Évaluation du code : pré-traitement + inférence sur 10 000 lignes, reproductible.
- Sélection finale : les organisateurs ont dit « meilleure soumission » ; **mais la plateforme affiche une case « Use for final score » par soumission, toutes décochées** → règle exacte à lire dans l'info-bulle (i) et à appliquer avant la clôture.
- Compteur : la plateforme affiche « Submissions still available : 20 / 20 » en valence alors que 9 fichiers y sont notés → à clarifier (remise à zéro ?). Par prudence, on raisonne avec 11 restantes en valence et 12 en arousal.

## 2. Toutes nos soumissions notées

| # plateforme | Fichier | Valence | Arousal | Ce que ça testait | Leçon |
|---|---|---|---|---|---|
| 1 | `submission_S1_linear.csv` | 0,06 | 0,01 | NRC moyen ramené sur [−1, 1] | Mauvaise échelle (cible ≈ [0, 1]) |
| 2 | `submission_S0_raw.csv` (= S2) | 0,27 | 0,13 | NRC brut | Échelle confirmée ; NRC seul : corr ≈ 0,40 (V), ≈ 0,19 (A) |
| 3 | `sub_L_q90V_chunk10A.csv` | 0,04 | −0,01 | Recette exacte devinée (q90, morceaux de 10 mots) | Recettes « NRC par morceaux » réfutées |
| 4 | `submission_4_blendV_emphA.csv` | 0,33 | 0,33 | Mélange NRC + emphase (Delmat) | L'arousal suit l'emphase (« ! ») |
| 5 | `submission_6_calibrated.csv` | 0,43 | 0,42 | Mélange recalé sur l'échelle estimée | Le recalage (μ, σ) compte beaucoup |
| 6 | `submission_9_malikV_n6A.csv` (V) / `submission_9b_malikV_emphrecalA.csv` (A) | **0,48** | 0,39 | + part nouvelle des recettes de Malik (V) ; emphase recentrée trop bas (A) | Recettes de Malik utiles en V ; recentrage A faux. Valence de 9 et 9b **identique** (vérifié) |
| 7 (A) | `submission_10b_rhetV_exclA.csv` | — | **0,62** | + « densité de ! + 0,53 × q10 arousal » | Corr ≈ 0,57 : principal levier arousal |
| 7 (V) | `submission_12b_domq10V_optA.csv` | 0,47 | — | + dominance q10 | r ≈ 0 : inutile |
| 8 (V) | `submission_13_gloveV_optA.csv` | 0,44 | — | + GloVe (04 + 0,38 × 11) | r ≈ 0 : GloVe abandonné |
| 9 (V) / 8 (A) | `submission_18_vaderV_exclA.csv` | 0,48 | 0,61 | + VADER par morceaux (dose 1,0) ; + log(1 + nb de « ! ») (dose 0,8) | **r ≈ 0,19 sur les deux axes** : premiers signaux vraiment nouveaux |

Meilleurs scores : **valence 0,48** (#9 / #9b et #18), **arousal 0,62** (#10b).

## 3. Ce qu'on sait de la cible (résolution vérifiée, `src/lb_optimize.py`)
- Valence : μ ≈ 0,489, σ ≈ 0,082 ; plafond des anciens ingrédients ≈ 0,485.
- Arousal : μ ≈ 0,516, σ ≈ 0,076 ; plafond des anciens ingrédients ≈ 0,63.
- Hypothèse de travail renforcée par la 18 : cible produite par un **modèle de sentiment appliqué par morceaux** (réagit à la présence d'un élément plus qu'à sa densité, suit une logique à règles de type VADER). Confiance ≈ 65 %.
- Formule de gain : un signal dont la part nouvelle a une corrélation r avec la cible porte le meilleur score à √(score² + r²) à dose idéale.

## 4. Pistes écartées (ne pas y revenir)
Recettes NRC exactes (moyenne, quantiles, médianes par morceaux : 968 hypothèses), GloVe (signal direct et modèle Ridge), dominance q10, variables fournies prises une à une. Lot 15–17 de Maurice (22 signaux) : non soumis, gain attendu faible ; 17b et 17d gardés en réserve.

## 5. Signaux actifs et leur valeur mesurée

| Axe | Signal | Source | r de la part nouvelle |
|---|---|---|---|
| V | NRC, q90, recettes Malik, dominance, GloVe | ingrédients du mélange | plafond 0,485 |
| V | `vader_chunk` (VADER NLTK, morceaux de 400 mots) | `src/vader_sat.py` | **≈ 0,19** |
| A | NRC, morceaux10, emphase, « ! » + q10 | ingrédients du mélange | plafond 0,63 |
| A | `excl_log` = log(1 + nombre de « ! ») | `src/vader_sat.py` | **≈ 0,19** |

## 6. Suite, dans l'ordre
1. **Fichier 20 — meilleur mélange recalculé** avec `vader_chunk` (V) et `excl_log` (A) comme ingrédients. Attendu ≈ **0,52 (V) / 0,66 (A)**. Nouveau record probable, à soumettre dès qu'il est vérifié.
2. **Fichier 19 — supervision distante** (`src/distant_supervision.py`, en cours) : TF-IDF + régression logistique entraînés à partir de zéro sur les discours les plus nets du train (étiquettes VADER + NRC ; « ! » + arousal NRC). Attendu : +0,03 à +0,08 en valence. La 18 rend cette piste plus probable (VADER est lié à la cible).
3. **Variantes à tester ensuite** (une par fichier, doses fortes) :
   - V : `vader_phrases` en plus de `vader_chunk` ; VADER sur l'anglais seul (le français, traduit mot à mot, est probablement bruité : corr. avec NRC 0,22) ; remerciements et formules positives en **présence** (rhétorique de 17d en forme saturée).
   - A : autres formes de présence (« ?! », « !! », interpellations), `excl_any` / `excl_sent` en plus de `excl_log`.
4. **Fichier final combiné** : tous les signaux mesurés, chacun à sa dose idéale. Garder 2 soumissions par axe pour lui.
5. **Reproductibilité (priorité dimanche matin)** : une seule commande qui part de `data/` + lexique et produit le fichier final ; test sur 10 000 lignes chronométré.
6. **Tâche 2** à répartir dans l'équipe (article, livre blanc, maquette, vidéo ≤ 180 s).

## 7. Règles de lecture des prochains scores
- 20 : V ≥ 0,51 et A ≥ 0,65 → mélange confirmé, base de toutes les suites. En dessous de 0,49 / 0,63 → revoir l'ajustement avant toute autre soumission.
- 19 : V ≥ 0,55 → la supervision distante est le levier principal, on la développe (morceaux, langues, seuils). V < 0,47 → elle n'apporte rien au-delà de VADER.

## 8. Organisation
- Une seule personne soumet un fichier donné, et note le score dans `scores_lb_maurice.csv` + `JOURNAL.md`.
- Tout passe par `corrections-28-11`. Jamais de `git add -A`, jamais de parquet, de lexique ni de `Untitled*.ipynb` commités. Fichiers de soumission à retirer de l'historique avant publication.
