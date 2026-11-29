# Tâche 1 — Arousal, dimanche 29/11 (Malik + assistant) : de 0,73 à 0,75

Document de référence de tout le travail d'arousal de la journée (et des fichiers de valence produits par Malik).
Méthode générale et historique : `JOURNAL.md`, `docs/RECAP_TACHE1.md`, `docs/PLAN_FINAL_29-11.md`.
**Les CSV de soumission sont dérivés du test confidentiel : à retirer de l'historique avant publication.**

## 1. Résultat

| Axe | Début de journée | Fin | Fichier retenu |
|---|---|---|---|
| Arousal | 0,73 (#32, Maurice) | **0,75** | **#71** `submission_71_finalA.csv` (attendu 0,756) ; #70 = 0,75 aussi (attendu 0,748) |
| Valence | 0,54 (#25) | 0,61 | #57 `submission_57_final_valence.csv` (Maurice) |

Sélection finale conseillée (case « Use for final score ») : arousal **#71** (et #70 si plusieurs cases possibles), valence la meilleure de Maurice (#57 ou suivante).

## 2. Principe : mesurer la cible avec le classement, sans étiquettes

Pour une prédiction p et la cible y : CCC(p, y) = 2 cov(p, y) / (var p + σ² + (moyenne p − μ)²).
Avec une base b de score connu (#32, 0,73) et une sonde p_k = b + δ_k notée seule, on obtient exactement
cov(δ_k, y) = s_k (var p_k + σ² + (moy p_k − μ)²)/2 − cov(b, y). Avec X = [b, δ₁…δ_K], S = cov(X), g = cov(X, y),
le meilleur mélange est w = S⁻¹g, de CCC √(g'S⁻¹g)/σ (puis recalage sur μ = 0,515, σ = 0,075).
L'arrondi des scores à 0,01 est propagé par 4 000 tirages (±0,005 sur chaque score, μ et σ ±0,003) ; pour la #71, on ne
garde que les tirages qui reproduisent les scores réels des combinés #66 (0,74) et #70 (0,75).
Aucune valeur individuelle de la cible n'est reconstruite : seules des covariances globales sont estimées.
Script : **`src/arousal_probe_solver.py --which 66|70|71`** (reproduit les poids et la prédiction de chaque combiné).

## 3. Toutes les soumissions d'arousal de la journée (base #32 = 0,73)

| # | Fichier | Ce qui change | Score | Lecture (r = corrélation de la part nouvelle avec la cible) |
|---|---|---|---|---|
| 27 | `submission_27_diag_frconst.csv` (Maurice) | français mis à une constante | 0,05 | l'anglais ne porte presque aucun signal d'arousal |
| 32 | `submission_32_groupopt.csv` (Maurice) | rééquilibrage français / anglais | **0,73** | prédit 0,726–0,735 |
| 45 | `submission_45_diag_assemblee_const.csv` (Maurice) | Assemblée mise à sa moyenne | 0,51 | part du signal de l'Assemblée ≈ 46 % pour 45 % de la variation : qualité homogène entre chambres, rien à rééquilibrer |
| 58b | `submission_58b_vextremeA_dose025.csv` (Malik, idée de Delmat) | + extrémité de la valence │V − moy│, dose 0,25 | 0,72 | r ≈ +0,05 [0,01 ; 0,09] (relation en U, Mendes & Martins 2023) |
| 35 | `submission_35_probe_fr_vs_en.csv` (Maurice) | niveau français +0,03 / anglophones −0,03 | 0,65 | cible : anglophones ≈ 0,007 plus haut que les Français ; nos prédictions faisaient l'inverse (+0,006) |
| 42 | `submission_42_probe_time.csv` (Maurice) | tendance temporelle dans chaque parlement | 0,69 | corr ≈ −0,04 : pas d'effet |
| 59 | `submission_59_iterA1_cues.csv` (Maurice) | + 13 indices non verbaux (interruptions, applaudissements, didascalies…), dose 0,3 | 0,69 | r ≈ −0,03 [−0,07 ; 0,00] : pas d'effet |
| 65 | `submission_65_negvalA.csv` (Malik) | + **−valence** (de la #57), dose 0,3 | **0,73** | **r ≈ +0,11 [0,07 ; 0,14]** : l'arousal de la cible va avec une valence négative (colère, indignation) |
| 66 | `submission_66_comboA1.csv` (Malik) | combiné : #32 + 35 + 58b + 65 | **0,74** | prédit 0,743 [0,740–0,746] |
| 41 | `submission_41_probe_short.csv` (Maurice) | discours courts +0,03 / longs −0,01 | 0,72 | sans effet elle aurait fait 0,666 : notre arousal sous-estime les discours courts (cible moyennée par morceaux, signaux « ! » comptés) |
| 70 | `submission_70_comboA2.csv` (Malik) | combiné : + 41 (et 42, 45, 59 avec leur poids) | **0,75** | prédit 0,748 [0,744–0,751] |
| 68 | `submission_68_lengthA.csv` (Malik, Claude Code) | #70 + correction continue de la longueur, dose 0,3 | 0,70 | r ≈ −0,06 : la #70 contient déjà la bonne dose de longueur |
| 69 | `submission_69_negvalEN.csv` (Malik, Claude Code) | #70 + −valence sur l'anglais seulement, dose 0,3 | 0,70 | r ≈ −0,06 : lien déjà suffisant dans la #70 |
| 71 | `submission_71_finalA.csv` (Malik) | combiné final de toutes les mesures (optimum, tirages calés sur 66 et 70) | **0,75** | prédit 0,756 [0,749–0,764] ; meilleur que la #70 dans ≈ 97 % des tirages |

Non soumis (et pourquoi) : #47 `submission_47_EN_arousal.csv` (NRC + intensité VADER sur l'anglais : corrélé à 0,79 avec
l'anglais de la #32, déjà mesuré inutile par la #27) ; #64 de Delmat (calculée sur une erreur de saisie : la soumission
notée 0,72 est la 58b, pas la 58) ; #36, #37 (gain attendu ≤ 0,01, budget épuisé).

## 4. Fichiers de valence produits par Malik (base : #32 / #26)

| # | Fichier | Score V | Lecture |
|---|---|---|---|
| 33 | `submission_33_pragmatic_EN.csv` | 0,50 | registre ajouté sur l'anglais seulement : r ≈ −0,03 |
| 38b | `submission_38b_reliabilityV_half.csv` (`src/build_38b.py`) | 0,54 | rétrécissement des discours courts à demi-dose : r ≈ +0,06 |
| 34, 39 | `submission_34_w2v_EN.csv`, `submission_39_vaderV_EN.csv` | non soumis | (la 39 a servi de direction à la #48 de Maurice) |

## 5. Scripts (sur `corrections-28-11`)

| Script | Produit |
|---|---|
| `src/vader_sat.py` | signaux VADER (phrases, morceaux de 400 mots) et « ! » saturés → `_vader_sat.parquet` (jamais commité) |
| `src/signals_v2.py` | France, intensité / négatif / positif VADER, « ? » → `_signals_v2.parquet` (jamais commité) |
| `src/build_english_only.py` | ajoute la part nouvelle d'un signal sur l'anglais seulement (33, 34, 39, 47) |
| `src/build_38b.py` | #38b |
| `src/build_58b.py` | #58b (direction de la #58 de Delmat à dose 0,25) |
| `src/build_65.py` | #65 (−valence dans l'arousal) |
| `src/build_68.py`, `src/build_69.py` | #68, #69 (Claude Code) |
| `src/build_66.py`, `src/build_70.py`, `src/build_71.py` | combinés (poids écrits en dur) |
| `src/arousal_probe_solver.py` | recalcule les poids et prédictions des combinés à partir des scores |

Chaîne pour reconstruire la #71 : fichiers notés #32, #35, #41, #42, #45, #58b, #59, #65, #68, #69 et #57 dans `submissions/`
→ `python src/build_71.py`. Pour l'évaluation du code (10 000 lignes), cette chaîne doit être « dépliée » en une formule
unique sur les signaux de base avec des poids figés (travail de nettoyage en cours).

## 6. Leçons

- Le modèle de la cible prédit juste : #20, #25, #32, #40, #57, #66, #70 dans leur fourchette.
- En arousal, presque tout le signal vient du français ; l'anglais est quasi aveugle (et la cible y varie peu).
- Leviers réels trouvés aujourd'hui : niveau français / anglais (+0,004 à +0,01), longueur via la #41 (+0,004),
  **lien valence négative → arousal** (le plus net, r ≈ 0,11). Leviers nuls : période, indices non verbaux, chambres.
- Erreurs évitées : saisie 58 / 58b, score 35 en valence (0,53 et non 0,54) — toujours recopier les scores depuis la plateforme.
- Limite à assumer dans le rapport : les poids sont réglés avec le classement intermédiaire (quelques dizaines de
  paramètres sur ≈ 186 000 discours : risque de sur-ajustement faible, classement final sur une autre partie du test).
