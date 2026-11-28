# CLAUDE.md — contexte du projet (Team 5, Hi!ckathon #7 Hi! PARIS, 27–30/11/2026)

Lis ce fichier en entier avant toute action. Il résume le travail fait dans une autre session (Malik + Claude, claude.ai)
jusqu'au 28/11 16h15. Le fil complet est dans `JOURNAL.md` (sections 9 à 14 surtout).

## Règles absolues
- **Ne jamais lire** `data/`, les fichiers `*.parquet`, `submissions/`, les CSV des organisateurs, `Untitled*.ipynb`
  (données confidentielles, art. 7 bis et 13 du règlement ; règle d'équipe : aucune donnée envoyée à un LLM).
  Pour analyser des données : écrire un script, Malik l'exécute, on ne lit que des statistiques agrégées.
- Jamais de modèle pré-entraîné (art. 7), pas d'AutoML, pas d'outil payant. NLTK autorisé. Lexique NRC VAD autorisé
  (licence non commerciale : jamais commité ; il est dans `..\Hi!ckathon-Challenge\lexiques\`).
- Ne jamais utiliser de fichiers de soumission d'autres équipes (certains circulent sur Discord).
- Aucun `git push`, aucune soumission sans accord explicite de Malik. Pas de `git add -A` (nommer chaque fichier ;
  les CSV de soumission se forcent avec `git add -f`). Tout commit met à jour `JOURNAL.md`.
- Répondre en français, de façon directe, sans flatterie ; donner un niveau de confiance ; commandes PowerShell une par une.
- Windows/PowerShell : la redirection `>` écrit en UTF-16 (fichiers illisibles) → utiliser `| Out-File -Encoding utf8`
  ou `git checkout <ref> -- <fichier>`.

## Tâche 1 (classement) — où on en est
- Prédire `valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean` (dans [0, 1]) pour 372 812 discours du test.
  **Pas de y_train** (non supervisé). Métrique : CCC de Lin, 2 décimales. Deux concours (valence, arousal),
  **20 soumissions par concours**, 6 utilisées dans chacun. Classement intermédiaire sur un sous-ensemble ; final sur un autre.
- **Meilleurs scores de l'équipe : valence 0,48 (submission_9b), arousal 0,42 (submission_6).**
- Gabarit : `$HOME\Downloads\y_test_sample.csv`. Données converties : `data/train.parquet`, `data/test.parquet`.
- Tête du classement : 0,83 (valence) / 0,72 (arousal).

### Soumissions notées (`scores_lb.csv` : colonnes ordre, heure, branche, recette ; inventaire : `docs/INVENTAIRE_SOUMISSIONS.md`)
| Ordre | Fichier | Valence | Arousal |
|---|---|---|---|
| 1 | submission_S1_linear (2·NRC−1) | 0,06 | 0,01 |
| 2 | submission_S2_nrc_raw (`nrc_*_mean`) | 0,27 | 0,13 |
| 3 | sub_L_q90V_chunk10A (Maurice : `nrc_V_q90` ; arousal morceaux de 10 mots q90) | 0,04 | −0,01 |
| 4 | submission_4_blendV_emphA (valence : NRC moyenne − 0,3·q90, étirée ; arousal : composite d'emphase) | 0,33 | 0,33 |
| 5 | submission_6_calibrated (Delmat, `calibrate_from_leaderboard.py` : mêmes signaux recalés ; arousal moins lié à NRC) | 0,43 | **0,42** |
| 6 | submission_9b_malikV_emphrecalA (Maurice, `build_submissions.py --which 9b` : valence optimum NRC+q90 + 0,3 × recettes de Malik ; arousal = emphase de la #4 recentrée 0,53 / 0,045) | **0,48** | 0,39 |

Le nom « submission_6 » correspond à la 5ᵉ soumission : nommer la prochaine `submission_07_…` ou plus (pas de collision).

### Ce qu'on sait de la cible (outil `src/lb_engine.py`)
- Valence : moyenne ≈ 0,488 (0,478–0,500), écart-type ≈ 0,08 (0,06–0,10).
  Arousal (6 scores) : moyenne ≈ **0,51** (avant : 0,465 ; la #9b, même signal que la #4 recentré plus haut, passe de 0,33 à 0,39),
  écart-type ≈ 0,072 — **fragile : 3 configurations compatibles seulement**.
  → Toute nouvelle soumission recalée sur ces valeurs donne un score ≈ sa corrélation avec la cible.
- Corrélations estimées avec la cible : NRC ≈ 0,40 (V) / 0,18 (A) ; submission_6 ≈ 0,45 (V) / 0,53 (A) ; submission_9b ≈ 0,49 (V).
- Les `nrc_*` fournis = NRC VAD v2.1 (expressions comprises), moyenne des mots reconnus, sur traduction anglaise pour le FR.
- **968 hypothèses éliminées sans soumission** (`src/shape_test.py`) : aucune variable fournie, aucune recette lexicale
  (moyenne / médiane / quantiles NRC par morceaux, GloVe) n'est la cible. Probablement un **modèle** appliqué par morceaux.
- L'arousal suit surtout **l'emphase** (« ! », phrases exclamatives, intensifieurs) bien plus que le lexique.
  `signal_pool.py` (28/11 soir) : le « ! » porte ce signal ; intensifieurs et emphase lexicale n'apportent rien (≈ 0,05).
- Combiner les signaux actuels ne rapporte rien (≈ 0,48 / 0,53 espérés) : il faut des signaux **nouveaux** ;
  aucun candidat de `signal_pool.py` ne dépasse #9b (V) ou #6 (A) en estimation centrale (`docs/SIGNAL_POOL.md`).

### Prochaine étape
1. Arousal : #6 recentrée sur μ ≈ 0,51, écart-type ≈ 0,075 (`make_probe.py`) → ≈ 0,53 prévu ; teste aussi μ.
2. Valence : garder #9b, ou sonder une dose de dominance (`nrc_D_q10`) ; composite d'arousal réduit aux exclamations.
3. Écrire la prédiction avant de soumettre ; ajouter chaque score à `scores_lb.csv` ; relancer `lb_engine.py --plan`.
4. Code de la #9b (`build_submissions.py`, `solve_target.py`) : sur `maurice` seulement, dépend de fichiers hors Git.

### Outils (`src/`)
`lb_engine.py` (fourchettes de la cible, meilleure combinaison) · `shape_test.py` (une hypothèse peut-elle être la cible
à une transformation près ?) · `compat_search.py` (égalité exacte) · `recipe_library.py` (recettes lexicales par morceaux) ·
`glove_signal.py` · `signal_pool.py` · `make_probe.py` (fabrique une soumission recalée, accepte `fichier.parquet#colonne`) ·
`lexicon_scores.py` · `stretch_submission.py`.

## Tâche 2 (innovation)
Question : « L'émotion monte-t-elle dans les parlements, et est-ce le même phénomène en France, au Royaume-Uni,
aux États-Unis et en Italie ? » (piste 2 + piste 1 + piste 3). Plan : `ARTICLE_PLAN.md` ; notebook `src/task2_themes.ipynb`.
Livrables avant dimanche 29/11 16h : code, article 2 p., livre blanc 1 p., maquette, vidéo ≤ 180 s (2–3 orateurs).
Évaluation du code dimanche 16h : pré-traitement + inférence sur 10 000 lignes, reproductible.

## Équipe et dépôt
Dépôt privé `Maurice-Louba/Hi_Paris` ; Malik travaille sur la branche `corrections-28-11` ; Delmat237 (submissions 4–6) sur `main` ;
Maurice sur `maurice`. Avant publication : retirer de l'historique tous les CSV de soumission et les sorties de `test.ipynb`.
