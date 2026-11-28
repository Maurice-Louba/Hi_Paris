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
  **20 soumissions par concours** : **9 utilisées en arousal, 10 en valence** (la #10b n'a été notée qu'en arousal ; #12b et #13 qu'en valence).
  Classement intermédiaire sur un sous-ensemble ; final sur un autre.
- **Meilleurs scores de l'équipe : valence 0,52, arousal 0,66 (submission_20_bestmix, prédiction confirmée).**
- **Seul fichier de scores : `scores_lb_maurice.csv`** (depuis la fusion de `origin/maurice`, 28/11 19h ; `scores_lb.csv` n'est plus suivi,
  il garde en local les colonnes ordre / heure / branche / recette des 7 premières). Un score vide (axe non noté) est ignoré par
  `lb_optimize`, `lb_engine`, `shape_test`, `compat_search`, `signal_pool`.
- Gabarit : `$HOME\Downloads\y_test_sample.csv`. Données converties : `data/train.parquet`, `data/test.parquet`.
- Tête du classement : 0,83 (valence) / 0,72 (arousal).

### Soumissions notées (`scores_lb_maurice.csv` ; inventaire : `docs/INVENTAIRE_SOUMISSIONS.md`)
| Ordre | Fichier | Valence | Arousal |
|---|---|---|---|
| 1 | submission_S1_linear (2·NRC−1) | 0,06 | 0,01 |
| 2 | submission_S2_nrc_raw (`nrc_*_mean`) | 0,27 | 0,13 |
| 3 | sub_L_q90V_chunk10A (Maurice : `nrc_V_q90` ; arousal morceaux de 10 mots q90) | 0,04 | −0,01 |
| 4 | submission_4_blendV_emphA (valence : NRC moyenne − 0,3·q90, étirée ; arousal : composite d'emphase) | 0,33 | 0,33 |
| 5 | submission_6_calibrated (Delmat, `calibrate_from_leaderboard.py` : mêmes signaux recalés ; arousal moins lié à NRC) | 0,43 | **0,42** |
| 6 | submission_9b_malikV_emphrecalA (Maurice, `build_submissions.py --which 9b` : valence optimum NRC+q90 + 0,3 × recettes de Malik ; arousal = emphase de la #4 recentrée 0,53 / 0,045) | **0,48** | 0,39 |
| 7 | submission_10b_rhetV_exclA (Maurice, 17h21, `build_submissions.py --which 10b`, **arousal seulement** : mélange optimal NRC/morceaux/emphase + 0,4 × part nouvelle de (densité de « ! » + 0,53 × q10 arousal) ; valence non notée = mélange + 0,3 × rhétorique) | — | **0,62** |
| 8 | submission_12b_domq10V_optA (Maurice, valence seulement : meilleur mélange + dose × dominance `nrc_D_q10`) | 0,47 | — |
| 9 | submission_13_gloveV_optA (Maurice, valence seulement : meilleur mélange + 0,4 × GloVe 04 + 0,38 × 11) | 0,44 | — |
| 10 | submission_18_vaderV_exclA (mesure : mélange + 1,0 × part nouvelle de `vader_chunk` ; + 0,8 × `excl_log`) → r ≈ 0,19 sur les deux | 0,48 | 0,61 |
| 11 | **submission_20_bestmix** (meilleur mélange, ingrédients + `vader_chunk` en V, + `excl_log` en A ; `lb_optimize.py`) | **0,52** | **0,66** |

Le nom « submission_6 » correspond à la 5ᵉ soumission : nommer la prochaine `submission_07_…` ou plus (pas de collision).

### Ce qu'on sait de la cible (`src/lb_engine.py --fine` : grille 0,0005, test exact ; détail `docs/SUITE.md`)
- **Mise à jour 28/11 soir (`src/lb_optimize.py`, 10 scores V / 9 A, ajustements vérifiés, écart max 0,0012 / 0,0018)** :
  V μ 0,488, σ 0,082, meilleur mélange des 6 ingrédients (NRC, q90, Malik, dominance q10, GloVe, vader_chunk) **0,522** ;
  A μ 0,515, σ 0,075, meilleur mélange des 5 ingrédients (NRC, morceaux10, emphase, « ! » de la #10b, excl_log) **0,660**.
  Corr. avec la cible : V Malik 0,48, GloVe 0,44, NRC 0,40, domq10 0,31, vader_chunk 0,24 ; A « ! » 0,62, excl_log 0,59, emphase 0,45.
- Valence (6 scores) : moyenne ≈ 0,4905 (bornes 0,469–0,512), écart-type ≈ 0,082 (0,045–0,119).
  Arousal (7 scores) : moyenne ≈ **0,518** (0,5075–0,5305), écart-type ≈ 0,079 (0,060–0,096), 736 points compatibles
  (la version normale n'en voyait que 2 : fourchettes artificiellement étroites).
  → Toute nouvelle soumission recalée sur ces valeurs donne un score ≈ sa corrélation avec la cible.
- Corrélations estimées avec la cible : NRC ≈ 0,40 (V) / 0,19 (A) ; submission_6 ≈ 0,45 (V) / 0,54 (A) ;
  submission_9b ≈ 0,49 (V) ; submission_10b ≈ 0,62 (A, intervalle 0,61–0,65).
- Recalage et combinaison des fichiers notés épuisés (V ≈ 0,48, A ≈ 0,61–0,62) ; plus de « ! » en arousal : ≤ +0,01.
- Les `nrc_*` fournis = NRC VAD v2.1 (expressions comprises), moyenne des mots reconnus, sur traduction anglaise pour le FR.
- **968 hypothèses éliminées sans soumission** (`src/shape_test.py`) : aucune variable fournie, aucune recette lexicale
  (moyenne / médiane / quantiles NRC par morceaux, GloVe) n'est la cible. Probablement un **modèle** appliqué par morceaux.
- L'arousal suit surtout **l'emphase** (« ! », phrases exclamatives, intensifieurs) bien plus que le lexique.
  `signal_pool.py` (28/11 soir) : le « ! » porte ce signal ; intensifieurs et emphase lexicale n'apportent rien (≈ 0,05).
- Combiner les signaux actuels ne rapporte rien (≈ 0,48 / 0,53 espérés) : il faut des signaux **nouveaux** ;
  aucun candidat de `signal_pool.py` ne dépasse #9b (V) ou #6 (A) en estimation centrale (`docs/SIGNAL_POOL.md`).

### Prochaine étape
- **Deux fichiers de mesure prêts, non envoyés** (recettes, commandes, prédictions : `JOURNAL.md`), base = mélange de la #20 :
  - `submission_22_franceV_intensA.csv` : V + 1,0 × part nouvelle de `france` ; A + 0,8 × part nouvelle de `vader_intensity_chunk` ;
  - `submission_23_negV_questA.csv` : V + 1,0 × part nouvelle de `vader_neg_chunk` ; A + 0,8 × part nouvelle de `quest_log`.
  Prédiction (les deux) : V 0,37 / 0,44 / 0,51 / 0,58 et A 0,52 / 0,58 / 0,64 / 0,70 pour r = 0 / 0,1 / 0,2 / 0,3 ;
  ne battent la #20 que si r > 0,21 (V) / 0,23 (A). Après les scores : ajouter les signaux utiles comme ingrédients, refaire le mélange.
- Signaux (jamais commités) : `submissions/_vader_sat.parquet` (`src/vader_sat.py`), `submissions/_signals_v2.parquet` (`src/signals_v2.py`).
  `interrobang_any` inutilisable (aucun « ?! » / « !? » dans le test).
- Écrire la prédiction avant de soumettre ; ajouter chaque score à `scores_lb_maurice.csv` ; relancer `lb_optimize.py`.
- Ingrédients : les parquet de Maurice (`_recettes_full`, `_excl_cand`, `_batch_signals`…) et `../y_test_zero.csv` sont hors Git et absents
  ici : on prend les fichiers notés (#3, #9b, #13, #4, #10b), même espace (vérifié). Gabarit : `--template $HOME\Downloads\y_test_sample.csv`.
- Autres fichiers de mesure de Maurice non envoyés : #15a–j, #16a–b, #17a–d (base plus ancienne, dose 0,4 : à refaire sur la #20 si besoin).
- `submission_07_valV9b_aro6recal.csv` : score inconnu (envoyée ou non ? à vérifier).

### Outils (`src/`)
`lb_engine.py` (fourchettes de la cible, meilleure combinaison) · `shape_test.py` (une hypothèse peut-elle être la cible
à une transformation près ?) · `compat_search.py` (égalité exacte) · `recipe_library.py` (recettes lexicales par morceaux) ·
`glove_signal.py` · `signal_pool.py` · `make_probe.py` (fabrique une soumission recalée, accepte `fichier.parquet#colonne`) ·
`lexicon_scores.py` · `stretch_submission.py` · `lb_optimize.py` (Maurice : résolution vérifiée, meilleur mélange, dose d'un
nouveau signal, fabrique le fichier) · `make_signals.py` · `vader_sat.py` (VADER par phrase / par morceaux de 400 mots, signaux « ! ») · `signals_v2.py` (France / parlement, VADER pos / neg / intensité
par morceaux, « ? »).

## Tâche 2 (innovation)
Question : « L'émotion monte-t-elle dans les parlements, et est-ce le même phénomène en France, au Royaume-Uni,
aux États-Unis et en Italie ? » (piste 2 + piste 1 + piste 3). Plan : `ARTICLE_PLAN.md` ; notebook `src/task2_themes.ipynb`.
Livrables avant dimanche 29/11 16h : code, article 2 p., livre blanc 1 p., maquette, vidéo ≤ 180 s (2–3 orateurs).
Évaluation du code dimanche 16h : pré-traitement + inférence sur 10 000 lignes, reproductible.

## Équipe et dépôt
Dépôt privé `Maurice-Louba/Hi_Paris` ; Malik travaille sur la branche `corrections-28-11` ; Delmat237 (submissions 4–6) sur `main` ;
Maurice sur `maurice`. Avant publication : retirer de l'historique tous les CSV de soumission et les sorties de `test.ipynb`.
