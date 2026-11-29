# Stratégie des soumissions 18 et 19 — raisonnement à vérifier (28/11, 19h30)

Document écrit pour que chaque membre de l'équipe (et son assistant) puisse **vérifier et contester** le raisonnement avant la suite. Recette exacte, commandes et prédictions chiffrées de la 18 : `JOURNAL.md`, ligne « Candidat `submission_18_vaderV_exclA.csv` ».

## 1. Contraintes qui fixent la stratégie
- **Modèles pré-entraînés interdits** (confirmé). NLTK (donc VADER) et NRC VAD autorisés. Aucun fichier d'une autre équipe.
- **Le classement final retient notre meilleure soumission** parmi tous nos essais (confirmé par les organisateurs). Conséquence : un fichier qui score mal ne coûte qu'une soumission du quota, jamais du classement. Les fichiers de mesure à forte dose sont donc rentables.
- Quota : 20 par concours. Utilisées avant la 18 : valence 8 (S1, S2, #3, #4, #6, #9b, #12b, #13), arousal 7 (S1, S2, #3, #4, #6, #9b, #10b). Garder 2 par axe pour le fichier final combiné.

## 2. Où on en est (8 scores en valence, 7 en arousal, ajustement vérifié par `src/lb_optimize.py`)
- Meilleurs scores : valence 0,48 (#9b), arousal 0,62 (#10b).
- Plafond des mélanges actuels : ≈ 0,485 (V) et ≈ 0,63 (A). **Recalage et combinaisons des signaux existants sont épuisés** : seul un signal nouveau peut faire monter.
- Formule de gain : un signal dont la part nouvelle (non expliquée par le mélange) a une corrélation r avec la cible porte le meilleur score à √(score² + r²) avec la dose idéale.

## 3. Pourquoi pas 17a–17d d'abord
Les 22 signaux du lot 15–17 sont surtout des variables fournies ou des variantes NRC. Estimation a priori de r : 0 à 0,15 chacun → environ +0,02 par axe pour 4 soumissions par axe. Mauvais rapport. 17b et 17d restent en réserve (meilleurs candidats du lot : rhétorique en valence, ponctuation répétée en arousal).

## 4. Hypothèse de travail sur la cible
Le nom `*_chunks_weighted_mean` et la vitesse à laquelle d'autres équipes ont atteint 0,7–0,83 suggèrent une cible produite par un **modèle de type transformeur appliqué par morceaux** (≤ 512 jetons), moyenné en pondérant par la longueur. Deux conséquences testables sans modèle pré-entraîné :
1. **Saturation** : un tel modèle réagit à la *présence* d'un « ! » ou d'une formule positive, pas à leur densité. → signaux `excl_any`, `excl_log`, `excl_sent`, `excl_chunk` (`src/vader_sat.py`).
2. **Logique de sentiment à règles** (négation, intensité, ponctuation) plus proche d'un modèle de sentiment que la moyenne NRC. → VADER de NLTK, jamais mesuré au classement jusqu'ici (le « VADER faible » de `docs/SIGNAL_POOL.md` venait d'un intervalle −0,77 / +0,88 : non informatif). Signaux `vader_phrases`, `vader_chunk` (morceaux de 400 mots, pondérés).
Confiance dans l'hypothèse « transformeur par morceaux » : moyenne (~60 %). Ce qui la ferait tomber : 18 en valence < 0,40 **et** arousal < 0,55.

## 5. Soumission 18 (`submissions/submission_18_vaderV_exclA.csv`) — fichier de MESURE
- Valence : meilleur mélange (NRC, q90, Malik, dominance q10, GloVe) + **dose 1,0** × part nouvelle de `vader_chunk` (87 % de sa variance est nouvelle), recalé μ 0,489 / σ 0,082.
- Arousal : meilleur mélange (NRC, morceaux10, emphase, « ! ») + **dose 0,8** × part nouvelle de `excl_log` (32 % nouvelle), recalé μ 0,516 / σ 0,076.
- Vérifications faites (indépendamment de Claude Code) : 372 812 lignes, ids identiques et dans l'ordre de nos autres soumissions, aucune valeur manquante, valeurs dans [0, 1] ; corr. avec #9b = 0,70 et avec #10b = 0,77, conformes aux valeurs théoriques des doses 1,0 et 0,8 (0,71 et 0,78).
- Prédiction écrite avant soumission (r = corrélation de la part nouvelle avec la cible) :

| r | 0 | 0,1 | 0,2 | 0,3 | 0,5 |
|---|---|---|---|---|---|
| Valence (18) | 0,34 | 0,41 | 0,48 | 0,55 | 0,70 |
| Arousal (18) | 0,49 | 0,55 | 0,62 | 0,68 | 0,80 |
| Valence, fichier suivant à dose idéale | 0,485 | 0,495 | 0,525 | 0,57 | 0,70 |

- **Règle de lecture** : V ≥ 0,55 → VADER est un levier fort, on le pousse (variantes, dose idéale) ; A ≥ 0,66 → forme saturée des « ! » confirmée ; V < 0,40 → VADER abandonné. Dans tous les cas, ajouter le score à `scores_lb_maurice.csv` et relancer `lb_optimize.py` : r est alors connu à ±0,01.

## 6. Soumission 19 (en préparation) — supervision distante, sans modèle pré-entraîné
Méthode publiée (Rheault et al. 2016) : sur le **train**, on garde les 15 % de discours les plus positifs et les 15 % les plus négatifs selon VADER + NRC (par langue, ≥ 30 mots), puis on entraîne **à partir de zéro** TF-IDF (mots + bigrammes) + régression logistique. Le modèle apprend des milliers de tournures absentes des lexiques. Application au test par morceaux de 400 mots, moyenne pondérée, comme la cible. Même chose en arousal (étiquettes : « ! » + arousal NRC). Script : `src/distant_supervision.py` (fit / predict `--nrows` / check).
Attendu : +0,03 à +0,08 en valence (≈ 70 % de chances d'un gain ≥ 0,03 ; ≈ 35 % d'atteindre 0,57–0,62). Plus probable si la 18 montre que VADER est lié à la cible.

## 7. Points à vérifier par l'équipe
1. Les ingrédients de la 18 ont été pris dans les fichiers notés (#3, #9b, #13, #4, #10b) au lieu des parquet de Maurice absents sur cette machine : même espace (la dose 0,400 des #17 est retrouvée), mais à recontrôler sur la machine de Maurice avec ses parquet.
2. VADER est appliqué au français après traduction mot à mot (table NRC v1) : corr. de `vader_chunk` avec `nrc_V_mean` = 0,22 seulement. À regarder par parlement après le score.
3. **Une seule personne soumet un fichier donné** (la 18 est soumise par Malik).
4. Reproductibilité pour dimanche 16h : la chaîne doit partir de `data/` + lexique, sans fichier intermédiaire hors Git.
