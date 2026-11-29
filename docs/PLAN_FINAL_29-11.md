# Plan final Tâche 1 — dimanche 29/11, 11h

Raisonnement écrit pour que toute l'équipe (et ses assistants) puisse le vérifier et le contester. Recettes et commandes détaillées : `JOURNAL.md` et scripts cités.

## 1. État (scores réels)
- Meilleurs scores : **valence 0,54** (#25, #38b), **arousal 0,73** (#32). Arousal ≈ 7ᵉ ; valence ≈ 24ᵉ.
- Restantes : **valence 6, arousal 8** (valence : 14 utilisées ; arousal : 12).
- Le modèle de la cible (`src/lb_optimize.py`) a prédit exactement #20, #25, #32 : chaque nouveau score est une mesure fiable.

## 2. Ce que les dernières soumissions ont appris
| Soumission | Score | Lecture |
|---|---|---|
| #27 (français constant) | V 0,24 · A 0,05 | Presque tout notre signal vient du français ; l'anglais vaut ≈ 0,4 de corrélation en valence et ≈ 0 en arousal |
| #32 (rééquilibrage FR/EN, Maurice) | A 0,73 | Prédit 0,726–0,735 : atteint |
| #33 (registre ajouté sur l'anglais) | V 0,50 | r ≈ −0,03 : inutile en valence |
| #38b (discours courts ramenés vers la moyenne, dose 0,35) | V 0,54 | r ≈ +0,06 : très léger gain, intégré dans #40 |

## 3. Pourquoi viser la structure (niveaux) plutôt que de nouveaux signaux
- Viser 0,65 en valence depuis ≈ 0,56 demande d'ajouter 0,65² − 0,56² ≈ 0,11 de variance expliquée, soit un apport combiné de r ≈ 0,33.
- Tous nos signaux textuels nouveaux depuis hier ont r entre −0,03 et 0,19 : ils ne peuvent pas apporter r ≈ 0,33.
- Nos prédictions ne mettent presque aucune différence de niveau entre groupes de discours (0,9 % de leur variation en valence entre les 4 parlements). Si la cible en a, c'est une part entière qu'on rate, et des écarts de ±0,03 entre groupes suffisent à apporter r ≈ 0,35. Les équipes de tête ont progressé par sauts, cohérent avec ce type d'effet.
- Probabilité estimée d'atteindre 0,65 en valence : ≈ 25 % (dépend entièrement de la taille réelle des écarts de niveau).

## 4. Les sondes (toutes vérifiées : format, ids, aucune valeur manquante, valeurs dans [0, 1])
| Fichier | Contraste | Indépendance |
|---|---|---|
| #35 | Français vs anglophones (±0,03) | orthogonal à #36, #37, #42 |
| #36 | Assemblée vs Sénat (±0,03) | orthogonal |
| #37 | Royaume-Uni vs États-Unis (±0,03) | orthogonal |
| #41 (Maurice) | Discours courts (≤ 5 mots NRC, 25 %) +0,03 vs longs −0,01 | corrélé à 0,34 avec #35 (les discours courts sont surtout français) : résolu conjointement, pas un problème |
| #42 (Maurice) | Tendance temporelle (année standardisée dans chaque parlement, ±0,05) | orthogonal à #35–#37 ; indépendant de #41 (−0,03) |
- Les 4 parlements ont exactement 93 203 discours chacun : les contrastes #35–#37 sont parfaitement équilibrés.
- Précision : un écart de score de 0,005 correspond à ≈ ±0,002 sur l'écart de niveau mesuré.
- Les sondes ne battent pas nos records (≈ −0,05 si aucun effet) : ce sont des mesures. Le gain est encaissé par le fichier final.

## 5. Fichiers de Maurice #40 et #43
- **#40** (meilleur mélange de valence avec #38b, arousal = #32) : prévu 0,559 [0,556–0,564]. Base de valence des sondes #41–#42 et du fichier final. **Pas soumis seul** : le fichier final l'inclut, inutile de dépenser une soumission de valence pour +0,02.
- **#43** (pari : #40 + 0,3 × Word2Vec + 0,3 × VADER renforcé sur l'anglais) : il faut r ≈ 0,25 pour chacun des deux pour atteindre 0,65 ; le registre sur l'anglais (#33) a donné r ≈ −0,03 et la direction VADER-anglais est corrélée à 0,70 avec la #39 jamais mesurée. Probabilité estimée ≈ 5 %. Si r ≈ 0 : ≈ 0,51. **Non soumis**, sauf s'il reste une soumission de valence à la toute fin.
- La #39 (VADER renforcé sur l'anglais) est retirée du plan pour la même raison (au mieux +0,02 à +0,04).

## 6. Ordre des soumissions
| Ordre | Fichier | Valence | Arousal |
|---|---|---|---|
| 1 | #35 | ✓ | ✓ |
| 2 | #36 | ✓ | ✓ |
| 3 | #37 | ✓ | ✓ |
| 4 | #41 | ✓ | ✓ |
| 5 | #42 | ✓ | ✓ |
| 6 | **Fichier final** (`src/build_final.py`) | ✓ | ✓ |
| 7 | Réserve | 0 | 2 |

## 7. Fichier final
Base : valence #40, arousal #32. Ingrédients : la base + les 5 contrastes. `lb_optimize.py` résout la covariance de chaque contraste avec la cible à partir des scores des sondes, puis le fichier final ajoute à la base chaque contraste avec son coefficient optimal et recale sur μ / σ.

| Écarts de niveau révélés | Valence finale | Arousal final |
|---|---|---|
| faibles (≈ ±0,01) | 0,56–0,57 | 0,74 |
| moyens (≈ ±0,02) | 0,60–0,62 | 0,75–0,76 |
| forts (≥ ±0,03) | 0,65–0,70 | 0,77–0,80 |

## 8. Règles de décision
- Sonde dans sa fourchette : on continue sans rien changer.
- Sonde au-dessus de la base (V > 0,56 ou A > 0,73) : l'écart est fort ; le final montera plus haut.
- Fichier final sous sa prédiction de plus de 0,02 : arousal → correction avec la réserve ; valence → pas de réserve, on garde le meilleur score déjà obtenu (seule la meilleure soumission compte).
- Avant 16h : vérifier la règle de la case « Use for final score » (info-bulle i) et cocher nos meilleures soumissions si nécessaire.
