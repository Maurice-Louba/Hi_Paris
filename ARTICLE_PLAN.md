# Plan de l'article (2 p.) et du livre blanc (1 p.) — Team 5

> Question retenue (piste 2 comme fil conducteur, piste 1 comme résultat principal, piste 3 en appui) :
> **« L'émotion monte-t-elle dans les parlements, et est-ce le même phénomène en France, au Royaume-Uni, aux États-Unis et en Italie ? »**
>
> **Structure imposée par les organisateurs** : article = sections **I, III, IV** (2 pages maximum) ; livre blanc = section **II** (1 page maximum). Dépasser = disqualification. Le plan ci-dessous suit exactement cette numérotation.
>
> Les passages entre crochets `[…]` sont à remplir avec les résultats des notebooks.
> Sources : `JOURNAL.md` (méthode, constats, corrections), `task1_pipeline.ipynb` (scores), `task2_themes.ipynb` section 10 (régressions, robustesse).

---

## A. Article scientifique — 2 pages (sections I, III, IV)

**Titre provisoire** : *Parliaments in the Age of Anger? Comparing the rise of emotionality across four democracies*
(en français : *Des parlements de plus en plus émotionnels ? Une comparaison entre quatre démocraties*)

### I. Overview (≈ 0,4 p.)
Points obligatoires : problème, solution, **présentation de l'équipe**.
- **Problème** : la part du registre émotionnel augmente dans le débat public. À l'Assemblée nationale, elle passe de 27 % à 40 % des discours entre 2007 et la législature 2022 (exposé d'ouverture, Y. Algan). Est-ce général, concentré sur certains thèmes, propre à la France ?
- **Solution** (3 contributions) :
  1. un modèle de prédiction de la valence et de l'arousal des discours, entraîné sans modèle pré-entraîné ;
  2. une mesure de la hausse de l'émotion **propre à chaque thème**, au-delà de l'évolution générale de chaque parlement, avec intervalles de confiance ;
  3. une comparaison entre parlements qui neutralise les biais de langue et de transcription.
- **Équipe** (5 personnes, rôles) : [P1 modèle, P2 texte, P3 analyse, P4 analyse et site, P5 écrit et coordination — noms à compléter]. Une phrase sur l'organisation (branches Git, journal de bord partagé).

### III. Scientific approach (≈ 0,7 p.)
Points obligatoires : fondements techniques (prétraitement, modèle) ; **frugalité, robustesse, équité**.
- **Données** : 869 896 discours d'entraînement, 217 474 par parlement (Assemblée, Sénat, Communes, Congrès, 1988–2026) ; 372 812 discours de test ; 438 394 discours italiens pour la comparaison. 214 variables fournies (longueur, ponctuation, lexique NRC, GloVe, rhétorique). Cibles : `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean` [définition exacte à confirmer].
- **Prétraitement** : Parquet en float32 (mémoire divisée par 2), année, mois, parlement ; fonction de prétraitement unique partagée entre entraînement et inférence.
- **Modèle (tâche 1)** : texte → TF-IDF par hachage + Ridge (prédiction hors pli) → empilé sous LightGBM avec les 214 variables ; un modèle par cible ; réentraînement final sur tout l'échantillon.
  Justifier : données tabulaires + texte, CPU seulement, modèles pré-entraînés et AutoML interdits.
- **Validation** : 5 plis, **textes identiques regroupés dans le même pli** (≈ 11 % de doublons : « Très bien ! », « Favorable. »), scores par parlement.
- **Thèmes** : dictionnaire des organisateurs (10 thèmes, FR / EN / IT), mots entiers, règle pour les termes polysémiques ; précision vérifiée à la main sur 150 exemples [x %].
- **Hausse « au-delà du thème »** : dans chaque parlement, régression de l'émotion standardisée sur effets fixes année + longueur + thème + thème × tendance ; erreurs-types groupées par jour de séance ; Sénat à partir de 2003.
- **Frugalité** : CPU uniquement (Colab gratuit, 2 cœurs), aucun GPU ; TF-IDF par hachage sans vocabulaire en mémoire ; mode rapide sur 150 000 discours pour itérer ; [temps total d'entraînement : x min].
- **Robustesse** : validation groupée ; trois spécifications (tous discours, discours thématiques, discours ≥ 50 mots) ; on ne retient que les résultats stables entre spécifications.
- **Équité** : scores du modèle **par parlement** [écart max : x] ; comparaisons sur des mesures standardisées dans chaque parlement, jamais sur des niveaux bruts ; aucun résultat par personne (règlement, art. 7 bis).

### IV. Results and Future Potential (≈ 0,9 p.)
Points obligatoires : réponse à la question ; preuves chiffrées et **au moins une visualisation** ; interprétation **sous contrôles** ; **ce qui reste sans réponse**.
- **Tableau 1** — Score de prédiction : RMSE / R² global et par parlement [+ rang au leaderboard].
- **Figure 1 (principale)** — Hausse propre à chaque thème, par parlement, avec IC 95 % (`forest_trend_arousal_v2.png`).
- **Résultats clés** (une phrase chacun, chiffrée) : [R1] [R2] [R3] — uniquement les couples « robustes » de la section 10.2 du notebook.
- **Interprétation sous contrôles** : ce qui change entre la v1 (écarts bruts) et la v2 (longueur, effets fixes année, discours longs) ; ce qui disparaît venait de la composition des discours ou du vocabulaire des thèmes.
- **Limites** :
  - langue : NRC et GloVe sont calculés sur une traduction anglaise (`text_en`) pour la France et l'Italie ;
  - transcription : conventions différentes (`!`, applaudissements notés surtout à l'Assemblée), rupture au Sénat en 2002 ;
  - recouvrement thème / lexique : les mots qui repèrent un thème ont eux-mêmes un score émotionnel ;
  - repérage par mots-clés : faux négatifs (liste fermée), faux positifs (énumérations) ;
  - tendances = corrélations avec le temps, pas des causes ; périodes couvertes différentes selon les parlements ;
  - Italie sans cible officielle : mesurée par le proxy NRC [ou par le modèle de la tâche 1, à préciser].
- **Ce qui reste sans réponse / suite** : lien avec des événements datés (crises, élections), données allemandes (pas de colonne DE dans le dictionnaire), validation humaine des cibles.

**Références** : Algan (exposé d'ouverture, 2026) ; Russell (1980), circumplex model of affect ; Mohammad (2018), NRC VAD Lexicon ; Ke et al. (2017), LightGBM ; Lundberg & Lee (2017), SHAP.

---

## B. Livre blanc — 1 page (section II : Societal impact & Use case)

Points obligatoires, dans l'ordre :
1. **Problème et enjeu** (3 lignes) : la montée de l'émotion dans les débats ; pourquoi elle compte (polarisation, confiance, présidentielle 2027).
2. **Résultats clés** (3 puces chiffrées) : [ce qui monte, où, de combien ; ce qui ne monte pas].
3. **Valeur pour la société** (3 lignes) : ce que ces résultats apprennent sur le débat parlementaire et l'émotionnalité politique.
4. **Cas d'usage concret** : qui (parlements, médias, chercheurs, citoyens), pour quoi faire, comment → lien vers la maquette.
   - parlements : tableau de bord public de l'émotionnalité des débats, par thème ;
   - médias et chercheurs : comparer les pays avec des mesures standardisées, pas des niveaux bruts ;
   - citoyens : [à définir avec P4 selon la maquette].
5. **Message clé** (1 phrase) : la conclusion la plus solide, appuyée sur une preuve.
6. Ce que l'outil ne fait pas (2 lignes) : il ne juge pas les personnes et ne mesure pas la vérité des propos.

---

## C. Pitch vidéo — trame (2 min 30 à 3 min ; pitch en direct : 180 secondes, pas une de plus)

Consignes : **2 à 3 orateurs maximum**, une seule prise sans montage, orateurs visibles, chronomètre visible, arrêt visé à 2 min 55.

| Temps | Contenu | Support |
|---|---|---|
| 0:00–0:20 | Accroche : 27 % → 40 % des discours de l'Assemblée au registre émotionnel | 1 slide |
| 0:20–0:45 | La question : est-ce général ? concentré sur des thèmes ? propre à la France ? | — |
| 0:45–1:40 | Ce qu'on a trouvé : 2 ou 3 résultats robustes, 1 graphique chacun | Maquette |
| 1:40–2:15 | Démonstration de l'outil | Maquette |
| 2:15–2:45 | Ce qui rend le résultat fiable (validation, contrôles, biais traités) et utilité concrète | — |
| 2:45–2:55 | Phrase de fin | — |

Le fil de la méthode (de la donnée brute au résultat robuste) est dans `JOURNAL.md`, section 8.

---

## Répartition
| Partie | Responsable | Échéance |
|---|---|---|
| I (problème, solution, équipe) | P5 | samedi 20h (brouillon) |
| III (méthode, frugalité, robustesse, équité) | P1 + P2, relu par P5 | samedi 20h |
| IV (résultats, figures, limites) | P3 + P1 | samedi 20h |
| II — livre blanc | P5 + P4 | dimanche 12h |
| Trame du pitch, puis tournage | P5, tous | dimanche 11h–12h30 |
