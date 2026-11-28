# Plan de l'article (2 p.) et du livre blanc (1 p.) — Team 5

> Question retenue (piste 2 + piste 1, piste 3 en appui) :
> **« L'émotion monte-t-elle dans les parlements, et est-ce le même phénomène en France, au Royaume-Uni, aux États-Unis et en Italie ? »**
>
> Les passages entre crochets `[…]` sont à remplir avec les résultats des notebooks.
> Sources : `JOURNAL.md` (méthode, constats, limites), `task1_pipeline.ipynb` (scores), `task2_themes.ipynb` (thèmes, tendances).

---

## A. Article scientifique — 2 pages

**Titre provisoire** : *Parliaments in the Age of Anger? Comparing the rise of emotionality across four democracies*
(ou en français : *Des parlements de plus en plus émotionnels ? Une comparaison entre quatre démocraties*)

### 1. Introduction (≈ 0,25 p.)
- Contexte : la part du registre émotionnel augmente dans le débat public (exposé d'ouverture de Y. Algan : 27 % → 40 % des discours de l'Assemblée au registre émotionnel entre 2007 et 2022).
- Question : cette hausse est-elle générale ou concentrée sur certains thèmes ? Se retrouve-t-elle dans tous les parlements ?
- Contributions (3 puces) :
  1. un modèle de prédiction de la valence et de l'arousal des discours, entraîné sans modèle pré-entraîné ;
  2. une mesure de la hausse de l'émotion **propre à chaque thème**, corrigée de l'évolution générale de chaque parlement ;
  3. une comparaison entre 4 à 5 parlements qui tient compte des biais de langue et de transcription.

### 2. Données (≈ 0,25 p.)
- 869 896 discours d'entraînement, équilibrés entre Assemblée nationale, Sénat, Chambre des communes et Congrès américain (1988–2026) ; 372 812 discours de test ; discours italiens pour la comparaison.
- 214 variables fournies : longueur, ponctuation, lexique émotionnel NRC, GloVe, marqueurs rhétoriques.
- Cibles : `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean` [définition exacte à demander aux organisateurs].
- Figure 1 possible : nombre de discours par année et par parlement (périodes couvertes différentes, constat 2).

### 3. Méthode (≈ 0,5 p.)
- **Tâche 1 — prédiction** : LightGBM, un modèle par cible ; validation croisée en 5 plis stratifiée par parlement (le test est un tirage aléatoire, constat 1) ; variables de date et de parlement ; [features texte TF-IDF + SVD si elles apportent un gain].
  Justifier : données tabulaires, CPU seulement, modèles pré-entraînés et AutoML interdits.
- **Repérage des thèmes** : dictionnaire des organisateurs (10 thèmes, FR / EN / IT), mots entiers, règle pour les termes polysémiques ; précision vérifiée à la main [x %].
- **Émotion « au-delà du thème »** : pente annuelle de l'émotion des discours d'un thème moins la pente de l'ensemble du parlement.
- **Comparaison entre parlements** : émotion standardisée à l'intérieur de chaque parlement, pour neutraliser l'effet de la langue (constat 3).
- **Explicabilité** (piste 3) : valeurs SHAP par parlement → quelles variables rendent un discours émotionnel dans chaque chambre.

### 4. Résultats (≈ 0,5 p.)
- **Tableau 1** — Score de prédiction : RMSE / R² global et par parlement [+ rang au leaderboard].
- **Figure 2** — Carte de chaleur : émotion par thème × parlement (`heatmap_z_arousal_theme_source.png`).
- **Tableau 2** — Les thèmes dont l'émotion monte le plus vite, au-delà de la tendance du parlement (`theme_trends.csv`).
- **Figure 3** — SHAP : les 10 variables les plus influentes, comparées entre parlements.
- 3 messages clés, une phrase chacun [à écrire après les résultats].

### 5. Limites et biais (≈ 0,25 p.) — déjà largement documentés dans le journal
- Langue : lexique NRC d'origine anglaise, traduit → les niveaux bruts ne se comparent pas entre langues (constat 3).
- Transcription : conventions différentes (`!`, applaudissements notés surtout à l'Assemblée, constat 5) ; rupture au Sénat en 2002 (constat 4).
- Repérage des thèmes : liste fermée de termes (faux négatifs), énumérations (faux positifs), traductions de fréquence inégale.
- Tendances : corrélations avec le temps, pas des causes ; périodes couvertes différentes selon les parlements.
- Éthique (règlement art. 7 bis) : résultats agrégés uniquement, aucune intention attribuée à un parlementaire nommé.

### 6. Conclusion (≈ 3 lignes)
- Réponse à la question, ce que cela implique, une piste de suite.

**Références** : Algan et al. (exposé d'ouverture) ; Mohammad (2018), NRC VAD Lexicon ; Ke et al. (2017), LightGBM ; Lundberg & Lee (2017), SHAP.

---

## B. Livre blanc — 1 page (pour décideurs, sans jargon)

1. **Le constat** (3 lignes) : l'émotion monte dans [tel parlement / sur tels thèmes] ; chiffre clé.
2. **Pourquoi c'est important** (3 lignes) : polarisation, confiance dans les institutions, débat public.
3. **Ce que nous avons construit** (3 lignes) : un outil qui mesure l'émotion des débats, thème par thème, et qui permet de comparer les pays → lien vers la maquette.
4. **3 recommandations** :
   - pour les **parlements** : un tableau de bord public de l'émotionnalité des débats, par thème ;
   - pour les **médias et chercheurs** : comparer les pays avec des mesures standardisées, pas des niveaux bruts ;
   - pour les **citoyens** : [idée à définir avec P4 selon la maquette].
5. **Ce que l'outil ne fait pas** (2 lignes) : il ne juge pas les personnes et ne mesure pas la vérité des propos.

---

## C. Pitch vidéo (2 min 30 – 3 min) — trame

| Temps | Contenu | Support |
|---|---|---|
| 0:00–0:20 | Accroche : un chiffre fort sur la montée de l'émotion | 1 slide |
| 0:20–0:50 | La question et pourquoi elle compte | — |
| 0:50–1:40 | Ce qu'on a trouvé : 2 ou 3 résultats, 1 graphique chacun | Maquette |
| 1:40–2:20 | Démonstration de l'outil | Maquette |
| 2:20–2:50 | Limites (honnêteté) et utilité concrète | — |
| 2:50–3:00 | Phrase de fin | — |

Rappels : enregistrement **sans montage**, orateurs visibles quand ils parlent, 2 min 30 minimum.

---

## Répartition proposée
| Partie | Responsable | Échéance |
|---|---|---|
| Article : intro, données, méthode, limites | P5 (à partir du journal) | samedi 20h (brouillon) |
| Article : résultats, figures | P1 (tâche 1) + P3 (tâche 2) | samedi 20h |
| Livre blanc | P5 + P4 | dimanche 12h |
| Trame du pitch, puis tournage | P5, tous | dimanche 12h–14h |
