# Journal de bord — Team 5 · Hi!ckathon 2026 « AI & Democracy »

> Ce journal trace **ce que nous faisons, pourquoi, et ce que nous en concluons**.
> Il sert de base au dossier final (article 2 p. + livre blanc 1 p.) et à la section « limites et biais ».
> Toutes les heures sont en heure de Paris.

---

## 0. Le sujet en bref

- **Thème** : IA & démocratie — des discours parlementaires aux indicateurs démocratiques.
- **Tâche 1 (leaderboard)** : prédire l'émotionnalité de chaque discours, mesurée par deux indices :
  **valence** (positif ↔ négatif) et **arousal** (calme ↔ intensité).
- **Tâche 2 (innovation)** : répondre à une question de société avec une démarche d'ingénieur
  (5 pistes indicatives : thèmes, comparaison des parlements, robustesse/explicabilité,
  théâtralité, IA générative).
- **Livrables** (avant dimanche 29/11, 16h par prudence) : code + prédictions, dossier PDF
  (démarche, limites/biais, organisation, valorisation), maquette cliquable, vidéo de 2 min 30 à 3 min.

### Contraintes du règlement qui orientent nos choix techniques

| Règle | Article | Conséquence pour nous |
|---|---|---|
| Modèles pré-entraînés **interdits** | 7 | Pas de BERT / CamemBERT / sentence-transformers. On s'appuie sur les features fournies (dont 50 dimensions GloVe déjà calculées par les organisateurs), du TF-IDF et des modèles entraînés de zéro. |
| AutoML interdit (AutoGluon, FLAML, H2O, TPOT, auto-sklearn) | 7 ter | Réglage des hyperparamètres à la main ou par recherche simple (grille/aléatoire). |
| Pas d'outil/API payant, pas de GPU perso, pas de scraping | 7 ter | Modèles légers sur CPU → gradient boosting privilégié. |
| Données confidentielles, à ne pas diffuser ni conserver | 7 bis, 13 | Les données ne sont **jamais** versionnées (`.gitignore`), dépôt privé. |
| Code publié en open source (LGPL v3) avec mention HI!CKATHON | 10 | En-tête de licence dans chaque fichier source. |

---

## 1. Vendredi 27/11 — Mise en place

### 1.1 Environnement
- Environnement virtuel dédié `.venv` (Python 3.12) avec pandas, pyarrow, scikit-learn, LightGBM, XGBoost, SHAP.
- **Pourquoi** : environnement isolé et reproductible ; la liste des paquets est dans le `README.md`.

### 1.2 Conversion des données en parquet — `src/convert_to_parquet.py`
- `x_train_final.csv` : **2 Go**, 869 896 discours × 218 colonnes → `data/train.parquet` : **482 Mo**.
- `x_test_final.csv` : 372 812 discours × 218 colonnes → `data/test.parquet` : 210,1 Mo.
- **Choix** : lecture par blocs de 50 000 lignes, features numériques en `float32`, dates converties en `datetime`, compression zstd.
- **Pourquoi** :
  - la machine a 15 Go de RAM : charger 2 Go de CSV en `float64` (≈ 1,5 Go en mémoire rien que pour les nombres, plus le texte) est risqué ;
  - `float32` divise la mémoire par deux sans perte utile de précision pour un modèle d'arbres ;
  - le parquet se recharge en quelques secondes au lieu de plusieurs minutes, ce qui accélère toutes les itérations de l'équipe.

### 1.3 Description des données
- **Colonnes** : `id`, `clean_text` (texte nettoyé, langue d'origine), `date`, `source` (parlement), puis **214 variables pré-calculées** documentées dans `Features_dictionary_EN_FR.xlsx` :
  - longueur et ponctuation (nombre de mots, densité de `!`, `?`…) ;
  - lexique émotionnel **NRC** : statistiques de valence (V), arousal (A), dominance (D) des mots du discours ;
  - **50 dimensions GloVe** (moyenne des vecteurs de mots) ;
  - marqueurs rhétoriques (`native_*`, `en_*`) : pronoms, négation, certitude, applaudissements, rires, interruptions… ;
  - variables contextuelles (`ctx_*`) : part de mots très émotionnels, négation autour des mots émotionnels, etc.
- **Équilibre** : exactement 217 474 discours par parlement dans le train (Assemblée, Sénat, Communes britanniques, Congrès américain) → les organisateurs ont équilibré les sources.
- **Valeurs manquantes** : aucune sur les variables examinées.
- **Cible** : **pas encore fournie** (ni `y_train` ni métrique officielle ; accès à la plateforme HFactory en attente).

---

## 2. Exploration en attendant la cible — `src/eda.py`

Faute de cible, nous utilisons les moyennes du lexique NRC (`nrc_V_mean`, `nrc_A_mean`) comme
**indicateurs provisoires (proxys)** de l'émotionnalité. Ce ne sont **pas** les vraies cibles :
les conclusions ci-dessous seront revérifiées une fois `y_train` disponible.
Tableaux : `reports/eda_tables.md` ; graphiques : `reports/figures/`.

### Constat 1 — Le test semble être un tirage aléatoire, pas une coupure temporelle
- La répartition des années du test suit exactement celle du train (`year_train_vs_test.png`), et les 4 parlements sont présents dans le test (≈ 2 450 à 2 600 discours chacun).
- **Conséquence** : une **validation croisée aléatoire stratifiée par parlement** est représentative du test. Une validation temporelle (entraîner sur le passé, tester sur le futur) serait inutilement pessimiste ici.

### Constat 2 — Les périodes couvertes diffèrent selon le parlement
| Parlement | Années | Médiane |
|---|---|---|
| Assemblée nationale | 2007–2024 | 2016 |
| Sénat | 1996–2026 | 2011 |
| Communes (UK) | 1988–2019 | 2006 |
| Congrès (US) | 1994–2024 | 2005 |
- **Conséquence** : une tendance globale « dans le temps » mélange des effets de composition (quel parlement est présent quelle année). Toute analyse temporelle doit être faite **par parlement**.

### Constat 3 — Les niveaux bruts ne sont pas comparables d'une langue à l'autre
- Valence et arousal NRC sont plus bas pour les parlements français que pour les anglophones (arousal ≈ 0,454 contre ≈ 0,468).
- **Interprétation prudente** : le lexique NRC est d'origine anglaise ; sa version française est une traduction, avec une couverture et un étalonnage différents. L'écart peut donc venir de l'outil de mesure plutôt que des orateurs.
- **Conséquence** : pour comparer les parlements (piste 2), comparer des **évolutions relatives** ou des valeurs **standardisées par parlement**, pas des niveaux bruts.

### Constat 4 — Rupture au Sénat vers 2002
- L'arousal NRC du Sénat saute de ≈ 0,443 à ≈ 0,457 entre 2001 et 2003, puis reste stable.
- **Hypothèse** : changement de format de transcription ou de source des comptes rendus, plutôt qu'un changement réel du discours. À signaler comme **biais de mesure** et à tester (par exemple ajouter un indicateur « avant/après 2002 »).

### Constat 5 — La ponctuation reflète les conventions de transcription
- Densité de `!` : ≈ 3,5 en français contre ≈ 0,04 (UK) et ≈ 0,001 (US) ; les applaudissements notés n'existent quasiment qu'à l'Assemblée.
- **Conséquence** : ces variables mesurent en partie **la façon dont chaque parlement transcrit** les débats. Un modèle pourrait s'en servir comme raccourci pour reconnaître le parlement. → à surveiller dans l'analyse SHAP et à mentionner dans les limites.

### Constat 6 (piste 4, théâtralité) — Interruptions et arousal
- Le taux d'applaudissements et de rires notés augmente avec l'arousal jusqu'au 8e décile, puis redescend ; les interruptions restent rares (< 0,1 %).
- **Conséquence** : la relation n'est pas linéaire et les événements sont rares → piste intéressante mais à traiter avec des tests adaptés aux événements rares.

---

## 3. Modèle de base — `src/baseline.py` *(écrit, test sur échantillon en attente)*

### Choix et justifications
| Choix | Pourquoi |
|---|---|
| **LightGBM** (gradient boosting d'arbres) | Référence pour les données tabulaires (vu en cours 2) ; rapide sur CPU ; gère les échelles différentes sans normalisation ; donne l'importance des variables. Autorisé (pas pré-entraîné, pas AutoML). |
| **Un modèle par cible** (valence, arousal) | Les deux cibles peuvent dépendre de variables différentes ; plus simple à analyser. Un modèle commun pourra être comparé ensuite. |
| **Validation croisée en 5 blocs, stratifiée par parlement** | Chaque bloc contient les 4 parlements dans les mêmes proportions que le test (constat 1). Les prédictions hors bloc donnent une estimation honnête du score. |
| **Arrêt anticipé** (100 itérations sans amélioration) | Évite le surapprentissage sans régler le nombre d'arbres à la main. |
| **Variables ajoutées** : année, mois, parlement (catégoriel) | Constats 2 à 4 : la période et le parlement influencent fortement les mesures. |
| **Métrique provisoire** : RMSE et R², au global **et par parlement** | Métrique officielle encore inconnue ; le détail par parlement détecte un modèle bon en moyenne mais mauvais sur une chambre. |
| **Graine aléatoire fixée** (42) | Reproductibilité des résultats. |

### Mode « démo » (vérification du pipeline sans la vraie cible)
- Cible provisoire : `nrc_V_mean` et `nrc_A_mean`.
- **Toutes les colonnes `nrc_*` et `ctx_*` sont retirées** des variables d'entrée : sinon le modèle « recopierait » la cible à partir de ses propres statistiques (fuite de données) et le test ne prouverait rien.
- Ce mode sert uniquement à vérifier que le code tourne de bout en bout ; ses scores ne seront **pas** reportés comme résultats.

---

## 4. Organisation et outillage

- **Dépôt** : GitHub privé `Maurice-Louba/Hi_Paris`, branche `main`.
- **Ce qui est versionné** : code (`src/`), README, journal, tableaux et graphiques agrégés.
- **Ce qui ne l'est jamais** (`.gitignore`) : CSV, parquet, fichiers Excel/PDF des organisateurs, prédictions (`submissions/`), environnement virtuel.
  **Pourquoi** : articles 7 bis et 13 (confidentialité) ; GitHub refuse les fichiers > 100 Mo ; le dépôt sera rendu public à la fin (article 10) et un fichier une fois commité reste dans l'historique.
- **Partage des données dans l'équipe** : chacun télécharge le Drive des organisateurs puis lance `src/convert_to_parquet.py`.

---

## 5. Prochaines étapes

- [ ] Tester `baseline.py` en mode démo sur 100 000 discours.
- [ ] Récupérer `y_train` et la métrique officielle (HFactory) → premier score réel et première soumission.
- [ ] Ajouter TF-IDF + réduction de dimension (SVD) sur `clean_text`.
- [ ] Explicabilité SHAP, globale et par parlement (piste 3).
- [ ] Choisir et figer la question d'innovation (recommandation : piste 2, comparer les parlements, + piste 3).

---

## Journal des résultats

| Date / heure | Expérience | Validation (RMSE / R²) | Leaderboard | Commentaire |
|---|---|---|---|---|
| 2026-11-28 | Pipeline Colab tâche 1 : chargement des Parquet et contrôles | Train : 869 896 × 218; test : 372 812 × 218; 217 variables chargées; IDs test alignés sur le gabarit | — | Cibles du gabarit : `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`. `y_train.csv` absent : entraînement, CV, métriques et soumission non exécutés. TF-IDF/SVD désactivé. |
| — | — | — | — | En attente de la cible |
