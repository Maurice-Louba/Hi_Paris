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
- **Interprétation prudente** : d'après le dictionnaire des variables, les scores NRC sont calculés sur une **version anglaise** des discours (« English text + NRC VAD ») : les discours français ont donc été traduits avant d'être notés. L'écart peut venir de la traduction (choix de mots plus neutres, couverture différente du lexique) plutôt que des orateurs.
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

## 3. Modèle de base — `src/baseline.py` *(repris et complété dans `src/task1_pipeline.ipynb`, section 4.3)*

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

## 4. Samedi 28/11 — Nouvelles données et pipeline Colab

### 4.1 Fichiers publiés par les organisateurs le 28/11 au matin
| Fichier | Contenu | Usage |
|---|---|---|
| `x_test_final.csv` | **Vrai jeu de test** : 372 812 discours, mêmes 218 colonnes que le train | Prédictions du leaderboard |
| `y_test_zero.csv` | **Gabarit de soumission** : `id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean` (ids à partir de 869 896) | Format exact du fichier à soumettre |
| `x_Italia.csv` | Discours du Parlement italien, mêmes variables, **sans `id` ni `source`** | Comparaison internationale (tâche 2) |
| `dictionnaire_thematiques_parlement.xlsx` | 10 thèmes × 50 termes, en FR / EN / IT, avec type (mot / expression) et polysémie | Repérage des thèmes (tâche 2) |

- **Les cibles sont connues** : `valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean`.
  Leur nom suggère un score calculé par morceaux (*chunks*) de texte puis moyenné avec pondération : à confirmer auprès des organisateurs pour la section méthode.
- **Toujours manquants** : `y_train` et la métrique officielle.

### 4.2 Incident : fichier d'entraînement tronqué
- Le `x_train_final.csv` re-téléchargé le 28/11 ne faisait que 100 Mo (51 177 lignes, sans en-tête, dernière ligne coupée) au lieu de 2 Go : téléchargement incomplet.
- Vérification : les lignes présentes sont identiques à celles du fichier de la veille (même `id`, mêmes valeurs) → seules les données manquent, rien n'a changé.
- `data/train.parquet`, issu du fichier complet de la veille, est resté valide (869 896 lignes).
- **Leçon** : contrôler systématiquement le nombre de lignes et de colonnes après chaque téléchargement ou conversion, et ne jamais reconvertir à partir d'un fichier non vérifié.

### 4.3 Pipeline de la tâche 1 sur Colab — `src/task1_pipeline.ipynb`
Écrit par l'équipe à partir de `baseline.py`, puis complété :

| Ajout | Pourquoi |
|---|---|
| **Contrôles d'entrée** : ids uniques, schémas train/test identiques, ordre des ids du test égal à celui du gabarit | Une soumission mal alignée donne un score nul sans message d'erreur. |
| **Mode rapide** (`QUICK = True`) : 150 000 discours équilibrés par parlement, 1 pli de validation, `learning_rate = 0.1` | Colab gratuit n'a que 2 cœurs : la validation complète (5 plis × 2 cibles sur 870 000 discours) peut durer plusieurs heures. Le mode rapide donne un premier score et une première soumission en une dizaine de minutes. |
| **Sauvegarde de chaque pli** sur le Drive, reprise automatique | Les sessions Colab se coupent ; sans sauvegarde, une coupure fait perdre des heures de calcul. Le dossier de sauvegarde dépend de la configuration, pour ne jamais mélanger des plis calculés avec des réglages différents. |
| **Scores par parlement** en plus du score global | Un modèle peut être bon en moyenne et mauvais sur une chambre (constats 3 à 5). |
| **`y_train` accepté sans colonne `id`** (lignes dans l'ordre du train) | Le format de `y_train` n'est pas encore connu. |
| **Features texte allégées et mises en cache** (mots seuls, 10 000 termes, 32 composantes SVD) | Le TF-IDF avec bigrammes sur 870 000 textes peut saturer les 12 Go de RAM de Colab ; le cache évite de le recalculer à chaque session. Le vocabulaire est appris sur le train seulement (pas de fuite du test). |
| `max_bin = 127`, journal de l'entraînement toutes les 200 itérations | Entraînement plus rapide ; on voit que le calcul avance. |

- **Exécution Colab du 28/11** : toutes les étapes de contrôle passent (train 869 896 × 218, test 372 812 × 218, 217 variables, ids du test alignés sur le gabarit). L'entraînement s'arrête proprement faute de `y_train`, sans produire de faux résultat.

---

### 4.4 Revirement : la tâche 1 est non supervisée — `src/task1_unsupervised.ipynb`

**Confirmé par les organisateurs (28/11)** : il n'y a **pas de `y_train`**. La tâche 1 est un problème **non supervisé** ;
la métrique est le **CCC de Lin** ; les cibles sont sur l'échelle **[-1, 1]** ; **10 soumissions maximum** pour tout le hackathon.

**La métrique.** CCC = 2·cov(x, y) / (σx² + σy² + (μx − μy)²). Elle vaut 1 pour un accord parfait et 0 pour une prédiction constante.
Contrairement à la corrélation, elle pénalise aussi **un décalage de moyenne** et **une mauvaise dispersion** :
il faut deviner l'ordre des discours, mais aussi le niveau et l'étalement de la cible.

**Conséquence.** Le pipeline supervisé (section 4.3) ne peut plus servir au leaderboard. Il reste dans le dépôt comme trace de la démarche.

**Méthode retenue : des scores construits, chacun testant une hypothèse sur la cible.**
Base : les moyennes NRC fournies (`nrc_V_mean`, `nrc_A_mean`), sur [0, 1] avec 0,5 = neutre (et 0,5 quand aucun mot n'est reconnu),
ramenées sur [-1, 1] par `2x − 1`. Le nom des cibles (`*_chunks_weighted_mean` : moyenne pondérée de scores calculés par morceaux de texte)
suggère une mesure de même nature.

| Candidat | Construction | Hypothèse testée |
|---|---|---|
| **S1 — linéaire** | `2 × nrc_mean − 1` | La cible est une moyenne de scores lexicaux du même type. |
| **S2 — aligné entre langues** | S1, en ramenant la moyenne des parlements français sur celle des parlements anglophones (décalage appris sur le train) | L'écart France / pays anglophones vient de la traduction et n'existe pas dans la cible. |
| **S3 — facteur commun** | 1re composante d'une ACP sur 6 statistiques NRC par axe (moyenne, médiane, quantiles 10 et 90, parts de mots < 0,4 et > 0,6), recalée sur la moyenne et l'écart-type de S1 | Combiner plusieurs statistiques réduit le bruit d'une simple moyenne. |
| **S4 — dispersion ×0,75 / ×1,5 / ×2** | S1 étiré ou resserré autour de sa moyenne | La cible est plus (ou moins) étalée que la moyenne NRC. |

- Toutes les statistiques (décalages, standardisation, ACP) sont **apprises sur le train** puis appliquées au test.
- Les discours sans aucun mot reconnu reçoivent 0 (neutre).
- Les candidats sont d'abord **comparés entre eux sur le train** (CCC entre candidats) : deux candidats presque identiques ne valent pas deux soumissions.

**Plan des 10 soumissions** (chaque soumission répond à une seule question ; décision d'équipe avant chacune) :
#1 S1 (référence) → #2 S2 (écart entre langues ?) → #3 dispersion ×1,5 → #4 ×2 ou ×0,75 selon #3 → #5 S3 ou nouveau candidat →
#6–8 améliorations dimanche matin → **#9–10 en réserve** pour la version finale.

**Ce qu'on ne fait pas sans accord des organisateurs** : télécharger le lexique NRC VAD complet pour recalculer des scores par morceau de texte.
L'article 7 bis interdit de reconstituer les cibles du test ; recalculer exactement leur formule pourrait être interprété ainsi. Question posée aux organisateurs.

**Intérêt pour l'article** : valider une mesure d'émotion **sans vérité terrain** est en soi une question scientifique ;
chaque soumission est une expérience contrôlée qui teste une hypothèse sur la construction de la cible.

---

## 5. Tâche 2 — Repérage des thèmes — `src/task2_themes.ipynb`

**But** : savoir quels discours parlent de quoi, pour répondre à la piste 1 (« Où l'émotionnalité augmente-t-elle, au-delà de ce que le thème seul explique ? ») et à la piste 2 (comparer les parlements, Italie comprise).

### Méthode et justifications
| Choix | Pourquoi |
|---|---|
| **Dictionnaire fourni par les organisateurs**, pas de modèle de thèmes appris | Autorisé (pas de modèle pré-entraîné), transparent, identique dans les trois langues, et c'est la grille attendue par la piste 1. |
| **Normalisation** : minuscules, accents retirés, apostrophes unifiées | « Sécurité sociale » et « securite sociale » doivent correspondre ; les transcriptions ne sont pas homogènes. |
| **Correspondance sur mots entiers** ; les expressions tolèrent plusieurs espaces | Évite les faux positifs à l'intérieur d'autres mots. |
| **Pas de lemmatisation** | Le dictionnaire liste déjà les variantes utiles (« retraite », « retraites ») ; un lemmatiseur serait un modèle pré-entraîné de plus. |
| **Règle de présence** : au moins 1 terme non polysémique, ou au moins 2 occurrences du thème | Les termes marqués polysémiques (« budget », « climat », « santé »…) ont d'autres sens : un seul, isolé, ne suffit pas à dire que le discours porte sur le thème. |
| **Intensité** = (occurrences non polysémiques + 0,5 × polysémiques) pour 1 000 mots | Compare des discours de longueurs très différentes. |
| **Langue déduite du parlement** (FR : Assemblée, Sénat ; EN : Communes, Congrès ; IT : Italie) | Le dictionnaire n'a pas de colonne allemande : l'Allemagne ne pourra pas être couverte de cette façon. |
| **Émotionnalité provisoire** = `nrc_V_mean` / `nrc_A_mean` **standardisés dans chaque parlement** | Les niveaux bruts ne se comparent pas d'une langue à l'autre (constat 3) ; on compare les thèmes entre eux à l'intérieur d'un parlement. À remplacer par les vraies cibles dès que `y_train` arrive. |
| **« Au-delà du thème »** = pente annuelle du thème − pente de l'ensemble des discours du même parlement | Une hausse propre au thème ne doit pas être confondue avec une hausse générale du parlement. Seuls les couples (thème, parlement) avec au moins 500 discours sur 5 années sont gardés. |
| **Aucun extrait de discours dans les sorties du notebook** ; les exemples de vérification vont dans un fichier sur le Drive | Le notebook est commité sur GitHub : il ne doit contenir aucune donnée confidentielle (articles 7 bis et 13). |

### Limites connues
- Liste fermée de termes : des discours sur un thème mais formulés autrement sont manqués (faux négatifs).
- Un terme peut apparaître dans une simple énumération (faux positifs) → **précision à mesurer à la main** sur `theme_examples.csv` (5 exemples par thème et par parlement).
- Les traductions EN / IT d'un même terme n'ont pas forcément la même fréquence d'usage : les taux de couverture ne sont pas strictement comparables entre langues.
- Les pentes décrivent une corrélation avec le temps, pas une cause ; la rupture de transcription du Sénat en 2002 (constat 4) peut créer une fausse tendance.

### Résultats — première exécution Colab (28/11), émotion mesurée par le proxy NRC

**Exécution** : 869 896 discours du train (5,1 min), 372 812 du test (2,2 min), 438 394 discours italiens (2,4 min, 2006–2022).
Le test contient exactement 93 203 discours par parlement. Le dictionnaire est cohérent : 50 termes par thème et par langue, aucun terme partagé entre deux thèmes. Le test sur phrases inventées donne le résultat attendu (un « budget » isolé n'est pas repéré).

**R1 — Environ trois quarts des discours n'abordent aucun des 10 thèmes.**
- Discours avec au moins un thème : 20 % (Italie) à 31 % (Communes) ; 18 % des discours ont exactement un thème, 6 % en ont deux ou plus.
- Hypothèse : beaucoup de discours sont des interventions courtes ou de procédure (ouverture de séance, rappels au règlement).
- Les thèmes les plus fréquents sont « Institutions & démocratie » (5 à 13 %) et « Économie & emploi » (3 à 9 %). « International & défense » est bien plus présent aux Communes (4,9 %) et au Congrès (6,7 %) qu'en France (0,6 à 1,3 %).
- ⚠️ « Institutions & démocratie » atteint 12,8 % en Italie et 10,5 % au Congrès : peut-être gonflé par des termes de procédure. À vérifier avec `theme_examples.csv`.

**R2 — Les discours thématiques sont plus « intenses » que la moyenne de leur parlement.**
- z-arousal positif pour presque tous les couples (thème, parlement), sauf en Italie (proche de 0) et « Institutions » au Congrès (−0,09).
- **« International & défense » est le thème le plus intense partout** (+0,32 à +0,42 en France, au Royaume-Uni et aux États-Unis ; +0,13 en Italie). C'est le résultat le plus homogène d'un parlement à l'autre.
- ⚠️ **Biais probable de longueur** : les discours sans thème sont souvent courts et procéduraux, donc peu émotionnels. Une partie de l'écart vient sans doute de la longueur ou du caractère « de fond » du discours, pas du thème lui-même. → à corriger (voir « Prochaines corrections »).

**R3 — Valence : les parlements se distinguent plus que les thèmes.**
- Au Sénat, les discours thématiques ont une valence plus positive que la moyenne (+0,06 à +0,23) ; aux Communes, au Congrès et en Italie, elle est presque toujours plus négative.
- Les thèmes les plus négatifs hors de France sont « Finances publiques » et « Immigration & asile » (environ −0,21 à −0,31).

**R4 — Tendances « au-delà du thème » : effets faibles, et un artefact en Italie.**
- Hors Italie, les écarts de tendance sont faibles (environ ±0,05 écart-type par décennie). Hausses relatives : au Congrès, « Numérique, IA & info » (+0,075), « Retraites & social » et « Santé » (+0,054) ; à l'Assemblée, « Institutions » et « Immigration » (+0,05). Baisses relatives : aux Communes, « Institutions », « Europe », « International » (−0,03 à −0,05), alors que leur arousal augmente en valeur absolue (+0,05 à +0,07 par décennie) : c'est l'ensemble des Communes qui monte plus vite.
- ⚠️ **Italie** : tous les thèmes ont un écart d'environ +0,21. Leurs pentes propres sont faibles (+0,01 à +0,05), donc c'est la pente de l'ensemble du parlement italien qui est fortement négative (environ −0,19 par décennie). Probablement un changement dans la composition des discours sans thème (plus d'interventions courtes au fil du temps), pas une hausse réelle sur les thèmes. **Cette mesure n'est pas fiable telle quelle pour l'Italie.**
- Aucun intervalle de confiance n'est encore calculé : impossible de dire si des écarts de ±0,05 sont significatifs.

**Prochaines corrections (notebook v2)**
1. **Contrôler la longueur** : standardiser l'émotion à longueur de discours comparable (résidu d'une régression sur `log_n_words` dans chaque parlement).
2. **Changer la référence des tendances** : comparer chaque thème à l'ensemble des discours *thématiques* (ou de longueur comparable) du même parlement, plutôt qu'à tous les discours.
3. **Intervalles de confiance** (bootstrap) sur les pentes et les écarts.
4. **Sénat** : refaire les tendances sur 2003+ (rupture de transcription en 2002, constat 4).
5. **Mesurer la précision du repérage** en relisant `theme_examples.csv` (150 exemples), en particulier « Institutions & démocratie ».

---

## 6. Organisation et outillage

- **Dépôt** : GitHub privé `Maurice-Louba/Hi_Paris`, branche `main`.
- **Ce qui est versionné** : code (`src/`), README, journal, tableaux et graphiques agrégés.
- **Ce qui ne l'est jamais** (`.gitignore`) : CSV, parquet, fichiers Excel/PDF des organisateurs, prédictions (`submissions/`), environnement virtuel.
  **Pourquoi** : articles 7 bis et 13 (confidentialité) ; GitHub refuse les fichiers > 100 Mo ; le dépôt sera rendu public à la fin (article 10) et un fichier une fois commité reste dans l'historique.
- **Partage des données dans l'équipe** : chacun télécharge le Drive des organisateurs puis lance `src/convert_to_parquet.py` ; les notebooks Colab lisent les parquet dans `MyDrive/team5/data/`.
- **Exécution** : les notebooks sont lancés sur Colab ; les sorties commitées ne doivent contenir aucun extrait de discours.

---

### Décision d'équipe (28/11) : choix de la piste
- **Retenu** : la **piste 2 (comparer les parlements)** comme fil conducteur, avec la **piste 1 (thèmes dont l'émotion monte)** comme résultat principal et la **piste 3 (explicabilité)** en appui dès que `y_train` est disponible.
- **Question de l'article** : « L'émotion monte-t-elle dans les parlements, et est-ce le même phénomène en France, au Royaume-Uni, aux États-Unis et en Italie ? »
- **Pourquoi** :
  - le travail déjà fait (exploration, constats 3 à 5, `task2_themes.ipynb`) couvre directement les pistes 1 et 2 ;
  - on vise à la fois le prix international (comparaisons entre parlements) et le prix de la démarche scientifique (méthode et biais documentés) ;
  - les limites de mesure (langue, transcription) sont déjà identifiées, et c'est ce que le jury évalue dans la section biais.
- **Écartées** :
  - piste 4 (théâtralité) : réactions de la salle notées de façon très inégale selon les parlements, et événements rares ;
  - piste 5 (IA générative) : aucune donnée de textes générés pour entraîner ou valider un détecteur en 36 h.
- Plan de l'article, du livre blanc et du pitch : `ARTICLE_PLAN.md`.

---

## 7. Prochaines étapes

- [x] ~~Récupérer `y_train`~~ → pas de `y_train` : tâche non supervisée, métrique CCC, échelle [-1, 1], 10 soumissions (section 4.4).
- [ ] Lancer `task1_unsupervised.ipynb` sur Colab, puis soumission #1 (S1) et #2 (S2).
- [ ] Demander aux organisateurs si l'usage du lexique NRC VAD complet est autorisé.
- [ ] Lancer `task2_themes.ipynb` sur Colab ; mesurer la précision du repérage sur `theme_examples.csv`.
- [ ] Tâche 2 : utiliser le meilleur score de la tâche 1 (selon le leaderboard) comme mesure d'émotion à la place du proxy brut.
- [ ] Piste 3 (explicabilité) : à repenser sans modèle supervisé (ex. quelles statistiques NRC portent le score ; robustesse du classement des thèmes selon le candidat).
- [x] Choisir la question d'innovation : piste 2 + piste 1 (+ piste 3) — voir section 5 et `ARTICLE_PLAN.md`.

---

## Journal des résultats

| Date / heure | Expérience | Validation (RMSE / R²) | Leaderboard | Commentaire |
|---|---|---|---|---|
| 2026-11-28 | Pipeline Colab tâche 1 : chargement des Parquet et contrôles | Train : 869 896 × 218; test : 372 812 × 218; 217 variables chargées; IDs test alignés sur le gabarit | — | Cibles du gabarit : `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`. `y_train.csv` absent : entraînement, CV, métriques et soumission non exécutés. TF-IDF/SVD désactivé. |
| 2026-11-28 | Pipeline tâche 1 complété (mode rapide, reprise, scores par parlement) ; notebook tâche 2 (repérage des thèmes) écrit | — | — | En attente de `y_train` ; notebooks à exécuter sur Colab |
| 2026-11-28 | Organisateurs : tâche 1 non supervisée, CCC, [-1, 1], 10 soumissions. Notebook `task1_unsupervised.ipynb` écrit (candidats S1–S4) | — | — | À lancer sur Colab ; soumission #1 = S1 |
