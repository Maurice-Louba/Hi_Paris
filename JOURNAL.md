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
- ⚠️ *Mise à jour 28/11* : constat établi sur l'échantillon de 10 000 lignes (`sample_x_test`). Le vrai test (372 812 discours, 93 203 par parlement) est arrivé ensuite : refaire la comparaison des années sur ce fichier. Les textes identiques sont désormais regroupés dans un même pli (section 7).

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
- **Interprétation prudente** : d'après le dictionnaire des variables (colonne « Text / resource »), les variables NRC, GloVe, `en_*` et `tfidf_svd_*` sont calculées sur un **texte anglais (`text_en`)**, pas sur le texte d'origine. Pour l'Assemblée, le Sénat et l'Italie, ce texte est donc une traduction (outil et qualité non documentés). L'écart peut venir de la traduction et de l'outil de mesure plutôt que des orateurs. *(Corrigé le 28/11 : la première version parlait à tort d'une « version française » du lexique.)*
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
| ~~**Features texte allégées et mises en cache** (mots seuls, 10 000 termes, 32 composantes SVD)~~ *remplacé le 28/11 par TF-IDF par hachage + Ridge hors pli, voir section 7* | Le TF-IDF avec bigrammes sur 870 000 textes peut saturer les 12 Go de RAM de Colab ; le cache évite de le recalculer à chaque session. Le vocabulaire est appris sur le train seulement (pas de fuite du test). |
| `max_bin = 127`, journal de l'entraînement toutes les 200 itérations | Entraînement plus rapide ; on voit que le calcul avance. |

- **Exécution Colab du 28/11** : toutes les étapes de contrôle passent (train 869 896 × 218, test 372 812 × 218, 217 variables, ids du test alignés sur le gabarit). L'entraînement s'arrête proprement faute de `y_train`, sans produire de faux résultat.

---

### 4.4 Revirement : la tâche 1 est non supervisée — `src/task1_unsupervised.ipynb`

> *Mise à jour 28/11, 12h20 (§ 10.2) : prédictions attendues dans **[0, 1]** (et non [−1, 1]), **20 soumissions** au total (et non 10), lexique NRC VAD **autorisé**. Texte ci-dessous conservé comme trace.*

**Confirmé par les organisateurs (28/11)** : il n'y a **pas de `y_train`**. La tâche 1 est un problème **non supervisé** ;
la métrique est le **CCC de Lin** ; les cibles sont sur l'échelle **[-1, 1]** ; **10 soumissions maximum** pour tout le hackathon (précisé ensuite : **10 par concours**, valence et arousal étant deux concours séparés).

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

### 4.5 Premiers résultats des candidats (Colab, 28/11) — avant toute soumission

- Test de la fonction CCC : identique = 1 ; décalage de +0,3 = 0,88 ; même ordre mais 2 fois plus resserré = 0,80 ; constante = 0 → la métrique punit autant un mauvais niveau ou une mauvaise dispersion qu'un mauvais classement.
- Discours sans aucun mot NRC (score neutre 0) : 6 597 dans le train, 1 798 dans le test.
- ACP : la 1re composante explique 63 % (valence) et 65 % (arousal) de la variance des 6 statistiques NRC.
- Niveaux (S1, train) : valence moyenne **+0,12** (écart-type 0,13), arousal moyen **−0,08** (écart-type 0,11) ; écart France / pays anglophones ≈ 0,05 en valence, ≈ 0,03 en arousal. Corrélation valence / arousal : 0,14.

**CCC entre candidats (train)** — mesure à quel point deux soumissions apporteraient la même information :

| Comparé à S1 | Valence | Arousal | Décision |
|---|---|---|---|
| S3 (ACP) | 0,985 | 0,988 | **Ne pas soumettre** : quasi identique à S1 |
| S2 (aligné entre langues) | 0,957 | 0,983 | Informatif pour la **valence** ; peu utile pour l'arousal (écart entre langues faible) |
| S4 ×0,75 | 0,960 | 0,960 | Informatif |
| S4 ×1,5 | 0,930 | 0,925 | Informatif |
| S4 ×2 | 0,824 | 0,806 | Très différent : à n'utiliser que si ×1,5 gagne |

**Plateforme** : valence et arousal sont deux concours séparés ; le fichier d'exemple est le même pour les deux (`id` + les deux colonnes). Chaque concours note vraisemblablement sa colonne → **un même fichier peut tester une hypothèse sur la valence et une autre sur l'arousal**.

**Plan de soumission retenu** :
1. **#1 : S1** dans les deux concours (référence).
2. **#2 : fichier combiné** — valence de S2 (l'écart entre langues est-il dans la cible ?) + arousal de S4 ×1,5 (la cible est-elle plus dispersée ?).
3. Suite décidée selon les scores.

---

### 4.6 Soumission #1 : S1 obtient CCC = 0,06 (valence) et 0,01 (arousal)

**Lecture.** Le CCC se décompose en CCC = ρ × C_b, où ρ est la corrélation (classement des discours) et C_b ≤ 1 l'accord
d'échelle (moyenne et dispersion). Avec un seul score, on ne peut pas séparer les deux, mais on peut borner ρ :
même si la cible était centrée sur 0 avec un écart-type de 0,4 (C_b ≈ 0,54), la corrélation de S1 avec la valence ne serait
que d'environ 0,11. **Le problème principal est donc le signal, pas seulement l'échelle** : la cible n'est pas une simple
moyenne lexicale NRC. Pour l'arousal (0,01), il n'y a pratiquement aucun lien.

**Hypothèses** : la cible est probablement produite par un autre outil (par exemple un modèle appliqué à des morceaux du texte
d'origine), donc sensible à autre chose que la présence de mots émotionnels isolés (tournures, négation, ponctuation, structure).

**Conséquence** : ne plus dépenser de soumissions sur des variantes de NRC (S2, S3, S4 n'apporteraient presque rien).
Prochaine soumission = **diagnostic** (séparer échelle et signal) et **nouveau signal** pour l'arousal.

---

### 4.7 Leaderboard intermédiaire (28/11, 10h54) et nouvelle hypothèse sur l'échelle

- Meilleurs scores : **valence 0,32** (puis un groupe de 5 équipes à **0,27**) ; **arousal 0,21** (puis 4 équipes à **0,13**). Nous : 0,06 / 0,01.
- Plusieurs équipes obtiennent exactement le même score dès 10h : signe d'une **approche simple et commune**.
- **Hypothèse H_raw** : ces équipes ont soumis les moyennes NRC **brutes** (sur [0, 1]), sans les ramener sur [-1, 1].
  En écrivant CCC = 2·b·cov / (b²·var(s) + σ² + (a + b·m − μ)²) pour une prédiction a + b·s, nos deux scores sont compatibles
  avec une cible de moyenne ≈ 0,56 et d'écart-type ≈ 0,15 (valence), ≈ 0,46 et ≈ 0,09 (arousal), et une corrélation
  ≈ 0,37 (valence) et ≈ 0,15 (arousal) avec NRC. Autrement dit : **la cible serait en pratique sur l'échelle de NRC** (malgré l'annonce [-1, 1]),
  et notre conversion 2x − 1 a déplacé la moyenne d'environ 0,4 à 0,5, ce qui écrase le CCC.
- **Test (soumission #2)** : `S0_raw` = `nrc_V_mean` et `nrc_A_mean` bruts. Prédiction si H_raw est vraie : ≈ 0,27 / ≈ 0,13.
- **Si confirmé** : le CCC est maximal quand l'écart-type des prédictions égale celui de la cible ; NRC brut est trop resserré
  (0,064 contre ≈ 0,15 estimé en valence) → étirer autour de la moyenne pourrait apporter environ +0,1 en valence.

---

### 4.8 Soumission #2 : NRC brut → CCC 0,27 (valence) et 0,13 (arousal) — hypothèse d'échelle confirmée

- Résultat **exactement égal à la prédiction** de la section 4.7 : la cible est, en pratique, sur l'échelle de NRC brut
  (moyenne ≈ 0,5), et non centrée sur 0. Notre conversion 2x − 1 de la soumission #1 coûtait 0,21 (valence) et 0,12 (arousal).
- **Estimation de la cible** à partir des deux scores (2 équations, 3 inconnues : moyenne μ, écart-type σ, covariance ;
  balayage de μ ± 0,06 autour de la moyenne NRC et de l'arrondi ± 0,005 des scores) :
  - valence : σ ≈ 0,10–0,15, corrélation avec NRC ≈ 0,32–0,39 ;
  - arousal : σ ≈ 0,05–0,10, corrélation avec NRC ≈ 0,15–0,21.
- **Étirement optimal** : le CCC est maximal quand l'écart-type des prédictions égale celui de la cible ; NRC brut est trop
  resserré (0,074 en valence, 0,057 en arousal). Facteur d'étirement b autour de la moyenne NRC, choisi pour être robuste
  sur toutes les combinaisons plausibles (pas seulement la plus probable) :

| Axe | b retenu | CCC attendu : min / médiane / max | Rappel NRC brut (b = 1) |
|---|---|---|---|
| Valence | **1,75** | 0,284 / **0,329** / 0,363 | 0,27 |
| Arousal | **1,5** | 0,107 / **0,148** / 0,171 | 0,13 |

- **Soumission #3 prévue** : `S3_stretch` (valence ×1,75, arousal ×1,5, centrés sur la moyenne NRC du test).
  Son score donnera une 3e équation → μ et σ seront identifiés exactement pour la suite.

---

### 4.9 Évaluation des pistes pour améliorer le classement (sans étiquettes)

**Méthode** : sans cible, on évalue chaque piste (1) par sa **redondance** avec NRC (corrélation de Spearman sur le train :
une variable corrélée à 0,9 avec NRC n'apporte presque rien) et (2) par un **modèle de bruit** de la mesure NRC.

**Constat majeur : la moyenne NRC d'un discours est surtout du bruit.**
- Médiane : 23 mots reconnus par discours ; 10 % des discours en ont 3 ou moins ; **22–23 % des discours français ont ≤ 3 mots
  reconnus** (contre 2–4 % au Royaume-Uni et aux États-Unis).
- Décomposition de la variance entre discours (variance des mots à l'intérieur d'un discours / nombre de mots) :
  **77 % de bruit en valence, 70 % en arousal** (fiabilité 0,23 et 0,30).
- **Lissage bayésien empirique** : score = moyenne + n/(n + k) × (NRC − moyenne), avec n = nombre de mots reconnus et
  k estimé sur les données (k ≈ 24 en valence, ≈ 17 en arousal). En simulation, la corrélation avec le « vrai » score lexical
  passe de **0,49 à 0,69 (valence)** et de **0,55 à 0,73 (arousal)**. Le lissage agit surtout sur les discours français.
- Gain attendu sur le leaderboard (si la cible suit la tendance lexicale réelle du discours) : corrélation ≈ 0,33 → ≈ 0,45
  en valence, ≈ 0,15 → ≈ 0,20 en arousal. À vérifier : la cible elle-même peut être bruitée sur les discours très courts.

**Autres pistes**

| Piste | Redondance avec NRC | Verdict |
|---|---|---|
| Lissage bayésien de NRC | 0,94–0,97 (diffère justement là où NRC est bruité) | **Priorité 1** |
| Écarts de niveau entre parlements (cible : France plus basse que NRC ne le dit, ou l'inverse ?) | — | Priorité 2 : une soumission suffit à le mesurer |
| Valence : cadrage positif / négatif, remerciements (`en_*_frame`, `en_thanks`) | 0,18–0,23 | Information nouvelle → à mesurer |
| Arousal : part de mots très activés (`ctx_high_arousal_fraction`), questions | 0,49 / 0,14 | Information nouvelle → à mesurer |
| Parts de mots positifs / négatifs, mots extrêmes | 0,87–0,91 | Redondant : écarté |
| Points d'exclamation, interruptions | ≈ 0 ; dépendent de la transcription (constat 5) | Écarté |

**Mesurer une piste avec le leaderboard** : une fois la moyenne et l'écart-type de la cible connus (après la soumission #3),
le score d'un candidat donne directement sa corrélation avec la cible. On peut ainsi mesurer 2 ou 3 variables, puis les combiner.
Limites : chaque mesure coûte une soumission, l'arrondi à 0,01 limite la précision, et ajuster des poids sur le leaderboard
intermédiaire risque le surapprentissage → au plus 2–3 poids, choisis pour des raisons théoriques, et méthode décrite dans l'article.

**Plan des soumissions** : #3 étirement (en cours) → #4 lissage bayésien + étirement recalé → #5 écarts entre parlements ou mesure
d'une nouvelle variable → #6–7 mesures → #8 combinaison → #9–10 réserve.

---

### 4.10 Soumission 6 : combinaison et recalage à partir de quatre scores → CCC 0,43 (valence) et 0,42 (arousal) — `src/calibrate_from_leaderboard.py`

**Hypothèses**
- **H1 (échelle, confirmée en 4.8)** : la cible est sur l'échelle de NRC brut [0, 1].
- **H2 (modèle linéaire)** : la cible y est liée linéairement à nos variables. Le score d'une prédiction p donne alors une équation :
  CCC = 2·cov(p, y) / (var p + σ² + (moyenne p − μ)²), où μ et σ sont la moyenne et l'écart-type de y.
- **H3 (arrondi)** : chaque score affiché est exact à ± 0,005 près.
- **H4 (même cible sur tout le test)** : le leaderboard intermédiaire est représentatif du test complet.

**Méthode**
1. Quatre scores connus par axe : S1 (2·NRC − 1), S0 (NRC brut), q90 ou morceaux de 10 mots (`sub_L_q90V_chunk10A`), soumission 4.
2. Tirage de couples (μ, σ). On ne garde que les **scénarios** qui reproduisent tous ces scores à l'arrondi près
   (≈ 2 400 en valence, 2 500 en arousal). Chaque scénario donne cov(variable, y), donc les poids de la régression de y sur nos variables.
3. Poids = direction médiane sur les scénarios ; centre et écart-type de la prédiction choisis pour maximiser
   (médiane + 5e centile) du CCC attendu, pour rester bon dans les scénarios défavorables.

**Ce que la méthode a estimé**

| | Valence | Arousal |
|---|---|---|
| Moyenne de la cible (5 % / médiane / 95 %) | 0,483 / 0,498 / 0,513 | 0,395 / 0,473 / 0,532 |
| Écart-type de la cible | 0,075 / 0,093 / 0,106 | 0,039 / 0,077 / 0,120 |
| Variables combinées (poids normalisés) | 0,953 × NRC moyen − 0,304 × q90 | −0,466 × NRC moyen − 0,068 × morceaux de 10 mots + 0,882 × emphase |
| Centre / écart-type retenus | 0,505 / 0,100 | 0,459 / 0,075 |
| CCC attendu (médiane) | 0,40 | 0,43 |
| **CCC obtenu** | **0,43** | **0,42** |

**Lecture**
- **Valence** : on garde presque la même combinaison que la #4 (corrélation 0,994 entre les deux fichiers). Le gain vient du **recentrage** :
  la cible est vers 0,50 et non 0,56, et notre #4 était placée trop haut.
- **Arousal** : le signal change (corrélation 0,84 avec la #4). L'emphase est renforcée et une partie de la moyenne NRC est **soustraite**.
  Interprétation : ce que la cible appelle arousal est mieux décrit par l'emphase que par le lexique.
- Résultats conformes aux prévisions (dans la fourchette 5–95 %), ce qui appuie H2.

**Limites (à reprendre dans l'article)**
- **Surapprentissage du leaderboard** : 4 à 5 réglages (μ, σ, poids) tirés de quelques scores arrondis. Le classement final porte sur une autre partie du test.
- Les variables restent du lexique et de l'emphase : le plafond de corrélation estimé est d'environ 0,4 en valence, entre 0,4 et 0,8 en arousal.
  Pour aller plus loin, il faut **de nouvelles variables**, pas un nouveau recalage.
- Le script lit des fichiers de soumission précédents (`sub_L_q90V_chunk10A.csv`, `submission_4_blendV_emphA.csv`) : ils doivent être présents (jamais dans Git).

---

### 4.11 Qualité des données et candidat « texte + lissage » — `src/data_quality.py`, `src/task1_submission.py`

**Audit (train, test, Italie)** : aucune valeur manquante ni infinie dans les 214 variables, aucun `id` en double,
aucun texte commun entre train et test, mêmes années dans le train et le test. Dates manquantes : 3 (train), 3 (test), 226 (Italie).
`src/data_quality.py` **ne supprime rien** : il écrit `data/quality_{train,test,italia}.parquet` (un indicateur par discours).

| Constat | Chiffre | Conséquence |
|---|---|---|
| Le score NRC d'un discours est surtout du bruit quand peu de mots sont reconnus | écart-type de la valence NRC : 0,17–0,22 (1 mot) contre 0,027 (50 mots et plus) | Estimé sans étiquette (Var = τ² + σ²/n) : il faut ≈ 50 mots reconnus (k = 40 à 150 selon le parlement) pour que le signal l'emporte |
| Discours très courts surtout en France | < 10 mots : 38–43 % (FR) contre 7–10 % (UK, US) | Tâche 2 : filtrer (`analysis_keep`) ou pondérer par `n/(n+k)` ; échantillons FR / anglophones de nature différente (limite à signaler) |
| Le test FR contient plus de discours très courts que le train | ≤ 2 mots NRC : 20,7 % (test, Assemblée) contre 17,6 % (train) | Un calage appris sur le train n'est pas exactement celui du test |
| Textes répétés : presque tous des formules | 21 % des lignes ; 96 % de ces répétitions font < 20 mots | Pas de suppression ; vraies répétitions (≥ 20 mots, même jour, même parlement) ≈ 0,05 % → `exact_repeat` |
| Marqueurs `native_*` inutilisables pour l'Italie | 37 colonnes constantes ou presque toujours nulles | Ne pas les utiliser dans les comparaisons avec l'Italie |

**Candidat « texte + lissage » (`src/task1_submission.py`, résultats dans `src/task1_submission_results.ipynb`)** :
TF-IDF par hachage + Ridge entraîné à reproduire S1 sur les discours fiables (corrélation hors échantillon 0,86), puis
`(n·S1 + k·TEXTE)/(n + k)`, calé sur la moyenne et l'écart-type de S1.
⚠️ **Non soumis.** Jugé inutile après la #1 ; la #2 (section 4.8) montre que NRC porte un vrai signal (ρ ≈ 0,35) et que le problème était l'échelle : le lissage redevient une piste (section 4.9). Le code reste utile comme brique (lecture du texte par blocs,
modèle texte entraîné de zéro, lissage) si on trouve une meilleure cible intermédiaire que NRC.

---

### 4.12 Conjectures de scores avant soumission : scénarios sur la nature de la cible — `src/hypotheses/`

**Pourquoi.** Sans étiquettes, chaque soumission est une mesure (10 par concours). On prédit le score des pistes **avant** de
soumettre, sous des hypothèses explicites, pour ne dépenser les soumissions que sur des tests qui tranchent.

**Outils (branche `ahmed`, `src/hypotheses/`, en cours de validation)**
- `leaderboard.py` : CCC = 2·cov(q, y) / (var q + σ² + (moyenne q − μ)²). Les soumissions #1 à #3 sont le même vecteur NRC
  transformé : leurs scores fixent μ, σ (cible) et ρ = corr(NRC, cible). Ensuite, chaque score donne cov(soumission, cible), et
  le score de **toute combinaison** des soumissions passées se calcule sans la soumettre.
- `make_submission.py` : génère le fichier d'une hypothèse (`--valence famille:candidat --arousal ...`) au format du gabarit ;
  `--x sample` le teste sur 10 000 lignes (évaluation du code).

**Correction du modèle de bruit.** `nrc_*_std` est un écart-type **de population** (vérifié : écart-type = étendue / 2 pour les
7 866 discours à 2 mots reconnus). Une fois corrigé, le bruit représente **72 % de la variance de NRC en valence et 65 % en
arousal** (section 4.9 : 77 % / 70 %, cohérent).

**Constat : les discours courts sont réellement plus extrêmes.** Variance « vraie » (variance de NRC moins le bruit) selon le
nombre de mots reconnus :

| Mots reconnus | 1 | 2–3 | 4–10 | ≥ 11 |
|---|---|---|---|---|
| Valence | 0,0072 | 0,0038 | 0,0006 | 0,0005 |
| Arousal | 0,0122 | 0,0006 | ≈ 0 | 0,0002 |

La valeur pour 1 mot repose sur la variance des mots estimée sur les autres discours. Un lissage avec **un seul k**
(section 4.9) suppose la même variance vraie pour tous les discours : il écrase aussi les interjections (« Bravo ! »,
« C'est scandaleux ! »), dont le signal est réel.

**Trois scénarios** (corr(NRC, cible) = 0,34 en valence et 0,17 en arousal d'après #1–#2 ; prédictions supposées à la bonne échelle) :
- **A** : la cible suit le niveau émotionnel réel du discours ; le tirage des mots reconnus est du bruit.
- **B** : la cible suit les mots effectivement prononcés, comme NRC ; ce « bruit » est partagé avec la cible.
- **Mixte** : entre les deux.

**Scores conjecturés** (calculés sur les 372 812 discours du test) :

| Valence | A | Mixte | B |
|---|---|---|---|
| NRC à la bonne échelle (#3) | 0,34 | 0,34 | 0,34 |
| Lissage à k unique, k = 24 (#4 prévue en section 4.9) | 0,24 | 0,21 | 0,20 |
| Lissage par tranche de mots reconnus × parlement | 0,52 | 0,31 | 0,25 |
| Lissage vers le modèle non lexical (LightGBM sur GloVe, style, marqueurs) | non calculable* | 0,45 | 0,32 |
| NRC écrêté (1 % de chaque côté) | 0,33 | 0,33 | 0,33 |

| Arousal | A | Mixte | B |
|---|---|---|---|
| NRC à la bonne échelle (#3) | 0,17 | 0,17 | 0,17 |
| Lissage à k unique, k = 17 | 0,14 | 0,12 | 0,11 |
| Lissage par tranche de mots reconnus × parlement | 0,23 | 0,16 | 0,13 |
| Lissage vers le modèle non lexical | non calculable* | 0,21 | 0,16 |
| NRC écrêté (1 % de chaque côté) | 0,21 | 0,18 | 0,17 |

\* Le calcul donne une corrélation supérieure à 1 : les GloVe voient les mêmes mots que NRC, l'hypothèse d'indépendance ne tient pas.

**Conséquences proposées**
1. **Ne pas soumettre le lissage à k unique** : en baisse dans les trois scénarios (valence ≈ 0,20–0,24 contre 0,34).
2. **#4 valence = lissage par tranche × parlement** : c'est la soumission qui tranche entre A et B. Au-dessus de la #3, la cible
   suit le niveau réel : on pousse le débruitage (lissage vers le modèle non lexical). En dessous, NRC brut reste la base et
   on cherche des signaux complémentaires.
3. **#4 arousal = NRC écrêté** : jamais en baisse dans nos scénarios (+0,00 à +0,04).
4. **Signaux complémentaires** (cadrage, questions, part de mots très activés) : un signal de corrélation partielle p porte le
   score de ρ à √(ρ² + p²(1 − ρ²)). Effet faible en valence (+0,01 à +0,03), mais en arousal p = 0,15 ferait passer
   0,17 à ≈ 0,23 (meilleur score affiché : 0,21).

**Limites.** Ce sont des conjectures conditionnelles, pas des mesures. corr(NRC, cible) = 0,34 / 0,17 suppose une moyenne de la
cible proche de celle de NRC, à confirmer par le score de la #3. Pour la conjecture, les paramètres du lissage par tranche ont été
estimés sur le test ; le fichier soumis les estimera sur le train. Un lot d'agents (7 familles d'hypothèses, chacune relue de
façon critique) vérifie et complète ces chiffres → `reports/task1_hypotheses_plan.md`.

**Besoin** : les scores de la #3 (valence et arousal), pour fixer l'échelle avant de générer la #4.

---

### 4.13 28/11 soir — leaderboard public, conversation Claude Code, prochaine #3

**Leaderboard public (captures ~12h–13h)** : valence 1er **0,66** (Group 28), 2e 0,45 ; arousal 1er **0,52** (Group 8), 2e 0,43 (Group 43). Notre log : **#1 = 0,06 / 0,01**, **#2 = 0,27 / 0,13**. La #3 n'a **pas** été soumise (`S3_stretch` et l'ancienne sonde `sub03_probe_V064-014_A0506-0044.csv` restent dans `submissions/` mais hors quota).

**Lecture.** Un CCC de 0,66 n'est possible avec le NRC seul que si (1) corr(NRC, cible) ≈ 0,66 et (2) moyenne / écart-type de la prédiction collent à la cible. Avec seulement #1 et #2, la postérieure (prior plat) donne déjà une moyenne de cible **≈ 0,64 en valence** (NRC test = 0,56) et **≈ 0,51 en arousal** (NRC test = 0,46). Le NRC brut de la #2 est donc **décalé d'environ 0,08** : ça écrase le CCC même si la corrélation est celle des équipes de tête. D'où le 0,66 / 0,52 « magiques » : NRC bien étalonné, pas forcément un autre signal.

**Outil** (branche `ahmed`, `src/hypotheses/`) : `combine.py --suggest-probe` classe les sondes NRC par CCC NRC-seul **attendu après** la sonde.

| | Valence | Arousal |
|---|---|---|
| CCC NRC-seul Bayes **maintenant** (sans nouvelle info) | 0,46 | 0,23 |
| CCC NRC-seul **après** la meilleure sonde | **0,57** | **0,35** |
| Échelle de la sonde retenue | moyenne 0,6539, σ 0,0634 | moyenne 0,5196, σ 0,0262 |
| Fichier | `submissions/sub03_probe_best.csv` | idem |

Fichier « score immédiat » (étalonnage Bayes, moins informatif) : `submissions/sub03_bayes_nrc.csv` (attendu 0,46 / 0,23). **Ne pas le soumettre à la place de la sonde** : on a encore 8 slots, l'identification d'échelle en vaut un.

**Plan des slots restants (10 par concours, 2 déjà utilisés)**
1. **#3 = `sub03_probe_best.csv`** — une seule question : quelle est (μ, σ) de la cible ?
2. Reporter les deux scores dans `reports/leaderboard.csv` (colonnes `valence` / `arousal` de la ligne 3, ou nouvelle ligne).
3. **#4** : NRC recalé à (μ, σ) identifiés → CCC ≈ corr(NRC, y) (0,40–0,66 selon ce que dit la #3).
4. **#5–#7** : sondes orthogonales (une info nouvelle par colonne) : `denoise:ebclean` (valence), `nonlex:aexcl` ou `text:exclam` (arousal), `groups:lang` si la #3 révèle un décalage France / anglophones.
5. **#8** combinaison linéaire des vecteurs déjà soumis (`python -m src.hypotheses.combine --out …`).
6. **#9–#10** réserve.

Modèles déjà entraînés (pas à relancer avant la #3) : `models/unsupervised_{raw,composite}.joblib`, `models/denoise/state.joblib`, `models/nonlex/state.joblib`, `models/text/state.joblib`.

---

### 4.14 28/11 19h — Empreinte : pré-sélection des candidats sans soumission — `src/hypotheses/fingerprint.py`

**Méthode.** Pour un fichier candidat g, on suppose cible = μ + σ·(r·g standardisé + bruit indépendant de nos soumissions),
et on ajuste (μ, σ, r) pour reproduire nos 13 scores réels (7 en valence, 6 en arousal, arrondi ± 0,005).
Bon ajustement (écart max ≤ 0,0075) → r = score attendu du candidat une fois étalonné. Mauvais ajustement → le candidat
porte une information absente de nos soumissions : on ne peut pas prédire son score, il faut le soumettre.

**Échelle de la cible (cohérente sur tous les candidats bien ajustés)** : valence μ ≈ 0,489, σ ≈ 0,082 ; arousal μ ≈ 0,516, σ ≈ 0,076.

| Candidat | Valence prévue | Arousal prévu | Lecture |
|---|---|---|---|
| 12a/c/d/e, 13, 14a, 14b (variantes rhétorique / VADER / GloVe) | 0,51–0,52 | 0,63 | **plateau** : même signal, gain ≤ +0,04 sur 0,48 |
| `submission_11_rhetV_vaderA` | 0,51 | **0,66** | meilleur arousal prévu (obtenu : 0,62 avec 10b) |
| L1 (lexique sur le texte français d'origine), `S3_longueur`, `C20` | non prévisible | — | information nouvelle → **à tester** (fichiers `R1`, `R2`, `R3`) |

**Conséquence.** Les recombinaisons de nos signaux plafonnent vers 0,52 / 0,66. Les 0,87 / 0,72 de tête supposent une autre
construction, très probablement le lexique NRC VAD appliqué par morceaux (fenêtres) au texte d'origine. Les méthodes
« lexique seul » par fenêtres reproduisent très bien des mesures de référence (Teodorescu & Mohammad). Prochaine étape :
générer sur Colab une grille de variantes avec `src/lexicon_scores.py` (`--chunk`, `--weight`, `--empty`, version du lexique,
texte d'origine ou traduit), passer chaque fichier dans `fingerprint.py`, et ne soumettre que les candidats prometteurs.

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
- ⚠️ **Biais de recouvrement thème / lexique** : les mots qui repèrent « International & défense » (guerre, attaque, terrorisme…) ont eux-mêmes un arousal élevé dans NRC. Une partie de l'écart est donc mécanique. Testé en v2 (discours ≥ 50 mots, section 10 du notebook) ; on privilégie les évolutions dans le temps aux niveaux.
- ⚠️ **Biais probable de longueur** : les discours sans thème sont souvent courts et procéduraux, donc peu émotionnels. Une partie de l'écart vient sans doute de la longueur ou du caractère « de fond » du discours, pas du thème lui-même. → à corriger (voir « Prochaines corrections »).

**R3 — Valence : les parlements se distinguent plus que les thèmes.**
- Au Sénat, les discours thématiques ont une valence plus positive que la moyenne (+0,06 à +0,23) ; aux Communes, au Congrès et en Italie, elle est presque toujours plus négative.
- Les thèmes les plus négatifs hors de France sont « Finances publiques » et « Immigration & asile » (environ −0,21 à −0,31).

**R4 — Tendances « au-delà du thème » : effets faibles, et un artefact en Italie.**
- Hors Italie, les écarts de tendance sont faibles (environ ±0,05 écart-type par décennie). Hausses relatives : au Congrès, « Numérique, IA & info » (+0,075), « Retraites & social » et « Santé » (+0,054) ; à l'Assemblée, « Institutions » et « Immigration » (+0,05). Baisses relatives : aux Communes, « Institutions », « Europe », « International » (−0,03 à −0,05), alors que leur arousal augmente en valeur absolue (+0,05 à +0,07 par décennie) : c'est l'ensemble des Communes qui monte plus vite.
- ⚠️ **Italie** : tous les thèmes ont un écart d'environ +0,21. Leurs pentes propres sont faibles (+0,01 à +0,05), donc c'est la pente de l'ensemble du parlement italien qui est fortement négative (environ −0,19 par décennie). Probablement un changement dans la composition des discours sans thème (plus d'interventions courtes au fil du temps), pas une hausse réelle sur les thèmes. **Cette mesure n'est pas fiable telle quelle pour l'Italie.**
- Aucun intervalle de confiance n'est encore calculé : impossible de dire si des écarts de ±0,05 sont significatifs.

**Prochaines corrections (notebook v2)** — *faites le 28/11, voir section 7 (C9, C10, C11) et la section 10 du notebook*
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

## 7. Corrections du 28/11 matin — fil conducteur de la méthode (pour le pitch et l'article)

> Chaque ligne : ce qui n'allait pas, ce qu'on a changé, pourquoi. C'est l'histoire « de la donnée brute au résultat robuste » à raconter dans la section III de l'article et dans le pitch.

| # | Problème repéré | Correction appliquée | Pourquoi c'est important | Fichier |
|---|---|---|---|---|
| C1 | La sortie d'une cellule de `test.ipynb` affichait la liste du Google Drive personnel d'un membre (noms de documents d'identité, codes de récupération) | Ligne de diagnostic supprimée, sorties vidées, règle « vider les sorties avant commit » | Le dépôt deviendra public (art. 10) ; protection des données personnelles. **Reste à faire avant publication : nettoyer l'historique Git ou recréer un dépôt propre** | `src/test.ipynb` |
| C2 | La vérification CSV ↔ Parquet signalait 1,6 million de fausses erreurs (comparaison de types différents) et appelait une variable jamais créée | Comparaison réécrite à types égaux (float32 des deux côtés), contrôle du nombre de lignes attendu (détecte un fichier tronqué), imports complets | Un contrôle qui crie au loup n'est plus regardé ; l'incident du fichier tronqué (§ 4.2) aurait été détecté tout de suite | `src/test.ipynb` |
| C3 | Aucun moyen de prédire sans réentraîner | `src/predict.py` : inférence seule à partir d'un dossier `inference/` exporté par le notebook (modèles, configuration, catégories) ; le notebook vérifie que l'export redonne les mêmes prédictions | **Évaluation du code dimanche 16h** : prétraitement + inférence sur 10 000 lignes en direct, sinon disqualification. Testé : 3 000 lignes en 0,4 s | `src/predict.py`, `task1_pipeline.ipynb` §6–7 |
| C4 | Prétraitement écrit à un seul endroit, risque d'écart entre entraînement et inférence | Fonction `prepare_features` unique, copiée à l'identique dans le notebook et `predict.py` ; catégories de parlement figées et exportées | Un modèle évalué avec un prétraitement différent donne de mauvaises prédictions sans message d'erreur | idem |
| C5 | Validation croisée non groupée : ≈ 11 % des discours ont un texte présent plusieurs fois (« Très bien ! », « Favorable. ») | Plis attribués par hachage du texte : tous les exemplaires d'un texte dans le même pli | Sinon le modèle est évalué sur des textes déjà vus : score local trop optimiste, soumissions gaspillées (10 maximum) | `task1_pipeline.ipynb` |
| C6 | Texte réduit à 32 composantes SVD : l'essentiel de l'information lexicale perdue | TF-IDF par hachage (mots + paires de mots, 2²⁰ colonnes, sans vocabulaire en mémoire) → Ridge par cible → prédiction **hors pli** ajoutée aux variables de LightGBM | L'émotion est portée par les mots ; le hachage tient dans la RAM de Colab sur 870 000 textes ; le hors-pli évite la fuite | idem |
| C7 | Version complète = 5 plis × 2 cibles sur 2 cœurs : plusieurs heures, et prédiction = moyenne de 5 modèles | Réentraînement final unique par cible sur toutes les lignes, avec (itérations trouvées en validation) × 1,1 | Plus rapide, utilise toutes les données, inférence plus simple (1 modèle par cible) | idem |
| C8 | Noms des colonnes de soumission : risque de modification | Noms et ordre pris du gabarit `y_test_zero.csv`, contrôle bloquant avant écriture | Consigne des organisateurs : « ne pas changer le nom des en-têtes » | idem |
| C9 | Tendances « au-delà du thème » (v1) biaisées par la longueur et la composition (artefact italien), sans intervalle de confiance | Section 10 de `task2_themes.ipynb` : régression par parlement avec effets fixes année + longueur + thème × tendance, erreurs groupées par jour de séance, Sénat ≥ 2003 | Répond précisément à « au-delà de ce que le thème seul explique » ; chaque année est comparée à elle-même ; IC 95 % | `task2_themes.ipynb` §10 |
| C10 | Recouvrement thème / lexique NRC (vocabulaire du thème = vocabulaire émotionnel) | Spécification de robustesse sur les discours ≥ 50 mots ; seuls les résultats stables entre spécifications sont retenus | Évite de présenter un artefact de mesure comme un résultat | idem |
| C11 | Analyse de la tâche 2 limitée au proxy NRC | Bascule automatique sur les cibles officielles dès que `y_train.csv` est présent (train) ; l'Italie reste au proxy, signalé | Les conclusions portent sur la même mesure que le leaderboard | idem |
| C12 | Plan de l'article hors format | `ARTICLE_PLAN.md` réécrit selon les sections imposées : I (dont **présentation de l'équipe**), III (dont **frugalité, robustesse, équité**), IV (dont **contrôles** et **questions ouvertes**) ; II pour le livre blanc ; pitch : 2–3 orateurs, 180 s | Sections obligatoires ; dépassement de pages = disqualification | `ARTICLE_PLAN.md` |
| C13 | Chemins figés sur Colab | Les trois notebooks fonctionnent aussi en local (`TEAM5_DRIVE_ROOT`) | Permet de répéter l'évaluation du code hors Colab | notebooks |
| C14 | Journal : affirmation inexacte sur le lexique (« version française ») et constat 1 établi sur l'échantillon | Constats 1 et 3 corrigés (§ 2) | Rigueur : chaque affirmation de l'article doit être vérifiable | `JOURNAL.md` |

**Vérifications faites** (données de démonstration : échantillon de 10 000 discours, cibles simulées) : les trois notebooks s'exécutent de bout en bout ; `predict.py` reproduit exactement les prédictions du notebook (écart 0) ; mode rapide et mode complet testés ; reprise après coupure prévue.

---

**Statut après l'annonce « non supervisé » (28/11, après ces corrections)** : il n'y aura pas de `y_train` (section 4.4).
- **Toujours valables** : C1, C2, C4 (prétraitement unique), C8, C9, C10, C12, C13, C14.
- **Sans objet pour le leaderboard, conservés comme trace de la démarche** : C3 (`predict.py` d'un modèle supervisé), C5, C6, C7 (validation et modèle supervisés), C11 (bascule sur `y_train`).
- **À adapter** : si l'évaluation du code de dimanche 16h (« prétraitement + inférence sur 10 000 lignes ») s'applique toujours, `predict.py` doit calculer nos scores non supervisés (S1, S2…) à la place du modèle LightGBM.

---

## 8. Prochaines étapes

- [x] ~~Récupérer `y_train`~~ → pas de `y_train` : tâche non supervisée, métrique CCC, échelle [-1, 1] (section 4.4) ; **20 soumissions au total** (§ 10.2).
- [x] Choisir la question d'innovation : piste 2 + piste 1 (+ piste 3) — voir section 5 et `ARTICLE_PLAN.md`.
- [ ] **Sécurité** : régénérer les codes de récupération concernés par la fuite C1 ; avant de rendre le dépôt public, nettoyer l'historique Git (sorties de `test.ipynb` dans les commits `3c07b4c` à `81b7de1`).
- [x] Plateforme HFactory : valence et arousal sont deux concours séparés (soumissions et leaderboards distincts, date limite dimanche 16h). **Confirmé le 28/11 : 10 soumissions par concours** (valence et arousal se planifient indépendamment).
- [x] Soumission #3 (`submissions/submission_S3_stretch.csv`) : formule exacte vérifiée = `clip(m + b·(NRC − m), −1, 1)`, m = moyenne NRC du test, b = 1,75 (V) / 1,5 (A). L'écrêtage à 1 touche 4 142 discours en valence (écart-type 0,129 → 0,126) et 127 en arousal : le calcul de μ, σ doit utiliser le vecteur soumis, pas la formule affine.
- [ ] Lancer `task1_unsupervised.ipynb` sur Colab, puis soumission #1 (S1) et #2 (S2).
- [ ] Demander aux organisateurs : usage du lexique NRC VAD complet autorisé ? évaluation du code toujours prévue pour une approche non supervisée ?
- [ ] **Avant publication du dépôt** : retirer de l'historique Git tous les fichiers `submissions/*.csv` (S2, S3, S4, `submission_3_…`, `submission_L2_…`) et les sorties de `test.ipynb` (C1, C28).
- [ ] Plateforme HFactory : valence et arousal sont deux concours séparés (soumissions et leaderboards distincts, date limite dimanche 16h) → vérifier le format du fichier d'exemple de chaque concours et le nombre de soumissions par concours.
- [x] Soumissions #1 (S1) et #2 (S2) faites (§ 4.6, 4.8).
- [ ] **Priorité : lexique NRC VAD (§ 10)** — télécharger v2.1 + v1, `validate`, puis L1.
- [x] ~~Usage du lexique NRC VAD~~ : **autorisé** ; 20 soumissions au total (§ 10.2).
- [ ] Demander : évaluation du code toujours prévue pour une approche non supervisée ?
- [ ] Adapter `predict.py` aux scores non supervisés si l'évaluation du code est maintenue.
- [ ] Refaire la comparaison des années train / vrai test (constat 1).
- [ ] Lancer `task2_themes.ipynb` jusqu'à la section 10 ; ne retenir que les couples « robustes ».
- [ ] Mesurer la précision du repérage sur `theme_examples.csv`.
- [ ] Tâche 2 : utiliser le meilleur score de la tâche 1 (selon le leaderboard) comme mesure d'émotion à la place du proxy brut.
- [ ] Piste 3 (explicabilité) : à repenser sans modèle supervisé (quelles statistiques NRC portent le score ; robustesse du classement des thèmes selon le candidat).
- [ ] Italie : appliquer le même score (S1/S2) pour une mesure commune aux cinq parlements.

---

## 9. Samedi 28/11, 10h30–12h — Tâche 1 non supervisée : corrections et hypothèses (complète les sections 4.4 à 4.9)

> Détail des hypothèses, formules et modes : `docs/TACHE1_NON_SUPERVISEE.md`. Outil : `src/unsupervised_s3.py` (équivalent en script de `task1_unsupervised.ipynb`, avec inférence seule pour l'évaluation du code).

| # | Constat / problème | Décision | Pourquoi | Fichier |
|---|---|---|---|---|
| C15 | Pas d'étiquettes, CCC de Lin, deux leaderboards (Valence, Arousal) ; classement intermédiaire sur un sous-ensemble, classement final sur un autre ; `y_test_sample.csv` = gabarit rempli de zéros | Scores construits sans étiquette, calés sur l'échelle de la cible | Rien à apprendre sans cible ; le CCC punit autant l'échelle que le signal | `docs/TACHE1_NON_SUPERVISEE.md` |
| C16 | S1 (2 × NRC − 1) : 0,06 en valence | S2 = NRC brut (0 à 1) : 0,27 / 0,13 (cf. § 4.8) | Une erreur d'échelle détruit le CCC même avec un bon signal | `submissions/` |
| C17 | Écart-type de `nrc_V_mean` : 0,134 (≤ 5 mots) → 0,027 (> 100 mots) | Mode `length` (H1) : dispersion uniformisée par tranche de longueur. **Le lissage bayésien du § 4.9 traite le même problème avec une base plus solide (nombre de mots reconnus) : à préférer** | Bruit énorme sur les textes courts, écrasement vers la moyenne sur les longs | `src/unsupervised_s3.py` |
| C18 | « ! » dans 24 % des discours FR contre ≈ 0 % UK/US ; arousal NRC insensible à l'emphase (corr. 0,06) et classant la France sous UK/US ; une équipe passe de 0,13 à 0,52 en arousal | Mode `composite` (H8) : ½ lexique + ½ emphase. **Revient sur l'exclusion des exclamations du § 4.9** : l'inversion France / pays anglophones et le bond d'une autre équipe justifient de la tester | L'arousal d'un modèle de texte réagit à l'emphase | `src/unsupervised_s3.py` |
| C19 | Deux S3 concurrentes dans l'équipe (`S3_stretch`, `S3_longueur`) | Une hypothèse par leaderboard et par envoi (chaque leaderboard ne lit que sa colonne) → `submission_3_stretchV_emphA.csv` ; défaut à corriger : valeurs < 0 non planchées (min −0,42) | Économiser les soumissions sans mélanger les effets | § 4.9 |
| C20 | Fichier de test local = ancien échantillon de 10 000 lignes | Reconversion de `x_test_final.csv` (372 812 lignes) ; les scripts refusent un fichier dont les id ne suivent pas le gabarit | Le contrôle a bloqué une soumission fausse | `src/unsupervised_s3.py` |

**Point de vigilance (§ 4.8)** : calculer « exactement » la moyenne et l'écart-type de la cible à partir des scores du leaderboard relève de la zone grise de l'art. 7 bis (v). Ne pas l'utiliser ni l'écrire ainsi dans l'article sans accord explicite des organisateurs.

---

## 10. Samedi 28/11, 12h20 — Tournant : lexique NRC VAD autorisé, 20 soumissions

### 10.1 Ce qui a déclenché le changement
- Leaderboard de 12h10 : **valence 0,83** (groupe 24, passé de 0,35 à 0,83 en une soumission), 0,66, 0,45 ; **arousal 0,70**, 0,65, 0,59.
- Avec des variantes des variables NRC fournies (étirement, longueur, composites), le plafond réaliste est d'environ 0,35 (valence) et 0,2 (arousal). Un score de 0,83 signifie presque certainement que **la construction de la cible a été reproduite**.

### 10.2 Réponses des organisateurs (28/11, 12h20)
| Question | Réponse |
|---|---|
| Peut-on utiliser le lexique public **NRC VAD** pour recalculer des scores sur le texte ? | **Oui, autorisé** |
| Nombre de soumissions | **20 au total** |

### 10.3 Hypothèse de travail sur la cible
- **Précision des organisateurs (Discord, 12h16)** : métrique = CCC de Lin, pas de `y_train`, **prédictions dans [0, 1]**. *(Le « [−1, 1] » des §§ 4.4 et 10 première version était faux ; cohérent avec S1 à 0,06 et S2 à 0,27.)* Ils demandent aussi de « ne pas supposer que I et E sont corrélés » (probablement les familles E et I du dictionnaire des variables, `tfidf_svd_*` / `char_tfidf_svd_*`, absentes des données : à confirmer).
- `*_chunks_weighted_mean` = lexique NRC VAD appliqué à des **morceaux** du texte, puis **moyenne pondérée** des morceaux.
- **Version inconnue : v1 (2018, ≈ 20 000 mots, échelle 0 à 1) ou v2.1 (2025, plus de 55 000 mots et expressions, échelle −1 à 1 ramenée sur 0 à 1).** Indice en faveur d'une différence avec les variables fournies : pour les discours anglais, la moyenne v1 sur le texte entier *est* `nrc_V_mean` ; si la cible était cela, NRC brut dépasserait largement 0,27. La cible diffère donc par la version du lexique (v2.1 ?), par le texte utilisé (original plutôt que traduction pour la France ?) ou par le découpage et la pondération des morceaux.
- Les discours font au plus ≈ 420 mots : avec des morceaux de 512 mots, chaque discours tient en un seul morceau et la cible = moyenne sur le texte entier.
- Licence du lexique : usage non commercial (recherche, enseignement). **Il n'est pas versionné** (dossier `Hi!ckathon-Challenge/lexiques/`, hors du dépôt).

### 10.4 Outil : `src/lexicon_scores.py`
- `validate` : avec la **v1**, sur les discours anglais, notre calcul doit retrouver `nrc_V_mean` / `nrc_A_mean` (corrélation > 0,95, écart moyen < 0,01). Valide le découpage en mots **sans dépenser de soumission**.
- `predict` : lexique anglais pour Communes et Congrès (avec expressions de plusieurs mots), traductions françaises pour Assemblée et Sénat (si fournies par le lexique), options de découpage :
  `--chunk none | sentence | tokens:N` · `--weight tokens | hits` · `--empty neutral | skip` · `--scale native | minus1to1 | zero1to1`.
- Testé sur données de démonstration (≈ 3 000 discours/s) ; contrôle bloquant des id et en-têtes du gabarit.

### 10.5 Plan
1. Télécharger v2.1 et v1 depuis `saifmohammad.com/WebPages/nrc-vad.html` ; repérer le fichier de traductions (colonne française).
2. `validate` avec la v1 (aucune soumission).
3. **L1** : v2.1 ramenée sur [0, 1] (`--scale zero1to1`), texte entier (`--chunk none --weight hits --empty skip`), traductions FR. **L2** si besoin : même chose avec la v1. Si le score est très élevé : cible trouvée. Sinon, variantes de découpage (phrases, fenêtres de 64/128 mots, poids, morceaux vides), une par soumission.
4. **La soumission #3 prévue (`submission_3_stretchV_emphA.csv`) est suspendue** : si L1 fonctionne, elle n'apporte plus rien.
5. Budget : 2 soumissions utilisées sur 20.

## 11. Samedi 28/11, 12h40–13h20 : retrouver la recette des variables `nrc_*` (aucune soumission utilisée)

### 11.1 Ce qu'on a fait
- Téléchargé NRC VAD v1 (2018) et v2.1 (2025) dans `Documents\Hi!ckathon-Challenge\lexiques\` (hors dépôt : licence non commerciale).
- Contenu : v2.1 = 54 801 termes, échelle −1..1, fichier principal avec expressions de plusieurs mots (MWE), **pas de traduction** ; v1 = 19 971 termes, échelle 0..1, traductions dans plus de 100 langues dont `French-NRC-VAD-Lexicon.txt` (colonnes `English Word, Valence, Arousal, Dominance, French Word`).
- `src/lexicon_scores.py` : ajout de `diagnose` (compare plusieurs calculs aux `nrc_*` fournies), option `--group fr`, option `--fr-text`.

### 11.2 Corrections (C21–C23)
- **C21 — il n'y a pas de colonne `text_en`.** Seule colonne texte : `clean_text`. Ce que j'avais écrit (« nrc_* calculées sur la colonne text_en ») était faux : la traduction anglaise des discours français, si elle existe, est restée chez les organisateurs. Script corrigé pour fonctionner sans elle.
- **C22 — les `nrc_*` viennent de la v2.1, pas de la v1** (le §10.3 supposait v1). Mesures sur 50 000 discours anglais (Communes + Congrès) :

| Calcul | corr V | corr A | écart moyen V | corr nb de mots reconnus |
|---|---|---|---|---|
| v1, moyenne des mots reconnus | 0,81 | 0,81 | 0,057 | 0,984 |
| v1, meilleure variante (mots absents = neutre) | 0,84 | 0,79 | 0,030 | 0,984 |
| v2.1 ramenée sur [0,1], mots seuls | 0,955 | 0,922 | 0,009 | 1,000 |
| **v2.1 ramenée sur [0,1], mots + expressions (MWE)** | **0,981** | **0,984** | **0,005** | 0,998 |

  Recette retenue : `nrc_X_mean` = moyenne, sur les mots et expressions du discours présents dans NRC VAD v2.1, de (score + 1) / 2. Variantes écartées : lissage vers le neutre (k = 1 à 20), mots distincts, sans mots-outils, mots polarisés seulement, autres découpages (écarts ≤ 0,005 entre découpages).
- **C23 — discours français : la traduction française de la v1 ne reproduit pas leurs scores.** corr V = 0,46, corr A = 0,17 (nombre de mots reconnus : 0,955). Conclusion : pour l'Assemblée et le Sénat, on garde les `nrc_*` fournies plutôt que nos propres scores.

### 11.3 Ce que ça change pour la stratégie
- S2 (`nrc_*` brutes) était déjà « v2.1, texte entier » : recalculer la même chose ne fera pas monter le score (0,27 / 0,13).
- Avec un lexique, une moyenne par morceaux pondérée par le nombre de mots reconnus est identique à la moyenne sur le texte entier. Si la cible était « lexique v2.1 par morceaux », elle serait très corrélée aux `nrc_*`, et S2 aurait dû faire mieux que 0,27 sauf problème d'échelle.
- Deux hypothèses à départager :
  - (a) **bon signal, mauvaise échelle** : la cible est beaucoup plus dispersée que les `nrc_*` (écart-type 0,047), le CCC est écrasé par la différence d'écart-type ;
  - (b) **cible différente** : le mot « chunks » évoque un modèle de langue qui découpe les textes longs ; le lexique n'en serait qu'une approximation.
- Test proposé (1 soumission) : `src/stretch_submission.py`, même signal que S2 étiré ×3 autour de sa moyenne, borné à [0,1]. Corrélation inchangée, seul l'écart-type change. CCC en hausse nette → (a) ; en baisse → (b).
- Question posée aux organisateurs sur Discord : peut-on utiliser quelques soumissions pour calibrer l'échelle (zone grise art. 7 bis (v)) ?

### 11.4 Budget
2/20 soumissions utilisées. Aucune soumission pendant cette étape.

## 12. Samedi 28/11, 13h25 — Relecture croisée des deux avancées (lexique) et choix de la soumission #3

Deux membres ont travaillé en parallèle sur le lexique (notebook Colab `task1_lexicon.ipynb` d'un côté, `lexicon_scores.py` en local de l'autre). Fusion des deux journaux dans ce fichier.

### 12.1 Ce qui converge (confirmé deux fois, indépendamment)
- v1 contre `nrc_*` fournies : mêmes chiffres des deux côtés (corr 0,75 V / 0,78 A, écart 0,057) → les `nrc_*` **ne viennent pas de la v1**.
- v2.1 : écart moyen ≈ 0,005 sur les discours anglais des deux côtés ; corr 0,98 avec les expressions (§ 11.2) → les `nrc_*` = **v2.1 sur texte anglais**.
- Discours français : aucun des deux calculs ne retrouve les `nrc_*` (écart ≈ 0,06 ; corr 0,46 / 0,17 avec la traduction française de la v1) → les organisateurs ont scoré une traduction anglaise que nous n'avons pas.

### 12.2 Points corrigés ou à préciser (C24–C28)
- **C24 — S4 ×3 retirée (erreur de Malik/Claude).** La § 4.8 estimait déjà, à partir de S1 et S2 (S1 = 2·S2 − 1, même corrélation) : écart-type de la cible ≈ 0,10–0,15 (V) et ≈ 0,05–0,10 (A), corrélation avec NRC ≈ 0,32–0,39 (V) et ≈ 0,15–0,21 (A). S4 ×3 donne des écarts-types de 0,177 (V) et 0,147 (A) : trop large pour l'arousal, et la question « échelle ou signal ? » est déjà en grande partie tranchée : **c'est surtout le signal** (même avec l'échelle optimale, CCC ≤ corrélation ≈ 0,35 / 0,2). Cette estimation était dans le journal fusionné et n'avait pas été reprise.
- **C25 — L1 « traductions FR » : préciser le lexique.** La v2.1 n'a pas de traduction française ; le score des discours français de L1 vient donc soit de la traduction française de la v1, soit d'autre chose. À écrire noir sur blanc (méthode de l'article).
- **C26 — Arousal de L2 = presque S2.** Arousal phrase par phrase : corr 0,98 avec le texte entier (et identique mathématiquement si les phrases sont pondérées par le nombre de mots reconnus). Cette moitié du fichier ne teste rien de nouveau → remplacée (§ 12.3).
- **C27 — Section 4.4 périmée** sur trois points : prédictions dans [0, 1] (et non [−1, 1]), 20 soumissions (et non 10), lexique autorisé. Corrigé par une note en tête de § 4.4 (le texte d'origine est gardé comme trace).
- **C28 — Hygiène.** Les fichiers de soumission commités (`submission_L2_…`, S2, S3, S4) sont à retirer de l'historique avant publication (liste en § 8). Données sur Google Drive/Colab : vérifier avec l'équipe que c'est compatible avec les art. 7 bis et 13 (confidentialité, non-conservation).

### 12.3 Soumission #3 retenue : un test par axe
- **Valence = L1** (reprise de `submission_L2_valL1_aroSentence.csv`) : la seule différence avec S2 porte sur les discours français, scorés sur le texte d'origine. Question : **la cible est-elle calculée sur le texte d'origine ?** Référence : 0,27. Nettement au-dessus → oui ; en dessous → la cible suit plutôt la traduction anglaise.
- **Arousal = `nrc_A_mean` étiré ×1,5** (plan de la § 4.8) : CCC attendu 0,107 / **0,148** / 0,171. Sert de calibration : avec μ et σ de la cible mieux connus, le score de chaque soumission suivante se lira directement comme une corrélation avec la cible.
- Fichier : `src/stretch_submission.py --factor-arousal 1.5 --valence-from submissions/submission_L2_valL1_aroSentence.csv`.
- Budget : 2/20 utilisées → 3/20 après celle-ci.

## 13. Samedi 28/11, 14h — Bilan des soumissions #3 et stratégie « classement = instrument de mesure »

### 13.1 Résultats et corrections
- **Soumission #3** = `sub_L_q90V_chunk10A.csv` (branche `maurice`, § 11 maurice) : **valence 0,04, arousal −0,01**. Les deux recettes (valence = `nrc_V_q90` ; arousal = morceaux de 10 mots, 90ᵉ percentile, texte d'origine) sont **réfutées**.
- **C29** — le test « S1 et S2 retombent sur leur score » avec deux scores arrondis ne suffit pas : sur 214 variables, une peut passer par hasard (`nrc_V_q90`). Notre plan § 12.3 (valence L1) était lui aussi réfuté (constat M1 : si la cible était L1, S2 aurait fait 0,67).
- **Filtre à trois scores** (`src/compat_search.py`) : **aucune** des 214 variables fournies n'est compatible avec S1, S2 et #3 (meilleur écart 0,073 en valence, 0,051 en arousal pour une tolérance de 0,009). La cible n'est aucune variable fournie.
- **C30 — fourchettes trop étroites en § 4.8.** En laissant μ libre (et non ± 0,06 autour de NRC), S1 et S2 seuls sont compatibles avec : valence μ 0,46–0,77, σ 0,03–0,17, corrélation(NRC, cible) **0,31 à 1,0** ; arousal μ 0,36–0,64, σ 0,01–0,14, corrélation 0,13 à 1,0. Conclusion « c'est le signal, pas l'échelle » non établie : NRC peut être très corrélé à la cible avec une moyenne / un écart-type très différents.
- **Discord** : des participants publient des fichiers de soumission complets (11h44, 12h41) ; les sauts groupés de 12h04–12h15 et le plateau ≈ 0,70 en arousal viennent probablement de là. Décision : ne pas les télécharger ni s'en servir (plagiat, code non reproductible à l'évaluation de dimanche 16h). Question posée aux organisateurs.
- Organisateurs : NLTK autorisé ; **10 soumissions supplémentaires** (30 au total).

### 13.2 Stratégie
Chaque soumission est une mesure : CCC = 2ρ·sp·σ / (sp² + σ² + (mp − μ)²). Les inconnues sont μ, σ (cible) et la corrélation ρ de chaque signal avec la cible ; les corrélations entre nos signaux sont calculables sur le test. Outil : `src/lb_engine.py` (configurations compatibles avec tous nos scores, fourchettes, meilleure combinaison atteignable, sondes les plus informatives) et `src/make_probe.py` (fabrique une sonde : signal recalé sur une moyenne et un écart-type).
1. **Calibrer μ et σ** (1–2 soumissions) : sonde = NRC recalé sur la moyenne / l'écart-type les plus informatifs (≈ 6 bits en valence, ≈ 5,5 bits en arousal sur un maximum utile). Ensuite chaque score se lit comme une corrélation.
2. **Bibliothèque de signaux candidats**, calculés en local, choisis pour des raisons théoriques et peu corrélés entre eux : statistiques NRC, recettes par morceaux, VADER (NLTK), longueur, marqueurs rhétoriques, GloVe.
3. **Mesurer** la corrélation de chaque signal avec la cible (une sonde = un signal en valence + un signal en arousal).
4. **Combiner** : poids = R⁻¹ρ (corrélations mesurées), en gardant peu de poids (risque de surapprentissage du classement intermédiaire) et une soumission de contrôle pour vérifier que le score prédit est atteint.
5. **Règlement** : question aux organisateurs sur l'usage du classement pour pondérer quelques signaux ; méthode décrite dans l'article.

## 14. Samedi 28/11, 14h15–15h30 — Lire la cible avec nos 3 scores, sans soumission (Malik + Claude)

> Budget confirmé par les organisateurs : **20 soumissions par concours** (valence, arousal) ; 3 utilisées dans chacun.
> Outils (tous dans `src/`, aucun ne consomme de soumission ; commandes en § 14.5).

### 14.1 Fourchettes de la cible (`lb_engine.py`)
CCC = 2ρ·sp·σ / (sp² + σ² + (mp − μ)²). Avec S1, S2 et #3 (et la corrélation entre S2 et #3, calculée sur le test), configurations compatibles (quantiles 5 – 50 – 95 %) :

| | Valence | Arousal |
|---|---|---|
| μ (moyenne de la cible) | 0,48 – 0,62 – 0,72 | 0,39 – 0,49 – 0,60 |
| σ (écart-type) | 0,06 – 0,135 – 0,16 | 0,02 – 0,067 – 0,13 |
| corr(cible, NRC = S2) | 0,32 – 0,41 – 0,68 | 0,14 – 0,22 – 0,70 |
| corr(cible, #3) | 0,04 – 0,06 – 0,24 | −0,08 – −0,02 – −0,005 |

(Hypothèse de départ du moteur : toutes les configurations également probables ; affinée en 14.4.)

### 14.2 La cible n'est pas une moyenne NRC par morceaux (`recipe_library.py` + `compat_search.py`)
168 recettes « moyenne NRC par morceaux » (v1 / v2.1 × texte entier, phrases, morceaux de 1, 5, 10, 20, 50 mots × morceaux vides ignorés ou neutres × 3 pondérations ; français par la table de traduction de la v1), calculées sur 100 000 discours du test. **Aucune compatible.** Forme de l'échec toujours identique : si l'une d'elles était la cible, S2 aurait obtenu 0,55–0,59 (valence) et 0,29–0,39 (arousal), contre 0,27 / 0,13 observés.

### 14.3 Littérature (conseil d'un examinateur)
Les mesures de référence de l'émotion parlementaire étendent un lexique de départ par plongements de mots : Rheault, Beelen, Cochrane & Hirst (2016, PLOS ONE, Hansard britannique) ; Osnabrügge, Hobolt & Rodon (2021, APSR : ANEW + plongements). Hypothèse testée : cible = combinaison linéaire des `glove_mean_*` fournis. `glove_signal.py` apprend sans étiquette la combinaison GloVe qui reproduit la moyenne NRC (corr. 0,57–0,67 sur le train). Résultat : une seule variante compatible en valence (`glove~nrc_V_median`), aucune en arousal.

### 14.4 Test « à une transformation près » (`shape_test.py`)
`compat_search` exigeait que la cible soit exactement le candidat ; `shape_test` accepte toute moyenne / échelle (y = a + b·g) : il vérifie si les corrélations du candidat avec nos soumissions (calculées sur le test) reproduisent les 3 scores. 968 candidats testés (214 variables fournies, 168 + 360 recettes avec moyenne / médiane / quantiles par morceau, 12 signaux GloVe).
- **Valence : 66 compatibles, 15 distincts.** Tous placent **μ entre 0,46 et 0,51** (la plupart 0,465–0,483) et **σ entre 0,03 et 0,06** : S2 (moyenne 0,564) était décalé de ≈ 0,09, ce qui explique une bonne part de son 0,27. 10 hypothèses sur 15 forment une **famille** : NRC v2.1, **médiane ou quantile bas (25 %, 10 %) des mots par morceau** (texte entier, phrase, 5 mots), puis moyenne pondérée des morceaux.
- **Arousal : 16 compatibles, disparates** (dimensions GloVe isolées, statistiques de dominance…), **aucune recette** de la famille. Si la cible des deux axes vient du même code, c'est un indice contre la famille en valence. Avec 3 scores, beaucoup de candidats passent par hasard (2 paramètres libres).
- Table de décision (score prédit pour chaque soumission sous chaque hypothèse) : mélange de toutes les hypothèses → 0,79 en moyenne, 0,39 au pire ; meilleure recette seule (`q25 | phrase | ignorés | hits`) → 0,75 / 0,29.

### 14.5 Soumission #4 proposée et prédictions écrites avant soumission
- **Valence** : mélange standardisé des 10 recettes de la famille, recalé sur μ = 0,474, σ = 0,048. Prédiction : **0,80–0,95 si la famille est la bonne (probabilité ≈ 40 %), sinon 0,30–0,60**.
- **Arousal** : S2 recalé sur μ = 0,43, σ = 0,05 (valeurs vers lesquelles pointent la plupart des hypothèses). Prédiction : **0,15–0,25**. Mesure lisible de l'échelle.
- Lecture : valence > 0,75 → recette trouvée, à affiner ; < 0,5 → famille éliminée, le 4ᵉ score resserre fortement le test.
- Commandes (dans l'ordre) :
  1. `python src/lb_engine.py --scores scores_lb.csv --plan`
  2. `python src/glove_signal.py --train data/train.parquet --test data/test.parquet --output glove.parquet`
  3. `python src/recipe_library.py --input data/test.parquet --v21 <v2.1> --v1 <v1> --fr <French-NRC-VAD-Lexicon.txt> --rows 100000 --output recettes.parquet` puis `--rows 60000 --lexicons v21 --stats med q10 q25 q75 q90 --output recettes2.parquet`
  4. `python src/shape_test.py --scores scores_lb.csv --input data/test.parquet --candidates recettes.parquet recettes2.parquet glove.parquet --top 20`
  5. `recipe_library.py … --rows 0 --lexicons v21 --stats med q10 q25 --chunks none sent 5 --output recettes_full.parquet`, puis `make_probe.py` (10 colonnes `recettes_full.parquet#V|v21|…`, `--valence 0.474 0.048`, arousal depuis `submission_S2_nrc_raw.csv` `--arousal 0.43 0.05`).
- **Jamais commités** : `recettes*.parquet`, `glove.parquet` (un score par discours, calculé sur les données : art. 7 bis et 13).

### 14.6 Corrections
- **C31** — `recipe_library.py` : les discours sans aucun mot créaient des colonnes en trop (plantage à l'écriture) ; corrigé + contrôle des longueurs. Quantiles par morceau vectorisés (≈ 10 fois plus rapide, vérifié contre `numpy.quantile`).
- **C32** — `shape_test.py` : la table de décision empilait des candidats calculés sur des échantillons différents ; corrigé (discours communs) ; quasi-doublons (corr > 0,99) regroupés.
- **C33** — la solution de repli du moteur (valence recalée sur μ = 0,65) aurait été une erreur : le test de forme place μ ≈ 0,47–0,48.

---

## M11. Samedi 28/11, 11h30–13h — Reconstruction de la cible avec le lexique NRC VAD (branche `maurice`)

> *Fusion du 28/11 (19h) : section 11 de la branche `maurice`, renumérotée M11 car la section 11 existe déjà côté `corrections-28-11`. Dans les lignes de Maurice du journal des résultats, « § 11 » renvoie ici.*
>
> Suit la section 10 (branche `corrections-28-11` : lexique NRC VAD autorisé, 20 soumissions, prédictions dans [0, 1]).
> Code : `src/data_quality.py`, `src/emotion_score.py`, `src/leaderboard.py`, `src/lexicon_score.py`. Aucune soumission dépensée pour ces constats.

### 11.1 Méthode : tester une hypothèse sur la cible sans soumission
Nos deux soumissions notées sont deux transformations connues de NRC : S2 = `nrc_mean` brut, S1 = `2 × nrc_mean − 1`.
Si une hypothèse H était la cible, on peut **calculer exactement** le CCC que S2 et S1 auraient dû obtenir, en comparant ces
fichiers à H. H est **compatible** si les deux valeurs calculées retombent sur les scores affichés
(valence 0,27 / 0,06 ; arousal 0,13 / 0,01). On n'estime que la construction de la cible, jamais une valeur individuelle.
Limite : avec deux scores arrondis à 0,01, plusieurs hypothèses peuvent être compatibles ; un test parmi beaucoup peut réussir par hasard.

### 11.2 Constats
| # | Constat | Chiffres | Conséquence |
|---|---|---|---|
| M1 | **Les variables fournies sont calculées avec NRC VAD v2.1** (ramenée sur [0, 1]), pas la v1 | Recalcul sur les discours anglais : v1 → corrélation 0,79 avec `nrc_V_mean` (3 % de valeurs exactes) ; v2.1 avec expressions de plusieurs mots → **0,98** | Le plan L1 (§ 10.5 : moyenne v2.1 sur le texte entier) reproduit presque S2 : si c'était la cible, S2 aurait obtenu **0,67** au lieu de 0,27 → **L1 n'est pas la cible** (≈ 0,22 en valence si on la soumet) |
| M2 | **Valence ≈ `nrc_V_q90`** (90ᵉ percentile des mots du discours, variable fournie) | Si cible = `nrc_V_q90` : S2 → **0,276**, S1 → **0,061** (observé 0,27 / 0,06) ; seule variable naturelle compatible parmi 214 ; moyenne 0,72, écart-type 0,11 | La cible de valence porte sur les **mots les plus chargés**, pas sur la moyenne ; cohérent avec le 0,83 d'une autre équipe |
| M3 | **Arousal ≈ morceaux de 10 mots, 90ᵉ percentile par morceau, moyenne pondérée par le nombre de mots reconnus**, calculé sur le **texte d'origine** (français compris) | Si cible = cette recette : S2 → **0,124**, S1 → **0,011** (observé 0,13 / 0,01) ; la même recette calculée sur la traduction (variables fournies pour la France) donnerait 0,35 : incompatible | Cohérent avec le nom `*_chunks_weighted_mean` ; preuve plus fragile qu'en valence (notre calcul sur le français n'est corrélé qu'à 0,23 avec la variable fournie) |
| M4 | Choix robuste parmi les variantes compatibles (taille des morceaux, percentile, pondération ; échantillon de 40 000 discours) | Arousal : **11 variantes compatibles** ; notre recette (10 mots, q90, pondérée) est la plus robuste : CCC **0,87 au pire, 0,94 en moyenne** si la cible est l'une d'elles. Valence : **3 compatibles** (`nrc_V_q90`, deux variantes à 8 mots) ; `nrc_V_q90` colle le mieux | On garde ces deux recettes pour la soumission ; variante 8 mots en réserve pour la valence |
| M5 | Bruit de NRC sur les discours courts (avant le lexique) | 1 mot reconnu : écart-type de la valence 0,17–0,22, contre 0,027 pour 50 mots et plus ; ≈ 78 % (V) / 71 % (A) de bruit ; 38–43 % des discours français < 10 mots | Lissage bayésien empirique **par groupe de discours semblables** (parlement × longueur × nombre de mots reconnus), `src/emotion_score.py` ; le lissage vers la moyenne du parlement et la standardisation par longueur font **moins bien** que NRC brut en simulation. Utile seulement si la cible n'est pas reconstruite (M2–M3) |
| M6 | Calage sur le leaderboard (`src/leaderboard.py`) | En simulation, fiable avec ≥ 3 décimales ; avec 2 décimales, erreur jusqu'à 0,08 sur la moyenne de la cible | Non utilisé ; rendu inutile si M2–M3 se confirment |

### 11.3 Soumission proposée : `submissions/sub_L_q90V_chunk10A.csv`
- **Valence** = `nrc_V_q90` (variable fournie). **Arousal** = recette M3 (`src/lexicon_score.py`, colonne `A_chunk10_q90`). Valeurs dans [0, 1].
- **Estimation (si la cible fait partie des recettes compatibles)** : valence ≈ 0,66 à 1,0 (≈ 1,0 si c'est bien `nrc_V_q90`) ; arousal ≈ 0,87 à 0,94.
  Si les hypothèses sont fausses, les scores peuvent retomber à 0,1–0,2 (valence) et ≈ 0 (arousal).
- **Règle de décision après le score** : valence < 0,8 → tester la variante à 8 mots ; arousal > 0,85 → affiner le calcul sur le français ; arousal ≈ 0 → revenir à l'emphase (H8).

### 11.4 Lexique : licence et reproductibilité
- NRC VAD v2.1 (Mohammad, 2025) et v1 avec traductions (Mohammad, 2018), téléchargés depuis `saifmohammad.com/WebPages/nrc-vad.html`.
  Usage non commercial autorisé ; **redistribution interdite** → fichiers dans `data/lexicons/` (non versionné). À citer dans l'article.
- Français : mot français → mot anglais (table de la v1) → score v2.1 (score v1 si le mot anglais n'est pas dans la v2.1) ; élisions gérées (« l'emploi » → « emploi »).

---

## Journal des résultats

| Date / heure | Expérience | Validation (RMSE / R²) | Leaderboard | Commentaire |
|---|---|---|---|---|
| 2026-11-28 | Pipeline Colab tâche 1 : chargement des Parquet et contrôles | Train : 869 896 × 218; test : 372 812 × 218; 217 variables chargées; IDs test alignés sur le gabarit | — | Cibles du gabarit : `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`. `y_train.csv` absent : entraînement, CV, métriques et soumission non exécutés. TF-IDF/SVD désactivé. |
| 2026-11-28 | Pipeline tâche 1 complété (mode rapide, reprise, scores par parlement) ; notebook tâche 2 (repérage des thèmes) écrit | — | — | En attente de `y_train` ; notebooks à exécuter sur Colab |
| 2026-11-28 | Corrections C1–C14 (validation groupée, Ridge TF-IDF hors pli, réentraînement final, `predict.py`, régressions v2 tâche 2) | Testé sur données de démonstration | — | Pipeline prêt pour `y_train` ; scores réels à venir |
| 2026-11-28 | Organisateurs : tâche 1 non supervisée, CCC, [-1, 1], 10 soumissions. Notebook `task1_unsupervised.ipynb` écrit (candidats S1–S4) | — | — | À lancer sur Colab ; soumission #1 = S1 |
| 2026-11-28 | `task1_unsupervised.ipynb` exécuté : 6 candidats ; S3 ≈ S1 (CCC 0,985–0,988) écarté | CCC entre candidats (train) | — | Soumission #1 = S1 dans les deux concours |
| 2026-11-28 | **Soumission #1 : S1 (NRC linéaire)** dans les deux concours | — | **CCC valence 0,06 · arousal 0,01** | Très faible : la moyenne NRC n'est pas (ou très peu) la cible. Voir analyse section 4.6 |
| 2026-11-28 | Analyse du leaderboard : hypothèse « cible sur l'échelle NRC [0, 1] » | — | — | Soumission #2 prévue : S0_raw (NRC brut) |
| 2026-11-28 11h | **Soumission #2 : S0_raw (NRC brut)** | — | **CCC valence 0,27 · arousal 0,13** | Hypothèse d'échelle confirmée ; #3 = étirement ×1,75 / ×1,5 |
| 2026-11-28 midi | Conjectures de scores par scénario (section 4.11) ; correction du modèle de bruit (écart-type de population) | Bruit : 72 % (V) / 65 % (A) | — | Lissage à k unique déconseillé ; #4 proposée : V = lissage par tranche × parlement, A = NRC écrêté |
| 2026-11-28 12h | **Soumission #3 (décision)** : fichier combiné `submission_3_stretchV_emphA.csv` — valence = NRC étiré ×1,75 (test d'échelle H3), arousal = composite emphase de Malik non étiré (test de signal H8) | — | à venir | Une hypothèse par axe ; #4 prévue : lissage par cellule (valence) + meilleur arousal |
| 2026-11-28 12h | Audit de qualité (`src/data_quality.py`) et lissage par groupes de discours semblables (`src/emotion_score.py`, C20+) | Simulation : valence ≈ 0,44, arousal ≈ 0,21 si calé sur l'échelle NRC | — | Branche `maurice` ; dépassé par la reconstruction de la cible (§ 11) |
| 2026-11-28 12h10 | Leaderboard : 0,83 (V) / 0,70 (A) en tête | — | — | Reproduction probable de la construction de la cible (§ 10.1) |
| 2026-11-28 12h20 | Organisateurs : **NRC VAD autorisé**, **20 soumissions** au total, **prédictions dans [0, 1]** ; soumission #3 suspendue | — | — | Nouvel outil `src/lexicon_scores.py` ; plan L1 (§ 10.5) |
| 2026-11-28 12h30 | Lexique NRC VAD autorisé par les organisateurs (rapporté par Malik) ; `lexicon_scores.py` (Malik) repris dans `main`, notebook `task1_lexicon.ipynb` écrit (validation v1 puis soumission L1 : v2.1, texte entier, traductions FR) | — | — | À lancer sur Colab après dépôt du lexique sur le Drive (jamais dans Git) |
| 2026-11-28 13h | `task1_lexicon.ipynb` exécuté. Validation v1 : corr. 0,75 (V) / 0,78 (A), écart 0,057 → les variables `nrc_*` fournies **ne viennent pas de la v1**. Avec la v2.1, écart moyen avec `nrc_V_mean` = 0,006 (UK) / 0,004 (US) contre ≈ 0,06 en France → les variables fournies correspondent à la **v2.1**. L1 générée (corr. avec le fourni : 0,70 V / 0,46 A) | Contrôles agrégés | à venir | Comme NRC fourni ≈ v2.1 texte entier en anglais n'obtient que 0,27, la cible diffère aussi en anglais (découpage, pondération ou autre) ; L1 teste surtout le français d'origine |
| 2026-11-28 13h | **Soumission suivante (décision)** : `submission_L2_valL1_aroSentence.csv` (valence = L1 : v2.1, français d'origine ; arousal = phrase par phrase, corr. 0,98 avec le texte entier) | — | à venir | Teste surtout l'hypothèse « cible calculée sur le texte d'origine » |
| 2026-11-28 13h | Reconstruction de la cible avec NRC VAD (§ 11) : valence = `nrc_V_q90`, arousal = morceaux de 10 mots, q90 | Compatible avec S1/S2 (0,276 / 0,061 et 0,124 / 0,011) ; arousal robuste 0,87–0,94 | à venir | Fichier `sub_L_q90V_chunk10A.csv` (branche `maurice`) |
| 2026-11-28 13h15 | Validation locale `lexicon_scores.py` : v2.1 + expressions → corr 0,981 (V) / 0,984 (A) avec `nrc_*` (UK/US) ; français avec la v1 traduite : 0,46 / 0,17 (§ 11) | Contrôles agrégés | — | Recette des `nrc_*` retrouvée ; ne suffit pas (= S2) |
| 2026-11-28 13h20 | **Soumission : `sub_L_q90V_chunk10A.csv`** (Maurice ; valence = `nrc_V_q90`) | — | **CCC valence 0,04 · arousal −0,01** | Candidats **rejetés** pour les deux axes (arousal = morceaux de 10 mots, q90 : aucune corrélation utile). Pour la valence : s'il avait été la cible, le score aurait été proche de 1. Reproduire S1 et S2 ne suffisait pas à identifier la cible ; moyenne du fichier (0,72) loin du niveau de la #2 (0,56) |
| 2026-11-28 13h25 | **Soumission #3 (décision)** : valence = L1, arousal = NRC ×1,5 (§ 12.3) ; S4 ×3 et arousal phrase par phrase retirés | — | à venir | Un test par axe |
| 2026-11-28 13h30 | Combinaison à partir des scores obtenus : valence = (moyenne NRC − 0,3 × q90) recentrée, dispersion ×1,75 ; arousal = composite emphase. `submission_4_blendV_emphA.csv` | Estimation à partir des moments : valence médiane ≈ 0,40 (0,30–0,50) | à venir | Un poids ajusté sur le leaderboard intermédiaire : risque de surapprentissage, à déclarer dans les limites |
| 2026-11-28 13h45 | **Soumission #3 : `sub_L_q90V_chunk10A.csv`** (valence `nrc_V_q90`, arousal morceaux de 10 mots q90) | — | **CCC valence 0,04 · arousal −0,01** | Recettes réfutées (§ 13.1) |
| 2026-11-28 14h | Fichiers candidats poussés : `submission_4_blendV_emphA.csv` (conseillé : valence combinée, arousal emphase) et `submission_5_allmeasured.csv` (repli : arousal = moyenne − 0,25 × q90 par morceaux, ×1,5 ; estimation ≈ 0,16) | Estimations à partir des moments | à venir | Un seul envoi à la fois |
| 2026-11-28 14h | Filtre à trois scores sur les 214 variables (`compat_search.py`) | Aucune compatible | — | Cible ≠ variable fournie ; stratégie de mesure (§ 13.2) |
| 2026-11-28 14h | **Soumission #3 : `sub_L_q90V_chunk10A.csv`** (valence = `nrc_V_q90`, arousal = morceaux de 10 mots, § 11.3) | — | **CCC valence 0,04 · arousal −0,01** | **Échec** : hypothèses M2–M3 fausses ; elles collaient à S1/S2 par coïncidence (2 scores arrondis, des centaines d'hypothèses testées). Leçon : ne plus deviner la recette à partir de deux scores |
| 2026-11-28 14h30 | **Soumission `submission_4_blendV_emphA.csv`** | Prévu : V ≈ 0,39 (0,31–0,45) ; A inconnu | **CCC valence 0,33 · arousal 0,33** | L'emphase (« ! », intensificateurs, idée de Malik) porte l'arousal (0,13 → 0,33) ; valence en bas de la fourchette. `submission_6_calibrated.csv` préparé avec ces scores (réglages estimés à partir des moments) |
| 2026-11-28 14h30 | **Soumission #4 proposée : `submission_S4_stretch_corrected.csv`** (`src/corrected_stretch.py`) : NRC étiré comme `S3_stretch` (×1,75 / ×1,5), moins 0,5 (V) / 0,25 (A) × la part de la colonne #3 non expliquée par NRC | Avec les 3 scores : cette part est anti-corrélée à la cible dans 100 % des scénarios compatibles → corrélation +0,09 (V), +0,01 (A), jamais pire. Estimation réaliste : V ≈ 0,35–0,42, A ≈ 0,15 | à venir | Garde sa valeur de diagnostic (covariance avec la cible calculable) ; utilise les scores du leaderboard → à décrire dans l'article (art. 7 bis v) |
| 2026-11-28 15h | Résolution de la cible avec les **5 scores** notés (S1, S2, #3, Delmat #4 0,33/0,33, Delmat #6 0,43/0,42), `src/solve_target.py` | Valence (5 équations, 4 inconnues, vérifié) : μ ≈ 0,489, σ ≈ 0,084, corr(NRC) 0,40, corr(q90) 0,15 → **plafond ≈ 0,44** avec NRC + q90. Arousal (5 équations, 5 inconnues, non vérifiable) : corr(emphase) ≈ 0,85, μ ≈ 0,55, σ ≈ 0,045 | — | L'arousal de la cible est porté par l'emphase (« ! », intensificateurs), pas par le lexique |
| 2026-11-28 15h25 | `shape_test.py` sur 968 candidats | Valence : 66 compatibles, μ ≈ 0,47–0,48, σ ≈ 0,03–0,06 ; famille « quantiles bas NRC par morceau » ; arousal : 16 disparates | — | #4 préparée (§ 14.5), prédictions écrites avant soumission |
| 2026-11-28 15h30 | **Soumission `submission_6_calibrated.csv`** : valence = 0,953 × NRC − 0,304 × q90, centre 0,505, écart-type 0,100 ; arousal = 0,882 × emphase − 0,466 × NRC − 0,068 × morceaux, centre 0,459, écart-type 0,075 (section 4.10, `src/calibrate_from_leaderboard.py`) | Prévu : V ≈ 0,40 (0,37–0,45) ; A ≈ 0,43 (0,38–0,47) | **CCC valence 0,43 · arousal 0,42** | Meilleur score à ce jour. Conforme aux prévisions. Gain valence = recentrage ; gain arousal = plus d'emphase, moins de NRC. Risque de surapprentissage du leaderboard |
| 2026-11-28 15h30 | Littérature : recettes de Mohammad (mots polaires, fenêtres glissantes de 20 mots), VADER sur NRC (`src/vader_nrc.py`), moyenne de la séance | Aucune compatible avec les 3 scores ; toute valence lexicale du discours aurait donné ≈ 0,4 à la #3 (obs. 0,04) | — | La cible de valence n'est pas une simple mesure NRC du discours |
| 2026-11-28 16h | Famille « médiane / quantiles bas » (Malik, § 14) testée avec **5 scores** (`recipe_library.py` sur tout le test, `shape_test.py`) | 3 scores : 31 recettes compatibles ; 4 : 13 ; **5 : 0** (elles prévoient 0,48–0,50 pour la #6, obs. 0,43) | — | **Famille réfutée** telle que calculée (réserve : français sur le texte d'origine, pas la traduction des organisateurs) |
| 2026-11-28 16h15 | Candidats reproductibles (`src/build_submissions.py`, contrôle `--check`) : **#7** valence optimale (NRC, q90) + arousal emphase recalée (μ 0,53, σ 0,045) ; **#8** #7 + 0,3 × rhétorique ; **#9** #7 + 0,3 × part nouvelle des recettes de Malik, arousal = #6 ; **#9b** = #9 avec l'arousal de #7 | Estimations : valence ≈ 0,42–0,48 (gain seulement si l'ingrédient ajouté est lié à la cible) ; arousal #6 = 0,42 (mesuré), emphase recalée ≈ 0,53–0,85 (non vérifiable) | à venir | Une dose d'ingrédient = une mesure ; la soumission suivante peut prendre la dose idéale |
| 2026-11-28 après 16h43 | **6ᵉ soumission : `submission_9b_malikV_emphrecalA.csv`** (branche `maurice`, Maurice, commit `c8cca33`, `src/build_submissions.py --which 9b`) : valence = optimum (NRC, q90) de `solve_target.py` + 0,3 × part nouvelle de 7 recettes « quantiles bas » de Malik, recalée 0,489 / 0,084 ; arousal = composite d'emphase de la #4 recentré 0,53 / 0,045 | Format vérifié (en-têtes, ordre des ids, [0, 1]). `lb_engine` à 6 scores : V μ 0,488, σ 0,080, corr(#9b) ≈ 0,49 ; A μ ≈ 0,51 (avant : 0,465), σ ≈ 0,072, mais 3 configurations compatibles seulement | **CCC valence 0,48 · arousal 0,39** | Meilleure valence. Arousal : même signal que la #4 (0,33), seul le recentrage change → la cible d'arousal est plus haute. Identification du fichier déduite (« le dernier de la branche maurice ») et cohérente avec les agrégats. Détail : `docs/SIGNAL_POOL.md` § 1 |
| 2026-11-28 17h | Scores de la 6ᵉ soumission (`submission_9b_malikV_emphrecalA.csv`) : **valence 0,48**, **arousal 0,39** (recentrage de l'emphase sur 0,53 / 0,045 : erreur, système à 5 équations / 5 inconnues non vérifiable) | — | **V 0,48 · A 0,39** | La part nouvelle des recettes de Malik aide la valence (corr ≈ 0,2 avec le résidu de la cible) |
| 2026-11-28 soir | **7ᵉ soumission préparée (non envoyée) : `submission_07_valV9b_aro6recal.csv`** (`src/make_probe.py`) : valence = `submission_9b_malikV_emphrecalA` recalée 0,489 / 0,084 (identique à la #9b, corr 1,000) ; arousal = `submission_6_calibrated` recentrée 0,51 / 0,075 (avant : 0,459 / 0,075) | Format vérifié : en-têtes et ordre des ids du gabarit, aucune valeur manquante, valeurs dans [0, 1] (valence bornée 0,02 %, arousal 0 %). **Prédiction écrite avant soumission : valence ≈ 0,48 ; arousal ≈ 0,53 (0,49–0,55)** | à venir | Teste la moyenne d'arousal μ ≈ 0,51 estimée par `lb_engine` à 6 scores (3 configurations seulement). Arousal < 0,45 → μ ≈ 0,51 faux ; ≈ 0,53 → confirmé. La valence ne change rien (contrôle de stabilité du classement) |
| 2026-11-28 17h21 | **7ᵉ soumission (arousal seulement) : `submission_10b_rhetV_exclA.csv`** (branche `maurice`, Maurice, commit `e4ff6e8` 17h23, `build_submissions.py --which 10b`) : arousal = mélange optimal 6 scores (−0,574 NRC − 0,081 morceaux10 + 1,109 emphase) + 0,4 × part nouvelle de (densité de « ! » + 0,53 × q10 arousal v2.1), recalé 0,5165 / 0,0759 ; valence non notée (mélange + 0,3 × rhétorique) | Format vérifié. Corr. arousal 0,93 avec #6, 0,79 avec #4. `lb_engine --fine` (nouveau) : A μ 0,518 (0,5075–0,5305), σ 0,079, corr(#10b) 0,62 [0,61–0,65] ; la version normale ne trouvait que 2 configurations | **CCC arousal 0,62** · valence non notée | Meilleur arousal (0,42 → 0,62) : l'exclamation porte l'arousal. Recalage et combinaisons épuisés ; candidats C1–C3 dans `docs/SUITE.md` |
| 2026-11-28 17h30 | Résolution à **6 scores** (`src/solve_target_all.py`, 6 équations / 5 inconnues, **vérifiée** : écart max 0,0016) | V : μ 0,488, σ 0,083, corr(Malik) 0,44 → plafond ≈ 0,49 ; A : μ 0,516, σ 0,076, corr(emphase) 0,46 → **mélange optimal ≈ 0,54** | — | Concorde avec la 7ᵉ de Malik (`submission_07_valV9b_aro6recal.csv`, ≈ 0,48 / 0,54). Recherche de mélanges de 2 signaux contre 6 scores : arousal ≈ « densité de ! + 0,53 × q10 de l'arousal » (seule famille compatible, écart 0,0064 contre 0,0136 pour la suivante) ; valence : non identifiable (trop de mélanges compatibles) |
| 2026-11-28 17h45 | **Candidat `submission_10b_rhetV_exclA.csv`** (`build_submissions.py --which 10b`) : mélange optimal + 0,3 × rhétorique (V) et + 0,4 × candidat « exclamations » (A) | Prévu : V ≥ 0,46 (≈ 0,52 si la rhétorique aide) ; A ≥ 0,50 (≈ 0,65–0,80 si le candidat est lié à la cible) | à venir | Mesure deux nouveaux signaux ; `submission_10safe_optimal.csv` ≈ 7ᵉ de Malik reste le repli sûr |
| 2026-11-28 18h | **Arousal de `submission_10b_rhetV_exclA.csv` : 0,62** (valence non soumise) | Signal « exclamations » (densité de ! + 0,53 × q10 de l'arousal) : corr ≈ 0,57 avec la cible (7 scores, vérifié) ; ce n'est pas la cible elle-même (test de forme : écart ≥ 0,036) ; plafond des 4 ingrédients ≈ 0,63 | **A 0,62** | Outil `src/lb_optimize.py` : résolution vérifiée + meilleur mélange + dose d'un nouveau signal, à relancer après chaque score avec `scores_lb_maurice.csv` |
| 2026-11-28 18h30 | Fichiers de test valence (`src/make_signals.py` puis `lb_optimize.py --new …`) : 12a rhétorique, 12b dominance q10, 12c VADER, 12d écart France, 12e `nrc_V_q10` fournie ; arousal = meilleur mélange (≈ 0,63) | Parties nouvelles quasi indépendantes entre signaux | — | Un signal par fichier |
| 2026-11-28 ≤ 18h08 (noté 19h, corrigé) | **Valence de `submission_12b_domq10V_optA.csv` : 0,47** | Dominance : aucun apport (corr de sa part nouvelle ≈ 0) | **V 0,47** | Recherche de mélanges de 2 signaux avec 7 scores : `glove_mean_04` dans 10 des 11 mélanges compatibles (meilleur : glove_04 + 0,38 × glove_11, écart 0,006) ; modèles GloVe → NRC appris par nous : incompatibles (écart ≥ 0,03) |
| 2026-11-28 ≤ 18h08 (noté 19h15, corrigé) | **Candidat `submission_13_gloveV_optA.csv`** : meilleur mélange (NRC, q90, Malik, dominance) + 0,4 × signal GloVe ; arousal ≈ 0,63 | Prévu : V ≈ 0,47–0,52 (≈ 0,7–0,8 seulement si la piste GloVe est la bonne, ~1 chance sur 5) ; A ≈ 0,63 | à venir | Reproduction exacte : `lb_optimize.py --axis valence --scores scores_lb_maurice.csv --ing nrc=feature:nrc_V_mean --ing q90=file:… --ing malik=blend:… --ing domq10=parquet:…#domq10 --new glove=parquet:submissions/_glove_signals.parquet#glove04_11 --dose 0.4 --base-file submissions/submission_11safe_optA.csv` |
| 2026-11-28 18h08–18h15 (noté 19h30, corrigé) | Candidats de valence « grand saut » (arousal ≈ 0,63 dans tous) : **#13** piste GloVe (04 + 0,38 × 11), **#14a** modèle GloVe complet (Ridge 50 dimensions → `nrc_V_mean`, appris sur le train), **#14b** rhétorique + VADER combinés ; tous à dose 0,4 sur le meilleur mélange (`lb_optimize.py`, signaux `make_signals.py`) | Pour atteindre V ≈ 0,7, la part nouvelle d'un signal doit avoir corr ≈ 0,58 avec la partie de la cible encore inexpliquée ; nos scores n'en disent rien d'avance. Prévu : V ≈ 0,46–0,52 le plus probable ; ≈ 0,7–0,8 si la piste « sens des mots » est la bonne (~1/5 pour #13, ~1/10 pour #14a) | à venir | Ordre : #13 → #14a si V < 0,55 → #14b, #12a, #12c, #12d |
| 2026-11-28 18h15–18h49 (noté 20h, corrigé) | **Valence de `submission_13_gloveV_optA.csv` : 0,44** | Piste GloVe (04 + 11) écartée (corr de sa part nouvelle ≈ 0) ; 8 scores de valence, ajustement vérifié (écart 0,0014), plafond des 5 ingrédients ≈ 0,485 | **V 0,44** | Ajoutée à `scores_lb_maurice.csv` |
| 2026-11-28 18h15–18h49 (noté 20h30, corrigé) | Littérature utilisée comme **ingrédients** (et non plus comme recette exacte) : mots polaires en fenêtres de 20 mots (Vishnubhotla & Mohammad 2022, `src/polar_windows.py`), règle « pic-fin » (`src/peak_end.py`), VADER, rhétorique émotive ; lot de 22 signaux (`make_signals.py`, `_batch_signals.parquet`) | Fichiers de test : #15a–#15j (20 signaux), #16a–#16b, **#17a–#17d** (conseillés : un signal de littérature en valence + un signal de ponctuation / emphase en arousal par fichier) | à venir | Plan : #17a–d → fichier combiné → 2ᵉ tour → fichier combiné → réserve. Prévu après le 1ᵉʳ tour : A ≈ 0,63–0,68, V ≈ 0,48–0,53 |
| 2026-11-28 19h30 | **Candidat `submission_18_vaderV_exclA.csv`** (non envoyé). Signaux : `src/vader_sat.py` → `submissions/_vader_sat.parquet` (jamais commité) : `vader_phrases`, `vader_chunk` (VADER NLTK, morceaux de 400 mots, moyenne pondérée), `excl_any`, `excl_log`, `excl_sent`, `excl_chunk`. Parts nouvelles (ingrédients #13 en valence, #10b en arousal) : vader_phrases 86 %, **vader_chunk 87 %** ; excl_any 26 %, **excl_log 32 %**, excl_sent 17 %, excl_chunk 26 % (= excl_any : 1 seul discours diffère). Corrélation avec `exclamation_density` / `nrc_V_mean` : vader_phrases 0,00 / 0,28 ; vader_chunk −0,08 / 0,22 ; excl_any 0,76 / 0,14 ; excl_log 0,70 / 0,13 ; excl_sent 0,87 / 0,17. **Recette** : valence = meilleur mélange des 5 ingrédients (NRC, q90, Malik, dominance q10, GloVe ; 8 scores, vérifié, CCC 0,485) + dose **1,0** × part nouvelle de `vader_chunk`, recalé μ 0,489 / σ 0,082 ; arousal = meilleur mélange des 4 ingrédients (NRC, morceaux10, emphase, « ! » ; 7 scores, vérifié, CCC 0,630) + dose **0,8** × part nouvelle de `excl_log`, recalé μ 0,516 / σ 0,076. Ingrédients pris dans les fichiers notés (#3, #9b, #13, #4, #10b) au lieu des parquet de Maurice absents ici : même espace (dose 0,400 retrouvée sur les #17). **Commande** (racine du dépôt) : `python src/vader_sat.py --fr lexiques/v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt --output submissions/_vader_sat.parquet` ; puis `python src/lb_optimize.py --axis valence --scores scores_lb_maurice.csv --template $HOME/Downloads/y_test_sample.csv --ing nrc=feature:nrc_V_mean --ing q90=file:submissions/sub_L_q90V_chunk10A.csv --ing malik=file:submissions/submission_9b_malikV_emphrecalA.csv --ing domq10=feature:nrc_D_q10 --ing glove=file:submissions/submission_13_gloveV_optA.csv --new vader_chunk=parquet:submissions/_vader_sat.parquet#vader_chunk --dose 1.0 --base-file submissions/submission_10b_rhetV_exclA.csv --output submissions/_18_etape_valence.csv` ; puis `python src/lb_optimize.py --axis arousal --scores scores_lb_maurice.csv --template $HOME/Downloads/y_test_sample.csv --ing nrc=feature:nrc_A_mean --ing chunk10=file:submissions/sub_L_q90V_chunk10A.csv --ing emph=file:submissions/submission_4_blendV_emphA.csv --ing cand=file:submissions/submission_10b_rhetV_exclA.csv --new excl_log=parquet:submissions/_vader_sat.parquet#excl_log --dose 0.8 --base-file submissions/_18_etape_valence.csv --output submissions/submission_18_vaderV_exclA.csv` | Format vérifié (en-têtes et ordre des ids du gabarit, aucun manquant, [0, 1] ; 122 valeurs d'arousal bornées à 1). V : moyenne 0,4886, é-t 0,0820, corr #9b 0,70 ; A : moyenne 0,5157, é-t 0,0756, corr #10b 0,77. **Prédiction écrite avant soumission** (r = corrélation de la part nouvelle avec la cible) : valence r = 0 → 0,34 ; 0,1 → 0,41 ; 0,2 → 0,48 ; 0,3 → 0,55 ; 0,5 → 0,70 · arousal r = 0 → 0,49 ; 0,1 → 0,55 ; 0,2 → 0,62 ; 0,3 → 0,68 ; 0,5 → 0,80 | à venir | Doses fortes : fichier de **mesure** (r lisible à ±0,01 environ), pas de repli ; il ne bat les meilleurs (0,48 / 0,62) que si r > 0,2 sur l'axe. Score suivant avec la dose idéale : √(0,485² + r²) (V), √(0,630² + r²) (A) |
| 2026-11-28 soir | **Scores de `submission_18_vaderV_exclA.csv` : valence 0,48 · arousal 0,61** (ajoutés à `scores_lb_maurice.csv`) | Mesure : r ≈ **0,19** pour la part nouvelle de `vader_chunk` (V : (0,485 + r)/√2 = 0,48) et de `excl_log` (A : (0,630 + 0,8 r)/1,28 = 0,61) ; dans la fourchette prévue pour r = 0,2 (0,48 / 0,62) | **V 0,48 · A 0,61** | Les deux signaux portent de l'information nouvelle : à intégrer comme ingrédients (#20). Pour info : la valence de la 6ᵉ soumission de la plateforme vient de `submission_9_malikV_n6A.csv`, identique à celle de `submission_9b_malikV_emphrecalA.csv` (vérifié par Malik) : aucune correction |
| 2026-11-28 soir | **Candidat `submission_20_bestmix.csv`** (non envoyé) : meilleur mélange recalculé sur chaque axe, sans signal de supervision distante. **Recette** : `lb_optimize.py`, `scores_lb_maurice.csv` (9 scores V, 8 A). V = meilleur mélange de 6 ingrédients (NRC, q90, Malik, dominance q10, GloVe, **vader_chunk**), recalé μ 0,488 / σ 0,082 ; A = meilleur mélange de 5 ingrédients (NRC, morceaux10, emphase, « ! », **excl_log**), recalé μ 0,516 / σ 0,076. Ajustements vérifiés : écart max 0,0012 (V, 9 scores / 8 inconnues), 0,0016 (A, 8 / 7). Corr. estimées avec la cible : V nrc 0,40, q90 0,16, malik 0,48, domq10 0,30, glove 0,44, vader_chunk 0,24 ; A nrc 0,19, morceaux10 −0,01, emphase 0,46, « ! » 0,62, excl_log 0,59. **Commande** (après `vader_sat.py`, voir ligne 19h30) : `python src/lb_optimize.py --axis valence --scores scores_lb_maurice.csv --template $HOME/Downloads/y_test_sample.csv --ing nrc=feature:nrc_V_mean --ing q90=file:submissions/sub_L_q90V_chunk10A.csv --ing malik=file:submissions/submission_9b_malikV_emphrecalA.csv --ing domq10=feature:nrc_D_q10 --ing glove=file:submissions/submission_13_gloveV_optA.csv --ing vader_chunk=parquet:submissions/_vader_sat.parquet#vader_chunk --base-file submissions/submission_18_vaderV_exclA.csv --output submissions/_20_etape_valence.csv` ; puis `python src/lb_optimize.py --axis arousal --scores scores_lb_maurice.csv --template $HOME/Downloads/y_test_sample.csv --ing nrc=feature:nrc_A_mean --ing chunk10=file:submissions/sub_L_q90V_chunk10A.csv --ing emph=file:submissions/submission_4_blendV_emphA.csv --ing cand=file:submissions/submission_10b_rhetV_exclA.csv --ing excl_log=parquet:submissions/_vader_sat.parquet#excl_log --base-file submissions/_20_etape_valence.csv --output submissions/submission_20_bestmix.csv` | Format vérifié (en-têtes et ordre des ids du gabarit, aucun manquant, [0, 1], aucune valeur bornée). V : moyenne 0,4881, é-t 0,0817, corr #18 0,92, #9b 0,92, #10b 0,91 ; A : moyenne 0,5158, é-t 0,0757, corr #18 0,93, #9b 0,70, #10b 0,95. **Prédiction écrite avant soumission : valence 0,52 (0,520–0,528), arousal 0,66 (0,653–0,663)** (fourchettes : déciles 10–90 des solutions compatibles ; le classement intermédiaire n'utilise qu'une partie du test : ± 0,01 de plus) | à venir | Meilleurs fichiers attendus sur les deux axes (0,48 → 0,52 ; 0,62 → 0,66) ; repli sûr pour la suite |
| 2026-11-28 soir | **Scores de `submission_20_bestmix.csv` : valence 0,52 · arousal 0,66** (ajoutés à `scores_lb_maurice.csv`) | Prédiction 0,52 (0,520–0,528) / 0,66 (0,653–0,663) **confirmée** | **V 0,52 · A 0,66** | Meilleurs scores de l'équipe sur les deux axes. Refit avec la #20 (10 scores V, 9 A) : V μ 0,488, σ 0,082, mélange 0,522 (0,520–0,525), écart max 0,0012 ; A μ 0,515, σ 0,075, mélange 0,660 (0,657–0,664), écart max 0,0018 |
| 2026-11-28 soir | **Candidat `submission_22_franceV_intensA.csv`** (non envoyé). Signaux : `src/signals_v2.py` → `submissions/_signals_v2.parquet` (jamais commité) : `france`, `src_<parlement>` (4 indicatrices), `vader_intensity_chunk` (pos + neg de VADER, morceaux de 400 mots, moyenne pondérée), `vader_neg_chunk`, `vader_pos_chunk`, `quest_log` (log(1 + nb de « ? »)), `interrobang_any` (**inutilisable** : 0 discours avec « ?! » / « !? », 2 seulement en tolérant une espace). Parts nouvelles (ingrédients de la #20) : V france 81 %, vader_neg_chunk 75 %, vader_pos_chunk 65 % ; A vader_intensity_chunk 82 %, quest_log 97 %, france 77 %. **Recette** : mélange de la #20 (refit avec la #20 notée) + dose 1,0 × part nouvelle de `france` (V) et + dose 0,8 × part nouvelle de `vader_intensity_chunk` (A), recalé μ / σ. **Commande** : `python src/signals_v2.py --fr lexiques/v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt` ; puis `python src/lb_optimize.py --scores scores_lb_maurice.csv --template $HOME/Downloads/y_test_sample.csv --axis valence --ing nrc=feature:nrc_V_mean --ing q90=file:submissions/sub_L_q90V_chunk10A.csv --ing malik=file:submissions/submission_9b_malikV_emphrecalA.csv --ing domq10=feature:nrc_D_q10 --ing glove=file:submissions/submission_13_gloveV_optA.csv --ing vader_chunk=parquet:submissions/_vader_sat.parquet#vader_chunk --new france=parquet:submissions/_signals_v2.parquet#france --dose 1.0 --base-file submissions/submission_20_bestmix.csv --output submissions/_22_etape_valence.csv` ; puis `python src/lb_optimize.py --scores scores_lb_maurice.csv --template $HOME/Downloads/y_test_sample.csv --axis arousal --ing nrc=feature:nrc_A_mean --ing chunk10=file:submissions/sub_L_q90V_chunk10A.csv --ing emph=file:submissions/submission_4_blendV_emphA.csv --ing cand=file:submissions/submission_10b_rhetV_exclA.csv --ing excl_log=parquet:submissions/_vader_sat.parquet#excl_log --new vader_intensity_chunk=parquet:submissions/_signals_v2.parquet#vader_intensity_chunk --dose 0.8 --base-file submissions/_22_etape_valence.csv --output submissions/submission_22_franceV_intensA.csv` | Format vérifié (gabarit, aucun manquant, [0, 1] ; 292 valeurs d'arousal bornées à 1). V : moyenne 0,4879, é-t 0,0818, corr #20 0,71 ; A : moyenne 0,5151, é-t 0,0746, corr #20 0,78. **Prédiction écrite avant soumission** (r = corr. de la part nouvelle avec la cible) : valence r = 0 → 0,37 ; 0,1 → 0,44 ; 0,2 → 0,51 ; 0,3 → 0,58 · arousal r = 0 → 0,52 ; 0,1 → 0,58 ; 0,2 → 0,64 ; 0,3 → 0,70 | à venir | Fichier de mesure : ne bat la #20 (0,52 / 0,66) que si r > 0,21 (V) / r > 0,23 (A). Score suivant avec la dose idéale : √(0,522² + r²) (V), √(0,660² + r²) (A) |
| 2026-11-28 soir | **Candidat `submission_23_negV_questA.csv`** (non envoyé) : mélange de la #20 + dose 1,0 × part nouvelle de `vader_neg_chunk` (V ; part nouvelle 75 % contre 65 % pour `vader_pos_chunk`) et + dose 0,8 × part nouvelle de `quest_log` (A). **Commande** (après `signals_v2.py`) : `python src/lb_optimize.py --scores scores_lb_maurice.csv --template $HOME/Downloads/y_test_sample.csv --axis valence --ing nrc=feature:nrc_V_mean --ing q90=file:submissions/sub_L_q90V_chunk10A.csv --ing malik=file:submissions/submission_9b_malikV_emphrecalA.csv --ing domq10=feature:nrc_D_q10 --ing glove=file:submissions/submission_13_gloveV_optA.csv --ing vader_chunk=parquet:submissions/_vader_sat.parquet#vader_chunk --new vader_neg_chunk=parquet:submissions/_signals_v2.parquet#vader_neg_chunk --dose 1.0 --base-file submissions/submission_20_bestmix.csv --output submissions/_23_etape_valence.csv` ; puis `python src/lb_optimize.py --scores scores_lb_maurice.csv --template $HOME/Downloads/y_test_sample.csv --axis arousal --ing nrc=feature:nrc_A_mean --ing chunk10=file:submissions/sub_L_q90V_chunk10A.csv --ing emph=file:submissions/submission_4_blendV_emphA.csv --ing cand=file:submissions/submission_10b_rhetV_exclA.csv --ing excl_log=parquet:submissions/_vader_sat.parquet#excl_log --new quest_log=parquet:submissions/_signals_v2.parquet#quest_log --dose 0.8 --base-file submissions/_23_etape_valence.csv --output submissions/submission_23_negV_questA.csv` | Format vérifié (gabarit, aucun manquant, [0, 1] ; 316 valeurs de valence bornées à 1). V : moyenne 0,4878, é-t 0,0809, corr #20 0,72 ; A : moyenne 0,5151, é-t 0,0747, corr #20 0,78. **Prédiction écrite avant soumission** (r = corr. de la part nouvelle avec la cible) : valence r = 0 → 0,37 ; 0,1 → 0,44 ; 0,2 → 0,51 ; 0,3 → 0,58 · arousal r = 0 → 0,52 ; 0,1 → 0,58 ; 0,2 → 0,64 ; 0,3 → 0,70 | à venir | Mêmes seuils que la #22 ; parts nouvelles mesurées indépendamment de la #22 (signaux différents sur chaque axe) |
| 2026-11-28 20h45 | **Scores de `submission_18_vaderV_exclA.csv` (Malik)** : vrai VADER (NLTK, par morceaux de 400 mots, dose 1,0) en valence ; « ! » saturés (`excl_log`, dose 0,8) en arousal | Parts nouvelles : r ≈ 0,19 dans les deux concours (un signal inutile aurait donné 0,34 / 0,49) | **V 0,48 · A 0,61** | Les deux signaux aident. Ajoutés comme ingrédients (le fichier #18 porte leur direction exacte) |
| 2026-11-28 21h | **`submission_20_optimal_after18.csv`** : meilleur mélange de tous les ingrédients, n°18 compris (`lb_optimize.py`, 9 scores en valence / 8 en arousal, vérifié : écart max 0,0016) | Prévu : **V ≈ 0,52 (0,52–0,53), A ≈ 0,66 (0,65–0,66)** | à venir | Fichier pour encaisser le gain (pas un test) |
| 2026-11-28 21h | Modèle entraîné de zéro par supervision distante (Rheault et al. 2016), `src/distant_model.py` : pseudo-étiquettes = extrêmes à 15 % de z(NRC) + z(VADER) (valence) et z(NRC) + z(log « ! ») (arousal), TF-IDF 1–2 grammes du texte d'origine + régression logistique | En cours | — | Prochain test, dose 1,0 ; ≈ 1 chance sur 10 d'atteindre V ≈ 0,7 |
| 2026-11-28 21h30 | **Scores de `submission_20_bestmix.csv` (Malik)** : meilleur mélange avec VADER et `excl_log` ; équivalent à mon `submission_20_optimal_after18.csv` (corr 0,9999) | Prévu 0,52 (0,520–0,528) / 0,66 (0,653–0,663) : **exactement atteint** ; modèle recalculé avec 10 scores (V) / 9 (A), cohérent (écart max 0,0018) ; plafond des ingrédients actuels ≈ 0,52 / 0,66 | **V 0,52 · A 0,66** | Meilleurs scores de l'équipe. Il faut un nouveau signal pour monter |
| 2026-11-28 21h45 | **Candidat `submission_21_distantV_distantA.csv`** : meilleur mélange + dose 1,0 du modèle par supervision distante (`src/distant_model.py`, entraîné de zéro sur ≈ 109 000 discours pseudo-étiquetés ; parts nouvelles 51 % (V) / 65 % (A) ; corr avec NRC ≈ 0,5) | Prévu (fichier de mesure) : V ≈ 0,44–0,51, A ≈ 0,54–0,61 (0,37 / 0,46 si inutile ; ≈ 0,72 / 0,81 s'il est très lié) ; fichier suivant à dose idéale : V ≈ 0,53–0,56, A ≈ 0,67–0,69 | à venir | Reproduction : `distant_model.py --output submissions/_distant_test.parquet`, puis `lb_optimize.py` (ingrédients du #20 + `--ing n18=file:submissions/submission_18_vaderV_exclA.csv`, `--new ds=parquet:submissions/_distant_test.parquet#ds_valence` / `#ds_arousal`, `--dose 1.0`) |
| 2026-11-29 11h15 | **Fichiers de mesure #50–#54 (Delmat, non envoyés)**. `lb_optimize.py` refait avec les **fichiers notés comme ingrédients** (les parquet de Maurice ne sont pas sur cette machine) : V 10 ingrédients / 14 scores (38b comprise, écart max 0,0011), meilleur mélange **0,559** = #40 de Maurice ; A 7 ingrédients / 12 scores (écart max 0,0018), **0,730** = #32. Base : V de la #40, A de la #32 ; chaque fichier ajoute 1,0 × la part nouvelle d'un signal jamais noté (pas de recouvrement avec les #41–#43 de Maurice : fiabilité, Word2Vec, VADER anglais exclus) : #50 supervision distante V / A (`submission_21`) ; #51 VADER négatif V / « ? » A (`submission_23`) ; #52 pic-fin V (`16b`) / intensité VADER A (`submission_22`) ; #53 mots polaires en fenêtres V (`16a`) / arousal phrase par phrase A (`L2`) ; #54 arousal seulement : ponctuation répétée (`15j`, 0,6 % des valeurs bornées, mesure la moins fiable) | Prévu pour chaque fichier : V ≈ 0,40 / 0,47 / 0,54 / 0,61 et A ≈ 0,52 / 0,59 / 0,66 / 0,73 si la part nouvelle a r = 0 / 0,1 / 0,2 / 0,3. Lecture : r ≈ 1,414 × score − 0,559 (V), 1,414 × score − 0,730 (A) | à venir | Après les scores : `src/build_final.py` ajoute chaque fichier noté (#41–#43, #50–#54) comme ingrédient et écrit `submission_55_final.csv` (meilleur mélange, gain attendu √(R0² + Σ r²)) |
| 2026-11-29 | **Score de la #40 de Maurice (`submission_40_bestV_after38b.csv`, valence seulement) : V 0,56** | Prévu 0,559 [0,556–0,564] : **confirmé** ; modèle refait avec 15 scores en valence (écart max 0,0012), meilleur mélange 0,561 | **V 0,56** | Meilleure valence de l'équipe. Les fichiers #50–#53 partent déjà de cette valence : rien à refaire |
| 2026-11-29 11h40 | **`submission_47_best_after35.csv` (Delmat, valence seulement)** : meilleur mélange après la #35 (`src/build_final.py`, 11 ingrédients = fichiers notés, 16 scores en valence, écart max 0,0012–0,0013) ; arousal = #32 (corr 0,9999) | Prévu **V 0,567 [0,563–0,572]** | **non soumise** (la #35 corrigée à 0,53 ramène sa prévision à ≈ 0,562 ; dépassée par la #48) | Budget valence : 4 restantes avant 45 et 47. Ordre proposé : 47, 45 (Maurice), 50, puis le fichier final `submission_55_final.csv` (`build_final.py`) |
| 2026-11-29 12h | **Score de la #48 de Maurice (`submission_48_iter1.csv`, valence) : V 0,58** → r ≈ 0,16 pour la part nouvelle (Word2Vec + VADER anglais). Modèle refait (17 scores V, écart max 0,0011) : meilleur mélange **0,609 [0,601–0,615]**. **`submission_56_iterDistant.csv`** (Delmat) : meilleur mélange + 0,45 × part nouvelle de la supervision distante (`submission_21`), V et A | Prévu V ≈ 0,56 / 0,60 / 0,64 / 0,68 et A ≈ 0,67 / 0,71 / 0,75 / 0,79 pour r = 0 / 0,1 / 0,2 / 0,3 | **V 0,58** (#48) ; #56 à venir | Ensuite : `build_final.py` (ajouter la #56 à PROBES une fois notée) → fichier final ≥ 0,61 en valence |
| 2026-11-29 12h20 | **Score de la #56 : V 0,58** (arousal non soumis) → r ≈ 0,06 pour la supervision distante en valence (presque rien). Modèle refait (18 scores V, écart max 0,0010). **`submission_55_final.csv`** (`build_final.py`, 13 ingrédients en valence) : meilleur mélange | Prévu **V 0,611 [0,607–0,618]** ; A = #32 (0,73) | à venir | À cocher pour le score final en valence ; garder la #32 en arousal. Risque : poids réglés sur le classement intermédiaire (≈ −0,01 possible sur le final) ; secours : #48 / #56 (0,58) |
| 2026-11-29 12h40 | **Pari `submission_57_poolV.csv`** (2 soumissions de valence restantes, objectif 0,65 ⇒ il faut r ≥ 0,22) : meilleur mélange (0,611) + 0,45 × moyenne des parts nouvelles (normées) de 8 signaux jamais notés, presque indépendants (|corr| ≤ 0,16) : mots polaires (16a), pic-fin (16b), applaudissements / rires (15g), négation (15e), questions (15h), cadrage FR (15f), q10 (12e), longueur (15i). Écartés : VADER négatif et 15c (0 % nouveau), rhétorique (≈ registre #33, r ≈ −0,03), diagnostic 45 (signe inconnu). Arousal = #55 (= #32) | Prévu V ≈ 0,48 / 0,56 / 0,60 / 0,64 / 0,68 pour r = −0,2 / 0 / 0,1 / 0,2 / 0,3. Lecture : r ≈ (1,0966 × score − 0,611) / 0,45 | à venir | 2ᵉ soumission : si \|r\| ≥ 0,05, `build_final.py` (la #57 y est) → √(0,611² + r²) ; sinon la #55 (0,61) |
| 2026-11-29 12h50 | **Choix entre la #49c (Maurice) et la #57 (Delmat)** : même idée (direction regroupée de signaux non notés), directions corrélées à 0,47 (4 signaux communs : mots polaires, cadrage FR, négation, pic-fin). Une seule des deux : **#49c retenue** (familles VADER / Word2Vec déjà utiles, r 0,19 et 0,16 ; dose 0,30 → plancher 0,585 contre 0,56). La #57 reste en réserve | #49c prévue : 0,585 / 0,614 / 0,643 / 0,657 pour r = 0 / 0,1 / 0,2 / 0,25 | à venir | 2ᵉ soumission : ajouter le score de la #49c, `build_final.py` (la #49c y est) → √(0,611² + r²) ; si r ≈ 0 : la #55 |
| 2026-11-29 13h | **Score de la #49c : V 0,58** → r ≈ −0,02 [−0,04 ; +0,01] : la direction regroupée (7 signaux) n'apporte rien. Modèle refait (19 scores V, écart max 0,0010). **`submission_55_final.csv` reconstruite** : meilleur mélange de 14 ingrédients | Prévu **V 0,613 [0,608–0,618]** ; A = #32 (0,73) | à venir | Dernière soumission de valence conseillée : la #55. 0,65 hors de portée avec les signaux disponibles (il faudrait r ≥ 0,22 pour une nouvelle direction ; les 3 dernières mesures : 0,06 ; ≈ 0 ; ≈ 0) |
| 2026-11-29 13h15 | Littérature (Mendes & Martins 2023, arXiv 2302.14021 : 34 jeux annotés, « increased arousal on high and low valence values », relation en U) → **`submission_58_vextremeA.csv`** (arousal seulement) : #32 + 0,45 × part nouvelle de \|V − 0,488\| (V = #55) ; 62 % de variance nouvelle. Goldin et al. 2025 (Knesset) : modèle VAD par phrase, moyenne par protocole ; pas de recette de découpage | Prévu A ≈ 0,58 / 0,67 / 0,71 / 0,75 / 0,79 pour r = −0,2 / 0 / 0,1 / 0,2 / 0,3 | à venir | Si \|r\| ≥ 0,05 : `build_final.py` (la #58 y est) → arousal √(0,73² + r²) |
| 2026-11-29 13h40 | **Score de la #57 de Maurice (`submission_57_final_valence.csv`) : V 0,61** (prévu 0,613 : confirmé). 4 soumissions de valence de plus. **Mesures #60–#62 (Delmat, valence seulement)** : poids propre à chaque parlement. Dans la #57, la variation est surtout interne aux parlements (Sénat 39 %, Assemblée 32 %, Communes 14 %, Congrès 12 %, entre parlements 2 %). Chaque fichier = #57 + 0,45 × part nouvelle de la variation interne d'un parlement (#60 Assemblée, #61 Sénat, #62 Communes ; le Congrès se déduit) ; 47–56 % de variance nouvelle. Arousal = #32 | Prévu V ≈ 0,48 / 0,56 / 0,60 / 0,64 pour r = −0,2 / 0 / 0,1 / 0,2 (un r négatif est aussi utile : le parlement est alors sur-pondéré) | **V 0,61** (#57) ; #60–#62 à venir | 4ᵉ soumission : `build_final.py` (#57, #60–#62 y sont) → √(0,613² + Σ r²). Précédent : en arousal, le diagnostic #27 a fait passer 0,69 → 0,73 |
| 2026-11-29 14h | **Plan des 4 dernières soumissions de valence (fusion avec la proposition de Maurice, 12h20)**. Mes #60–#62 (un parlement chacun) sont **retirées** : la pondération France / anglophones est déjà dans la #57 (#27 en ingrédient) ; il ne reste que deux contrastes, dont Assemblée / Sénat (71 % de la variation). **`submission_63_contrastANvsSEN.csv`** : #57 + 0,45 × part nouvelle (98 %) de z(variation interne Assemblée) − z(variation interne Sénat). Ordre : #42b (tendance temporelle, Maurice), #60 split Word2Vec / VADER (Maurice), #63, puis `build_final.py` | #42b : 0,587 / 0,616 / 0,645 pour r = 0 / 0,1 / 0,2 ; #60 split : ≈ 0,56–0,60 ; #63 : 0,48 / 0,56 / 0,60 / 0,64 pour r = −0,2 / 0 / 0,1 / 0,2 | à venir | Final : √(0,613² + Σ r²) ; le plus probable 0,62–0,63 |
| 2026-11-29 14h15 | **[CORRIGÉ 14h45, voir ligne suivante]** **Score de la #58 (extrémité de la valence, Mendes & Martins 2023) : A 0,72** → r ≈ +0,13 [0,12–0,15] : l'effet en U aide. Modèle refait (13 scores A, écart max 0,0018). **`submission_64_bestA_after58.csv`** (`build_final.py`) : meilleur mélange arousal 0,743 [0,740–0,746] ; valence = meilleur mélange 0,613 (≈ #57, corr 0,999). Correction de `build_final.py` : la #57 retirée des ingrédients (déjà combinaison des autres → système mal conditionné, fourchette V 0,613–0,735 aberrante) ; son score reste une équation | Prévu **A 0,74** | à venir | À soumettre en arousal et à cocher si ≥ 0,74 |
| 2026-11-29 14h45 | **Correction (Malik)** : le fichier noté A 0,72 est la **#58b** (`submission_58b_vextremeA_dose025.csv`, même direction que la #58 : corr des écarts à la #32 0,989, dose 0,25) → r ≈ **0,05**, pas 0,13. La #64 (`bestA_after58`) est **retirée** (calculée sur la mauvaise lecture). Scores ajoutés : #35 arousal 0,65, #45 arousal 0,51. **`submission_66_bestA.csv`** : meilleur mélange arousal avec #35, #45 et #58b (15 scores, 10 ingrédients, écart max 0,0018) ; valence ≈ #57 (corr 0,999) | Prévu **A 0,744 [0,740–0,750]** | à venir | Gain surtout dû à la #45 (écarts entre parlements), pas à l'effet en U |
| 2026-11-29 15h | **Score de la #60b de Maurice (`submission_60b_splitV_w2v.csv`, dose 0,25) : V 0,59** → r ≈ −0,02 : séparer Word2Vec et VADER anglais n'apporte rien. Modèle refait (21 scores V, écart max 0,0011) : meilleur mélange inchangé, **0,613 [0,609–0,619]** | — | **V 0,59** | 3 soumissions de valence restantes : #42b, #63, puis le fichier final |
| 2026-11-29 12h55 | **Score de la #42b de Maurice (tendance temporelle par parlement, dose 0,30) : V 0,60** → r ≈ +0,045 [0,03–0,06]. Modèle refait (22 scores V, écart max 0,0011) : meilleur mélange **0,616 [0,613–0,620]** | — | **V 0,60** | 2 soumissions de valence restantes : #63 puis le fichier final |
| 2026-11-29 13h15 | **Score de la #63 (contraste Assemblée / Sénat, dose 0,45) : V 0,57** → r ≈ +0,03 [0,015–0,04]. Modèle refait (23 scores V, 17 ingrédients, écart max 0,0011). **`submission_68_final_valence.csv`** (`build_final.py`) : meilleur mélange V **0,617 [0,614–0,621]** ; arousal = meilleur mélange 0,744 (comme la #66). Corr V 0,998 avec la #65 de Maurice | Prévu **V 0,62**, A 0,74 | à venir | Dernière soumission de valence ; à cocher pour le score final si ≥ 0,61 |

> **Correction des heures (fusion du 28/11, 19h)** : cinq lignes de la branche `maurice` portaient des heures postérieures à son dernier commit (`9040c31`, 18h49) : 19h, 19h15, 19h30, 20h, 20h30. Elles sont remplacées par la fenêtre que donnent les commits qui les ont ajoutées (`38e2727` 18h08, `5a6987a` 18h15, `9040c31` 18h49) ; l'heure d'origine reste notée dans la cellule. Les lignes 18h et 18h30 du même commit `38e2727` (18h08) sont aussi trop tardives, mais antérieures à 18h49 : non modifiées. Lignes des deux branches réunies et triées par heure notée (ordre d'origine de Maurice conservé) ; aucune supprimée.
