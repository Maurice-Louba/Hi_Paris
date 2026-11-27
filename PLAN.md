# Plan d'équipe — Team 5 · Hi!ckathon 2026

> Proposition à valider lors de la réunion de samedi 28/11 à 9h.
> Remplir la colonne « Qui » avec les noms.

## Ce soir (vendredi, facultatif — 1h maximum, puis dormir)

| Qui | Tâche |
|---|---|
| **Tous** | Cloner le dépôt, `pip install -r requirements.txt`, télécharger le Drive, lancer `src/convert_to_parquet.py`. Lire `JOURNAL.md` (10 min). |
| **P1 (ML lead)** | Relancer les organisateurs sur Discord : **accès HFactory, `y_train` et métrique** — c'est le point qui bloque tout le reste. |
| **P3 (analyse)** | Lire les 5 pistes de la tâche innovation et préparer un avis. |

## Réunion de samedi 9h (30 min maximum)

1. **Point HFactory (5 min)** : a-t-on `y_train` et la métrique ? Si oui, P1 lance la baseline réelle.
2. **Choix de la question d'innovation (10 min)**, à figer dans la réunion.
   Recommandation : **piste 2 « Comparer les parlements » + piste 3 « Explicabilité »**
   (s'appuie sur les features fournies et sur le modèle de la tâche 1, vise aussi le prix international).
3. **Validation des rôles (5 min)**, puis au travail.

## Samedi : rôles et livrables

| Rôle | Qui | Matin (9h–13h) | Après-midi (13h–20h) | Livré à 20h |
|---|---|---|---|---|
| **P1 · ML lead** | | Brancher `y_train`, lancer `src/baseline.py`, **première soumission** | Réglage des hyperparamètres, soumissions régulières | Score sur le leaderboard + résultats dans `JOURNAL.md` |
| **P2 · ML texte** | | TF-IDF + SVD sur `clean_text` (`src/text_features.py`) | Features de date, modèles par parlement, ensemble avec P1 | Gain mesuré par rapport à la baseline |
| **P3 · Analyse** | | Analyses de la piste choisie (à partir de `reports/`) | SHAP global et par parlement, 4 à 5 graphiques clés | Graphiques finaux + 3 messages clés |
| **P4 · Maquette** | | Choix de l'outil (page github.io ou `.html`), squelette | Intégration des graphiques de P3 | Version 1 en ligne |
| **P5 · Rapport & pitch** | | Plan de l'article (2 p.) et du livre blanc (1 p.), à partir de `JOURNAL.md` | Rédaction méthode, limites et biais | Brouillon complet + script du pitch (3 min) |

- **13h — point d'équipe (10 min)** : avancement, blocages.
- **20h — point d'équipe** : on fige l'histoire du pitch, plus de nouvelles idées.

## Dimanche 29/11

| Créneau | Tâches |
|---|---|
| 9h–12h | P1/P2 : modèle final et dernières soumissions · P3/P4 : finitions maquette · P5 : finitions rapport |
| 12h–14h | Tournage de la vidéo (2 min 30 – 3 min, **sans montage**, orateurs visibles, 2–3 prises) · relecture du rapport par tous |
| 14h–15h30 | Vérification de la checklist ci-dessous |
| **avant 16h** | **Remise de tous les livrables** |
| 16h–17h | Évaluation du code (le notebook doit tourner de bout en bout) |

### Checklist des livrables
- [ ] Code `.py` / `.ipynb` propre, relançable, avec l'en-tête de licence LGPL
- [ ] Prédictions soumises sur le leaderboard
- [ ] Dossier `.pdf` : approche, méthodologie, **limites et biais**, organisation de l'équipe, valorisation
- [ ] Maquette accessible en ligne (lien) ou fichier `.html`
- [ ] Vidéo de 2 min 30 à 3 min

## Règles d'équipe

- **Git** : une branche par personne (`p1-model`, `p2-text`, `p3-analyse`…) → pull request vers `main`. **Aucune donnée dans Git** (règlement art. 7 bis & 13).
- **Journal** : chaque expérience est ajoutée au tableau des résultats de `JOURNAL.md` (score + ce qui a changé). P5 s'en sert pour le rapport.
- **Règlement** : pas de modèle pré-entraîné, pas d'AutoML, pas d'outil payant, pas de scraping.
- **Communication** : canal Discord d'équipe ; signaler tout blocage qui dure plus de 30 min.
