# Revue rapide de la littérature — tâche 1 (28/11)

> Établie à partir de résumés de recherche web : **les articles n'ont pas été lus en entier**.
> Vérifier chaque référence dans la source avant de la citer dans l'article.

## Pistes pour le score

| Piste | Appui dans la littérature | Essai possible | Réserve |
|---|---|---|---|
| Ne garder que les mots **polaires** (non neutres) | Sous-ensemble polaire du NRC VAD v2 ; seuil ±0,33 sur [-1, 1] utilisé par [Mohammad 2025, MWE](https://arxiv.org/pdf/2511.19816) | Moyenne des seuls mots avec \|score\| ≥ 0,33 (fichiers `PolarSubset` déjà téléchargés) | Gain non démontré dans les résumés consultés ; à lire : [Teodorescu & Mohammad 2022](https://arxiv.org/pdf/2210.07381) |
| **Négation** et moyenne pondérée des mots | Pseudo-cibles par phrase à partir du NRC VAD, valence inversée près d'une négation ([VADE](https://oro.open.ac.uk/109758/1/VADE.pdf)) | Inverser la valence après « not », « ne … pas » | Règles différentes en français et en anglais |
| **Axe sémantique** (embeddings) | [Gennaro & Ash 2022](https://academic.oup.com/ej/article/132/643/1037/6490125) : émotionnalité des discours au Congrès = proximité à un pôle « émotion » contre un pôle « raison » ; [SemAxis](https://arxiv.org/pdf/1806.05521) | Direction apprise sur `glove_mean_*` entre discours à fort et faible score lexical fiable | Ils mesurent l'émotion contre la raison, pas la valence ni l'arousal |
| **Ensemble non supervisé** | [Régression d'ensemble sans étiquettes](https://arxiv.org/pdf/1703.02965) : poids estimés à partir des covariances | Combiner des vues différentes (lexique, embeddings, ponctuation) | Suppose des erreurs peu corrélées : faux pour des variantes du même lexique |

## Points utiles pour l'article (limites et biais)

- L'**arousal est plus difficile** à estimer que la valence, y compris pour des modèles supervisés
  ([multilingue](https://arxiv.org/pdf/2302.14021) ; induction par mots-graines : r = 0,68 en valence contre 0,45 en arousal,
  [étude](https://arxiv.org/pdf/1806.08115)). Cohérent avec nos scores.
- Les **traductions du NRC VAD sont automatiques**, sans recalibrage culturel des scores
  ([discussion](https://arxiv.org/html/2611.03317)) : appuie notre constat 3.
- Précédent direct : analyse lexicale de la valence et de l'arousal de **discours parlementaires**, avec écarts entre
  allemand et français ([Werlen et al.](https://ceur-ws.org/Vol-2957/paper2.pdf)).

## Ce qui n'a pas été trouvé

Aucune source ne décrit le découpage en morceaux ni la pondération « chunks weighted mean » de nos cibles.
Nous n'avons pas cherché les données sources ni les cibles : l'article 7 bis du règlement l'interdit.
Les modèles pré-entraînés présents dans la littérature sont **interdits** dans le concours (article 7).
