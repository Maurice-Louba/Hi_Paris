# Inventaire des soumissions — Tâche 1 (état au 28/11, fin d'après-midi)

> Établi en lecture seule à partir de `origin/main`, `origin/maurice`, `origin/ahmed`, `origin/muriel` et `corrections-28-11`
> (historique, `JOURNAL.md`, `docs/LITTERATURE.md`, code de `src/`).
> Statistiques : script `sub_stats.py` (hors dépôt), exécuté sur les 14 CSV commités et les fichiers locaux de `submissions/`.
> Il n'affiche **que des agrégats** : moyennes, écarts-types, bornes, parts de valeurs bornées, corrélations entre fichiers.
> Aucune donnée de `data/` ni aucun parquet n'a été lu.
> **Aucune correction n'est appliquée ici** : les corrections proposées (section 4) restent à décider en équipe.

Notations :
- V = `valence_chunks_weighted_mean`, A = `arousal_chunks_weighted_mean`.
- « NRC » = variables fournies `nrc_V_mean` / `nrc_A_mean`.
- ρ = corrélation avec la cible.

---

## 1. Soumissions notées (5 par concours)

| # réel | Fichier | Branche (auteur) | Recette | Valence | Arousal |
|---|---|---|---|---|---|
| 1 | `submission_S1_linear.csv` | corrections-28-11 | `2·NRC − 1` (échelle [−1, 1], erronée) | 0,06 | 0,01 |
| 2 | `submission_S2_nrc_raw.csv` (appelée « S0_raw » dans le journal) | corrections-28-11 | NRC brut, sur [0, 1] | 0,27 | 0,13 |
| 3 | `sub_L_q90V_chunk10A.csv` | maurice | **V** = `nrc_V_q90` (variable fournie).<br>**A** = NRC VAD sur des morceaux de 10 mots du texte d'origine, 90ᵉ percentile par morceau, moyenne pondérée par le nombre de mots reconnus (`src/lexicon_score.py`, colonne `A_chunk10_q90`) | 0,04 | −0,01 |
| 4 | `submission_4_blendV_emphA.csv` (copie locale : `submission_4_blendV_emphA_1.csv`, même md5) | main (Delmat237) | **V** = (NRC − 0,3·`nrc_V_q90`), recentrée, dispersion ×1,75, bornée à [0, 1].<br>**A** = composite d'emphase (`src/unsupervised.py`, mode `composite`, voir le détail plus bas) | 0,33 | 0,33 |
| 5 | `submission_6_calibrated.csv` | main (Delmat237) | **Aucun code sur aucune branche.** D'après les statistiques (section 3) :<br>**V** ≈ valence de #4 recalée (corr 0,994).<br>**A** = nouvelle combinaison, proche de l'emphase (corr 0,84) et peu liée à NRC (corr 0,33) | **0,43** | **0,42** |

**Composite d'emphase** (`unsupervised.py`, mode `composite`) :
- deux groupes de variables, chacun moyenne de z-scores bornés à ±4 ;
- groupe « lexique » (poids ½) : `nrc_A_mean`, `ctx_high_arousal_fraction` ;
- groupe « emphase » (poids ½) : `exclamation_present`, `native_exclamation_sentence_fraction`, `en_intensifier_density`, `en_emphasis_density` ;
- le tout est ramené à la moyenne et à l'écart-type de NRC.

Budget : **5 soumissions utilisées sur 20 dans chaque concours.**

## 2. Fichiers préparés mais jamais soumis

| Fichier | Branche | Recette | Remarque |
|---|---|---|---|
| `submission_3_stretchV_emphA.csv` | main (aussi en local) | **V** = NRC ×1,75 ; **A** = composite d'emphase | « Soumission #3 (décision) » à 12h, suspendue à 12h20. **Invalide** : valence négative sur 0,6 % des lignes (min −0,42) |
| `submission_S3_stretch.csv` | toutes | NRC ×1,75 (V) / ×1,5 (A), non borné | **Invalide** : valeurs < 0 sur les deux axes |
| `submission_S3_longueur.csv` | corrections | Mode `length` (H1) : dispersion uniformisée par tranche de longueur | Concurrente de S3_stretch (C19) |
| `submission_S3_lenV_emphA.csv` | corrections | **V** = mode `length` ; **A** = composite d'emphase | |
| `submission_L2_valL1_aroSentence.csv` | main | **V** = L1 (NRC v2.1, texte entier, français d'origine via la traduction v1) ; **A** = NRC phrase par phrase | Arousal quasi égal à NRC (C26) |
| `submission_4_valL1_aroNRCx1.5.csv` | corrections | **V** = L1 ; **A** = NRC ×1,5 | Prévue comme « #3 » au § 12.3 du journal ; dépassée par la #3 de Maurice |
| `submission_5_allmeasured.csv` | main | **V** = identique à #4 ; **A** = moyenne − 0,25·q90 par morceaux, ×1,5 | Repli prévu, score estimé ≈ 0,16 |
| `sub_C20V_emphA.csv` | maurice | **V** = lissage bayésien par groupe de discours semblables (C20+, `emotion_score.py`), ×1,75 ; **A** = composite d'emphase | |
| `submission_S4_stretch_corrected.csv` | maurice | NRC − λ·(part de la #3 non expliquée par NRC), avec λ = 0,5 (V) / 0,25 (A), étiré ×1,75 / ×1,5, borné (`src/corrected_stretch.py`) | Valence à corr 1,00 avec #4 : **déjà mesurée de fait** |
| Mélange de la famille « quantiles bas » | corrections (§ 14.5) | **V** = 10 recettes « médiane / q10 / q25 de NRC par morceau », recalées sur 0,474 / 0,048 ; **A** = NRC recalé sur 0,43 / 0,05 | Jamais généré ni commité ; remplacé par la #4 de Delmat |
| `sub04_nrc_calibrated.csv` | maurice (`src/calibrate_nrc.py`) | NRC recalé sur μ, σ estimés | Non commité |
| Lissage « texte + lissage » / lissage par tranche × parlement | ahmed (§ 4.10, 4.11) | Ridge TF-IDF sur S1 + lissage `(n·S1 + k·TEXTE)/(n + k)` ; NRC écrêté en arousal | Non générés ; conjectures uniquement |

**Doublons de fait** :
- le composite d'emphase est identique dans 4 fichiers (`3_stretchV_emphA`, `S3_lenV_emphA`, `C20V_emphA`, #4 ; corr 1,00) ;
- la valence de #4, de `5_allmeasured` et de `S4_stretch_corrected` est la même (corr 1,00) ;
- l'arousal de `5_allmeasured` est le même que celui de `S4_stretch_corrected` (corr 1,00) ;
- la valence L1 est identique dans `L2` et dans `4_valL1_aroNRCx1.5`.

## 3. Statistiques agrégées (372 812 lignes, ids alignés sur le gabarit pour tous les fichiers)

### 3.1 Moyenne, écart-type, bornes

| Fichier | V moy. | V é.-t. | V min–max | A moy. | A é.-t. | A min–max | corr(V, A) |
|---|---|---|---|---|---|---|---|
| S1_linear | 0,128 | 0,148 | −1 – 1 | −0,081 | 0,113 | −1 – 1 | 0,12 |
| S2_nrc_raw | 0,564 | 0,074 | 0 – 1 | 0,459 | 0,057 | 0 – 1 | 0,12 |
| sub_L_q90V_chunk10A | 0,723 | 0,111 | 0 – 1 | 0,554 | 0,079 | 0 – 0,98 | 0,20 |
| 4_blendV_emphA | 0,563 | 0,121 | 0 – 1 | 0,463 | 0,056 | 0,31 – 0,69 | 0,12 |
| 6_calibrated | 0,505 | 0,099 | 0 – 1 | 0,459 | 0,075 | 0,28 – 0,93 | 0,20 |
| 3_stretchV_emphA | 0,563 | 0,126 | **−0,42** – 1 | 0,463 | 0,056 | 0,31 – 0,69 | 0,16 |
| S3_stretch | 0,563 | 0,126 | **−0,42** – 1 | 0,459 | 0,085 | **−0,23** – 1 | 0,12 |
| S3_longueur | 0,561 | 0,065 | 0,31 – 0,82 | 0,459 | 0,057 | 0,23 – 0,69 | 0,08 |
| S3_lenV_emphA | 0,564 | 0,067 | 0,26 – 0,82 | 0,463 | 0,056 | 0,31 – 0,69 | 0,15 |
| L2_valL1_aroSentence | 0,573 | 0,079 | 0,005 – 1 | 0,455 | 0,053 | 0 – 0,98 | 0,04 |
| 4_valL1_aroNRCx1.5 | 0,573 | 0,079 | 0,005 – 1 | 0,459 | 0,084 | 0 – 1 | −0,05 |
| 5_allmeasured | 0,563 | 0,121 | 0 – 1 | 0,459 | 0,084 | 0 – 1 | 0,01 |
| sub_C20V_emphA | 0,573 | 0,128 | 0,05 – 1 | 0,463 | 0,056 | 0,31 – 0,69 | 0,25 |
| S4_stretch_corrected | 0,562 | 0,121 | 0 – 1 | 0,459 | 0,084 | 0 – 1 | 0,00 |

Bornage : #4 met 0,5 % des valences à 0 et 1,4 % à 1. #6 n'en met plus que 0,03 % à 0 et 0,2 % à 1.

### 3.2 Corrélations (Pearson) entre fichiers — principales

| | S2 | q90 (#3) | #4 | #6 | L1 | S3_longueur | C20+ |
|---|---|---|---|---|---|---|---|
| **Valence** S2 | 1 | 0,73 | 0,90 | 0,89 | 0,70 | 0,78 | 0,83 |
| q90 (#3) | | 1 | 0,37 | 0,34 | 0,48 | 0,62 | 0,61 |
| #4 | | | 1 | 0,99 | 0,66 | 0,69 | 0,74 |
| #6 | | | | 1 | 0,64 | 0,66 | 0,73 |

| | S2 | #3 (morceaux 10) | emphase (#4) | #6 | phrases (L2) | 5_allmeasured |
|---|---|---|---|---|---|---|
| **Arousal** S2 | 1 | 0,26 | 0,78 | 0,33 | 0,42 | 0,94 |
| #3 | | 1 | 0,22 | −0,03 | 0,78 | −0,10 |
| emphase (#4) | | | 1 | 0,84 | 0,38 | 0,73 |
| #6 | | | | 1 | 0,10 | 0,35 |

Relation entre #6 et #4 :
- valence : Pearson 0,994, Spearman 0,998, soit un recalage quasi affine ;
- arousal : Pearson 0,84, Spearman 0,91, ce n'est donc **pas** un simple recalage.

### 3.3 Corrélation implicite avec la cible

On suppose V : μ = 0,488, σ = 0,08 et A : μ = 0,465, σ = 0,072 (`lb_engine.py`).

Formule : ρ = CCC·(sp² + σ² + (mp − μ)²) / (2·sp·σ).

Fourchette : arrondi ±0,005, μ ±0,01, σ ±20 %.

| Fichier | ρ valence | ρ arousal |
|---|---|---|
| S1 | 0,40 [0,30 – 0,56] | 0,20 [0,08 – 0,38] |
| S2 | 0,40 [0,36 – 0,49] | 0,13 [0,13 – 0,15] |
| #3 | 0,17 [0,12 – 0,24] | −0,02 [−0,03 – −0,01] |
| #4 | 0,45 [0,39 – 0,56] | 0,34 [0,33 – 0,37] |
| #6 | 0,45 [0,43 – 0,50] | 0,42 [0,42 – 0,45] |

**Ce que montre ce contrôle :**
- S1 et S2 sont le même signal et donnent bien la même ρ en valence. #4 et #6 aussi. Les valeurs de μ et σ de la cible sont donc cohérentes avec 4 scores. Confiance élevée.
- En arousal, l'écart entre S1 et S2 s'explique par l'arrondi (0,01) de S1.
- La part de #4 non expliquée par NRC a ρ ≈ 0,38. Pour #6, ρ ≈ 0,40. **L'emphase porte presque tout le signal d'arousal.**
- Meilleure combinaison linéaire des signaux déjà notés : V ≈ 0,47 (S2, q90, #4, #6), A ≈ 0,43 (S2, #4, #6). Ces gains restent dans le bruit de l'arrondi.

## 4. Incohérences trouvées et corrections proposées (non appliquées)

### 4.1 Dans `scores_lb.csv`

| # | Problème | Correction proposée |
|---|---|---|
| S-1 | La ligne `submissions/submission_4_blendV_emphA_1.csv` pointe vers un nom **local** (doublon de téléchargement). Le fichier commité s'appelle `submission_4_blendV_emphA.csv` (même md5) : le chemin est introuvable pour les autres membres et dans l'historique | Remplacer par `submissions/submission_4_blendV_emphA.csv` |
| S-2 | `submission_6_calibrated.csv` est la **5ᵉ** soumission, pas la 6ᵉ (la #5 `allmeasured` n'a jamais été soumise). Le nom ne correspond pas à l'ordre | Garder le nom du fichier (déjà sur `main`), mais documenter l'ordre réel. Proposition : ajouter une colonne `ordre` (1 à 5) |
| S-3 | Le fichier ne garde ni l'heure, ni la branche, ni la recette : on ne peut pas relier une ligne à son code | Ajouter des colonnes `heure`, `branche`, `recette` (texte court), ou un renvoi à la section du journal. À vérifier : `lb_engine.py` / `shape_test.py` / `compat_search.py` lisent-ils des colonnes supplémentaires sans erreur ? |
| S-4 | Les modifications (lignes #4 et #6) ne sont pas commitées : le reste de l'équipe ne les voit pas | Commiter avec la mise à jour du journal, après accord de Malik |

### 4.2 Ailleurs (journaux, code, nommage)

| # | Problème | Correction proposée |
|---|---|---|
| I-1 | **Aucun code** pour #4, #5 et #6 sur aucune branche : la meilleure soumission (#6) n'est pas reproductible (évaluation du code dimanche 16h) | Demander à Delmat le script ou le notebook, puis le commiter. À défaut, réécrire la recette et vérifier corr ≈ 1 avec le fichier |
| I-2 | Les scores de #6 (0,43 / 0,42) ne figurent dans **aucun** journal (seulement dans `scores_lb.csv` local et `CLAUDE.md`) | Ajouter une ligne au journal des résultats, avec la recette |
| I-3 | Numérotation : « #3 » désigne 5 fichiers (`3_stretchV_emphA`, `S3_stretch`, `S3_longueur`, `S3_lenV_emphA`, `4_valL1_aroNRCx1.5` dans le § 12.3) alors que la vraie #3 est `sub_L_q90V_chunk10A`. « #4 » en désigne 5 (`4_valL1_aroNRCx1.5`, `S4_stretch_corrected`, `sub04_nrc_calibrated`, mélange du § 14.5, `4_blendV_emphA`) | Numéroter par ordre réel de soumission (1 à 5). Préfixer les candidats non soumis par `cand_`. Le prochain envoi sera le **6ᵉ** : ne pas le nommer `submission_6_…` (collision) ; proposer `submission_07_…` |
| I-4 | Heure de la #3 : 13h20 (main), 13h45 (corrections), 14h (maurice) | Garder une seule heure, celle de la plateforme |
| I-5 | Le journal de `main` appelle la #2 « S0_raw » ; le fichier est `submission_S2_nrc_raw.csv` | Mentionner les deux noms une fois |
| I-6 | `CLAUDE.md` parle de « Soumission #6 = un nouveau signal », alors que `submission_6_calibrated` existe déjà | Corriger lors de la prochaine mise à jour de `CLAUDE.md` |
| I-7 | `submission_3_stretchV_emphA` et `submission_S3_stretch` contiennent des valeurs < 0 (bornage oublié, C19) | Ne jamais les soumettre ; les marquer invalides |
| I-8 | 8 fichiers locaux de `submissions/` ont un md5 différent de leur version commitée, mais des statistiques et des corrélations identiques (vraisemblablement CRLF ou format des nombres) | Aucune action, sauf pour savoir exactement quel octet a été envoyé : garder la copie téléchargée de la plateforme |
| I-9 | `docs/LITTERATURE.md` n'existe que sur `main` ; la § 14.3 de `corrections-28-11` en cite d'autres références | Fusionner les deux lors de la prochaine fusion de `main` |

## 5. Conclusions pour la prochaine soumission

1. **Ne resoumettre aucun fichier existant.** Tous sont des variantes déjà mesurées de NRC, de q90 ou de l'emphase. `S4_stretch_corrected` ≈ #4 ; `5_allmeasured` ≈ NRC (≈ 0,16 attendu) ; `3_stretchV_emphA` et `S3_stretch` sont invalides. Confiance élevée.
2. **Priorité 0 : récupérer le code de #6** (I-1). Sans lui, notre meilleur score n'est pas reproductible.
3. **Plafond actuel ≈ 0,45 (V) / 0,43 (A).** Combiner les signaux existants n'apporte rien de mesurable : il faut des signaux **nouveaux**, peu corrélés à NRC.
4. **Arousal : décomposer l'emphase.** Elle porte l'essentiel du signal : la part hors NRC a ρ ≈ 0,38–0,40. Chaque marqueur (« ! », phrases exclamatives, intensifieurs, emphase) doit être mesuré séparément via `signal_pool.py`, et le meilleur sondé seul.
5. **Valence : chercher hors NRC.** Pistes : VADER (NLTK), négation, cadrage. Point utile : la part de q90 non expliquée par NRC est **anti-corrélée** à la cible, ce qui explique le gain de #4.
6. **Recaler toute sonde** sur environ 0,49 / 0,08 (V) et 0,465 / 0,072 (A) avec `make_probe.py`. Le score se lit alors comme ρ : c'est vérifié par la paire #4 / #6 en valence.
7. **Avant l'envoi :** appliquer S-1 et I-2, choisir un nom sans collision (I-3), et écrire le score prédit dans le journal.

Niveaux de confiance :
- élevée sur l'inventaire et les statistiques ;
- moyenne sur la recette de l'arousal de #6, déduite des corrélations et non lue dans du code ;
- moyenne sur les fourchettes de ρ, qui reposent sur μ et σ estimés.
