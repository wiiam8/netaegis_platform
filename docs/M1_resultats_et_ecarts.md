# M1 : écarts à l'article, résultats V3, explicabilité et limites

*Détail de la fiche `M1_fiche_synthese.md` (1 page).*

## A. Nos écarts par rapport à l'article
| | Article | Ce projet |
|---|---|---|
| Nœud | (IP, port) | IP (noyau) ; (IP, port) en ablation E6 |
| Remappage des IP | Aléatoire vers 172.16.x.x | Permutation aléatoire des identifiants de nœud, aucune IP dans les features. À poids fixés, le supprimer ne change aucun score de test (écart nul, graine 42, hôtes et IP+port) ; ablation avec réentraînement au §6 |
| Message | Lecture ambiguë (point 1) | `node_edge` (défaut) : `ReLU(W [hᵤ ; e_uv])` ; `edge_only` (lecture littérale) en ablation. Propagation dans les deux sens |
| Voisinage et mémoire | Complet, graphe entier | Snapshots **causaux** (contexte `ts_end` ≤ t), fenêtre 60 s, pas 15 s, à la place de NeighborLoader (16 Go). Au sein d'un pas, un flux peut voir des flux jusqu'à 15 s plus tardifs : fuite bornée, écart au §5.2 du guide (mesurée à 0,5 s dans une mesure antérieure), à valider à quatre (décisions 14 et 15) |
| Split | Aléatoire 70/30 | Chronologique par segment d'attaque (V3), gap 3 min ; test complet et test strict (`seen_in_train == False`) |
| Perte / entraînement | Entropie croisée, 1 exécution | Entropie croisée pondérée, early stopping sur la PR-AUC de validation (patience 4 avec graphe, 8 pour le MLP sans graphe), 5 graines (42-46), snapshots mélangés, entraînement reproductible (un seul fil et algorithmes déterministes, PR #21) |
| Métriques | Accuracy, F1, DR, FAR | + PR-AUC, ROC-AUC, **test strict**, résultats par attaque |


## B. Résultats V3 (5 graines, 42 à 46, entraînement reproductible)
TPR@FPR 1 %, moyenne (min–max). Le seuil est pris sur le test pour chaque modèle (comparaison à FPR égal) : ce n'est pas un seuil fixé à l'avance sur la validation.

| Modèle | Test complet | Test strict | PR-AUC (complet) |
|---|---|---|---|
| Graphe d'hôtes, principal (`mlp_feat_det_v3`) | 0,936 (0,932–0,940) | 0,924 (0,877–0,979) | 0,967 (0,960–0,976) |
| Graphe IP+port (`e6_B1_det_v3`) | 0,756 (0,588–0,948) | 0,886 (0,804–0,940) | 0,914 (0,872–0,974) |
| MLP sans graphe (`mlp_only_det_v3`) | 0,411 (0,355–0,512) | 0,597 (0,576–0,618) | 0,714 (0,677–0,781) |
| XGBoost (rapport de M4) | 0,988 | n/d | n/d |
| Random Forest (rapport de M4) | 0,982 | n/d | n/d |

Les valeurs XGBoost et Random Forest sont reprises des rapports de M4, non recalculées ici.

- **Graphe contre MLP sans graphe** : écart net (le pire cas du graphe est au-dessus du meilleur cas du MLP). Le MLP reste très en dessous de XGBoost sur les mêmes features, donc il est peut-être mal optimisé dans ce montage (snapshots comme lots) : la comparaison vaut pour un MLP entraîné dans le même montage.
- **Hôtes contre IP+port (E6)** : hôtes meilleur sur 4 graines sur 5 (test complet) et 3 sur 5 (test strict, plages qui se chevauchent). Écart indicatif, non testé statistiquement ici (protocole de M2).
- **Remappage (E6)** : réentraînés sans remappage, hôtes 0,860 (0,754–0,933) et IP+port 0,655 (0,489–0,882). Le modèle ne dépendant pas de la numérotation des nœuds, cet écart est probablement dû à la variabilité d'entraînement : la plage étroite du modèle principal la sous-estime sans doute. Hôtes reste devant IP+port dans les deux cas.
- **Face à XGBoost et au Random Forest** : le graphe reste en dessous au global.
- **Par attaque** (diagnostic, seuil pris sur le test) : le graphe d'hôtes détecte 13 à 23 % des flux Bot, contre 0 % pour le MLP sans graphe et pour XGBoost. Le graphe IP+port donne 99,6 % sur une seule graine et 0 % sur quatre : résultat non fiable. La détection de DoS Hulk et de DDoS varie selon la graine.
- **Entraînement** : courbes dans `reports/figures/training_curves_v3.png`. La validation V3 ne contient ni DDoS, ni DoS Hulk, ni PortScan : sa PR-AUC n'est pas représentative du test complet.


- **Seuil choisi sur la validation** (`reports/m1_threshold_val_v3.md`) : le graphe d'hôtes atteint un TPR de 0,951 avec un FPR test de 1,3 % en moyenne (0,6 à 2,1 % selon la graine), car la validation V3 ne contient ni DDoS, ni DoS Hulk, ni PortScan. Ce TPR n'est pas comparable au 0,936 à FPR égal à 1 %. IP+port (0,730) et MLP (0,409) restent sous 1 % de FPR.

## C. Explicabilité (GNNExplainer, version M1)
Masque unique par flux (appliqué aux deux sens du modèle), masque sur les features du flux expliqué, sous-graphe à 2 sauts vérifié identique au snapshot complet. Validation par retrait des éléments jugés importants, comparée à un retrait aléatoire (graine 42, 10 flux par classe : Bot, PortScan, DoS Hulk, plus un témoin bénin).

- Retirer les features les mieux notées baisse la probabilité de la classe bien plus que le retrait aléatoire (Bot : baisse moyenne de 0,72 pour 5 features, contre 0,04 au hasard).
- Retirer les flux voisins les mieux notés ne bat pas le hasard de façon régulière : l'explication par le graphe n'est pas validée.
- Limites : diagnostic local sur une graine, mise à 0 d'une feature (= moyenne du train, features standardisées à queues lourdes) qui sort de la distribution, seuil pris sur le test, adaptation de GNNExplainer aux arêtes à interpréter avec prudence.


## D. Limites
CIC-IDS2017 est ancien et ses labels sont imparfaits. Un seul jeu de données : la généralisation n'est pas démontrée. Seuils pris sur le test pour les comparaisons à FPR égal. 5 graines, sans test statistique dans cette fiche. Écart de causalité du pas de 15 s à valider à quatre.
