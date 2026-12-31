# Fiche de synthèse M1 : E-GraphSAGE (Lo et al., IEEE/IFIP NOMS 2022)

*Source : arXiv:2103.16329v8, lu en entier. Le code des auteurs n'a pas été consulté.*

**Problème.** Les NIDS classiques classent chaque flux isolément et ratent les attaques distribuées. E-GraphSAGE traite un flux comme une **arête** d'un graphe (extrémités = nœuds, champs du flux = features d'arête) et étend GraphSAGE de la classification de nœuds à celle d'**arêtes**.

**Algorithme.** Nœuds initialisés à un vecteur de 1 (pas de features de nœud) ; agrégation par la **moyenne** des features des arêtes voisines ; `h = ReLU(W · CONCAT(h_v, h_voisins))` ; K = 2 couches, 128 unités, dropout 0,2 ; embedding d'arête `z_uv = CONCAT(z_u, z_v)` (256 dim.) puis softmax ; entropie croisée, Adam 0,001, voisinage complet. Nœud = (IP, port), IP sources remappées aléatoirement.

**Évaluation de l'article.** 4 jeux IoT, split aléatoire 70/30, une seule exécution, aucun intervalle de confiance. Le split aléatoire place des flux quasi identiques des deux côtés et gonfle les scores.

**Points ambigus.** (1) Éq. 4 : les features d'arête ne sont pas mises à jour entre couches, donc la 2e couche n'apporterait pas de 2e saut si on lit l'équation littéralement. (2) Numéros de ligne incohérents dans le texte. (3) Sens du voisinage non défini. (4) GNNExplainer n'est cité que comme travail futur.

**Ce que le projet en retient.** L'embedding d'arête `CONCAT(z_u, z_v)` appliqué à des flux, comme comparaison de graphe face à XGBoost et au Random Forest de M4, avec un protocole sans fuite : split chronologique V3, graphe causal, 5 graines, test complet et test strict.

**Nos écarts principaux.** Nœud = hôte (IP+port en ablation) ; snapshots causaux (fenêtre 60 s, pas 15 s) à la place de `NeighborLoader` ; message `node_edge` ; perte pondérée et arrêt anticipé ; entraînement reproductible.

**Résultat en une ligne.** TPR@FPR 1 % de 0,94 (graphe d'hôtes) contre 0,41 (MLP sans graphe), mais sous XGBoost (0,99) et le Random Forest (0,98).

*Écarts détaillés, résultats, GNNExplainer et limites : `docs/M1_resultats_et_ecarts.md`.*
