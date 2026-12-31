# Projet GNN-IDS : mode d'emploi complet (E1–E7)

Ce document décrit tout le pipeline et comment le lancer sur les **vraies données CIC-IDS2017**.
**État honnête :** tout le code tourne de bout en bout sur des données *synthétiques au schéma réel* (`--source synthetic`).
Rien n'a encore été exécuté sur le vrai CIC-IDS2017 : les résultats ci-dessous ne sont donc **pas publiables** tant que le run réel n'est pas fait.

## 1. Mettre les vraies données

1. Télécharger CIC-IDS2017 (`GeneratedLabelledFlows.zip`), extraire les 8 CSV dans `data/raw/GeneratedLabelledFlows/TrafficLabelling/`.
2. Générer les données **V3** (référence de l'équipe) dans l'ordre du README, section 3 : `build`, `relabel`, `labels_v2`, `split_v3` (puis `p2` pour E5).
   Vérifier les chiffres de contrôle (README, section 4). Le code de ce document lit V3 par défaut (`src.data.access.load_split`).
3. Vérifier : `python -m src.models.check_real` (doit afficher uniquement [OK] ; sinon il donne la commande à lancer).

> Fusion des dépôts : les modules de ce document qui portent le même nom que ceux de l'équipe ont été conservés sous un autre nom
> (`src/eval/project_metrics.py`, `project_stats.py`, `src/graph/snapshots.py`, `src/models/rf_tabular.py`, `gnn_flow.py`,
> `egraphsage_flow.py`). Voir [docs/FUSION.md](FUSION.md). Pour tout entraîner : [docs/ENTRAINER_TOUT.md](ENTRAINER_TOUT.md).

## 2. Lancer les expériences (source réelle)

```powershell
python -m src.experiments.run e1 e2 e3 e4 e5 e6 e7 --source real
python -m src.explain.shap_analysis --model xgboost --task multi --source real
python -m src.explain.gnn_explainer --source real
python -m src.eval.robustness --source real
python -m src.models.export_embeddings --model e_graphsage        # M1 -> M3
python -m src.models.ssl_train --source real                      # MAE (règle R1)
python -m streamlit run app/streamlit_app.py
```

| Étape | Contenu | Sortie |
|---|---|---|
| E1 | binaire : RF, XGBoost, GraphSAGE, E-GraphSAGE, GAT, GCN, 6 graines, IC bootstrap par blocs, Wilcoxon + Holm | `reports/` |
| E2 | multiclasse, rappel par attaque | `reports/` |
| E3 | graphe contre RF (référence `rf`) | `reports/` |
| E4 | fenêtres 60 s / 300 s / sans fenêtre | `reports/` |
| E5 | généralisation leave-one-day-out (`load_p2`) | `reports/` |
| E6 | ablation du graphe (A/B ± identité) | `reports/` |
| E7 | auto-supervisé contre supervisé | `reports/` |

Durées mesurées dans le sandbox (CPU, synthétique 28 k flux, budget complet) : E1 ≈ 9 min. Sur le vrai jeu (≈ 2,8 M flux) compter
des heures par modèle : utiliser un GPU, ou réduire `graph.max_edges`, `train.steps_per_epoch` et `seeds` dans `configs/experiments.yaml`.
Le mode `--quick` ne sert qu'à vérifier la plomberie (il sous-entraîne les GNN).

## 3. Décisions à valider (règle R3 : méthode figée tôt)

- **Causalité au pas P** : une fenêtre W glisse par pas P = W/4 et ne prédit que le dernier pas. Aucun flux ne voit le futur *au-delà de P*
  (< 1 min, sous la résolution d'horodatage de CIC) mais ce n'est pas du strict flux par flux. À discuter.
- **`edge_skip`** (E-GraphSAGE) : connexion directe des features de l'arête vers la sortie. Écart documenté par rapport à Lo et al. ;
  sans lui, l'E-GraphSAGE fidèle s'effondre en multiclasse sur la synthèse (macro-F1 0,09 contre 0,75). Désactivable : `model.edge_skip: false`.
- **Split** : V1 (par jour) ou V2 (par segment d'attaque, proposé par M4) : à trancher avec M4.
- **Hiérarchie de contexte** : train ne voit que train, val voit train+val, test voit tout (guide §5.2), testé dans `tests/test_graph_causal.py`.

## 4. Limites constatées sur la synthèse (à re-vérifier sur le réel)

- **Les GNN n'utilisent presque pas la structure** : PR-AUC E-GraphSAGE 0,978 avec contexte, 0,980 sans contexte, 0,972 avec voisins mélangés
  (`reports/robustness.md`). Sur la synthèse, les features du flux suffisent. À confirmer sur le réel avant de conclure quoi que ce soit en E3/E6.
- **GNNExplainer non validé** : le retrait des flux jugés importants ne fait pas plus baisser la probabilité que le retrait au hasard
  (`reports/gnn_explainer_validation.md`). Cohérent avec le point précédent (le modèle ne s'appuie pas sur les voisins), mais l'explicateur
  n'est pas démontré fiable : ne pas présenter ses résultats comme une preuve.
- Les seuils de significativité : avec 5 graines, Wilcoxon exact ne peut pas descendre sous p = 0,0625 ; il en faut 6.

## 5. Règles du guide respectées

R1 : le MAE n'est publiable que sur l'encodeur réel (embeddings factices marqués « non publiable »). R2 : Zeek = démonstration seulement,
aucune métrique de détection. R3 : voir §3.
