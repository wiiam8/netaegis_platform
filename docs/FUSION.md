# Fusion des dépôts

Ce dépôt réunit `M4l1k40/projet-gnn-ids` (équipe, commit 58a1f78, PR #30) et `wiiam8/netaegis_platform` (M3 + projet complet + plateforme NetAegis), plus les prédictions et points de contrôle fournis en pièces jointes.

**Règle** : en cas de fichier de même nom, la version de l'équipe gagne ; la nôtre est conservée sous un autre nom pour que le code qui en dépend continue de marcher.

| Notre fichier | Devenu | Raison |
|---|---|---|
| `src/eval/metrics.py` | `src/eval/project_metrics.py` | l'équipe a son propre `metrics.py` |
| `src/eval/stats.py` | `src/eval/project_stats.py` | idem |
| `src/graph/build.py` | `src/graph/snapshots.py` | idem |
| `src/models/rf.py` | `src/models/rf_tabular.py` | le `rf.py` de l'équipe (V3, 5 graines) est conservé |
| `src/models/sage_gat_gcn.py` | `src/models/gnn_flow.py` | version M2 de l'équipe conservée |
| `src/models/e_graphsage.py` | `src/models/egraphsage_flow.py` | version M1 de l'équipe conservée |

Les imports de nos modules (`netaegis/ml/gnn.py`, `src/eval/protocol.py`, `robustness.py`, `src/experiments/run.py`, `src/explain/*`, `export_embeddings.py`, `gnn_train.py`) ont été redirigés vers ces nouveaux noms.

Ajoutés : `app/data_access.py` (lit aussi `predictions/<dossier>/<tag>_seed*.parquet`), `scripts/train_all.py`, `scripts/predictions_leaderboard.py`, `netaegis/` (plateforme), `models/netaegis/` (modèles de démo, simulés), `.gitattributes` (fins de ligne LF).

Prédictions (30 fichiers, 631 557 flux, 8,27 % d'attaques, mêmes `flow_id`, empreintes conformes aux `MANIFEST.csv`) : doublons identiques écartés. Elles restent hors Git (`predictions/` ignoré) ; les 5 `mlp_feat_det_v3_seed*.pt` vont dans `models/` (ignorés aussi).
