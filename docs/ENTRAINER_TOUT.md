# Tout entraîner et tout faire marcher

Un seul script pilote tout : `scripts/train_all.py`. Il lance les commandes de l'équipe et les nôtres dans le bon ordre, reprend où il s'est arrêté et garde un journal par étape.

```bash
python -m scripts.train_all --list                 # les 32 étapes, dans l'ordre
python -m scripts.train_all --quick                # vérifie la chaîne sur données factices (~5 min)
python -m scripts.train_all --dry-run              # affiche les commandes sans rien lancer
python -m scripts.train_all                        # tout, sur les vraies données
python -m scripts.train_all --only xgb_v3 rf       # seulement ces étapes
python -m scripts.train_all --from egraphsage_mlp_feat --skip data_p2
python -m scripts.train_all --keep-going           # ne s'arrête pas à la première erreur
python -m scripts.train_all --force                # refait même ce qui est déjà terminé
python -m scripts.train_all --with-optional        # inclut les étapes optionnelles (P2, E6 B1, multiclasse GNN)
```

État : `logs/train_all/state.json` ; journaux : `logs/train_all/<étape>.log`.

## 0. Prérequis

1. **Python 3.11+**, puis `pip install -r requirements.txt` (et `requirements-platform.txt` pour NetAegis).
2. **Piège torch / torch_geometric** : avec `torch` 2.16 et `torch_geometric` 2.8.1 on obtient `module 'torch.jit' has no attribute 'script'`. Solution : `pip install "torch==2.8.0"`. Sous Windows/Linux CPU : `pip install torch==2.8.0` suffit.
3. **Données brutes CIC-IDS2017** (les 8 fichiers `*.pcap_ISCX.csv`, version « GeneratedLabelledFlows/TrafficLabelling ») dans `data/raw/GeneratedLabelledFlows/TrafficLabelling/`.
4. Les prédictions déjà calculées (`predictions/e_graphsage/`, `predictions/sage_gat_gcn/`) et les points de contrôle `models/mlp_feat_det_v3_seed*.pt` ne sont **pas** dans Git (trop gros). Ils servent au tableau comparatif et au tableau de bord ; on peut les recalculer avec les étapes 12 à 16.

## 1. Ordre des étapes

| Groupe | Étapes | Durée indicative |
|---|---|---|
| 1. Données V3 | `data_build`, `data_relabel`, `data_labels_v2`, `data_split_v3`, (`data_p2`), `check_real` | de quelques minutes à ~1 h chacune |
| 2. Modèles classiques | `xgb_v3`, `rf`, `multi_xgb`, `multi_rf`, `multi_eval` | plusieurs heures |
| 3. E-GraphSAGE | `egraphsage_mlp_feat`, `egraphsage_mlp_only`, (`egraphsage_e6_B1`), `egraphsage_linear` | plusieurs heures (5 graines) |
| 4. GNN comparatifs | `m2_baselines`, (`m2_multiclass`), `m2_handoff`, `m2_bootstrap`, `m2_perf_time`, `m2_fpr_day`, `m2_report` | plusieurs heures puis quelques minutes |
| 5. M3 auto-supervisé | `m3_gnn_train`, `m3_embeddings`, `m3_ssl` | 30 min à quelques heures |
| 6. NetAegis | `netaegis_cic` | 30 min à plusieurs heures (`--no-gnn` pour aller plus vite) |
| 7. Expériences | `exp_all`, `exp_shap`, `exp_gnnexplainer`, `exp_robustness` | plusieurs heures |
| 8. Bilan | `leaderboard`, `tests` | secondes à 1 min |

Les durées sont des ordres de grandeur : elles dépendent de la machine (GPU ou pas). Les modèles tabulaires de l'équipe sont reprenables ; relancez simplement la même commande.

## 2. Ce qui est vérifié, et ce qui ne l'est pas

- **Testé** : `--list`, `--dry-run`, `--quick` (9 étapes de bout en bout sur données factices/synthétiques), les tests (`pytest`), le démarrage de la plateforme et un scan de PCAP.
- **Non testé ici** : toutes les étapes sur les **vraies données** CIC-IDS2017 (pas de CSV dans l'environnement de test). Les commandes viennent des `--help`/docstrings des scripts de l'équipe.
- **Non couvert par `--quick`** : les étapes des groupes 1 et 2, E-GraphSAGE de M1 (le train factice de l'équipe est 100 % bénin, le script ne peut pas s'y entraîner), le groupe M2 hors `m2_baselines`.
- **À confirmer avec M1** : les options de `egraphsage_e6_B1` (graphe IP+port, remappage 0) sont reconstituées depuis `scripts/e6_table.py`.
- **À vérifier avec M3** : `exp_all --source real` lit `data/processed/` selon `configs/m3.yaml`/`experiments.yaml`. Si votre split V3 est ailleurs, adaptez `data_source`/chemins dans ces fichiers.
- Les modèles de démonstration de `models/netaegis/` sont entraînés sur des données **simulées**. Seule l'étape `netaegis_cic` les remplace par des modèles issus de CIC-IDS2017.

## 3. Étape par étape (sans `train_all`)

```bash
# 1. Données V3
python -m src.data.build
python -m src.data.relabel
python -m src.data.labels_v2
python -m src.data.split_v3
python -m src.models.check_real              # doit n'afficher que [OK]

# 2. Modèles classiques
python -m src.models.xgb_v3
python -m src.models.rf
python -m src.models.multiclass train xgboost
python -m src.models.multiclass train rf
python -m src.models.multiclass evaluate

# 3. E-GraphSAGE
python -m src.models.train_egraphsage --head mlp_feat --tag mlp_feat_det_v3 --out predictions/e_graphsage
python -m src.models.train_egraphsage --head mlp_only --tag mlp_only_det_v3 --out predictions/e_graphsage
python -m src.models.train_egraphsage --out predictions/e_graphsage          # version de l'article

# 4. GNN comparatifs
python scripts/run_m2_gnn_baselines.py --out-dir predictions/sage_gat_gcn
python scripts/run_m2_paired_bootstrap.py ; python scripts/run_m2_perf_over_time.py
python scripts/run_m2_fixed_fpr_per_day.py ; python scripts/run_m2_report.py

# 5. M3
python -m src.models.gnn_train --model e_graphsage --seeds 42
python -m src.models.export_embeddings --model e_graphsage
python -m src.models.ssl_train --source real --encoder egraphsage

# 6. NetAegis
python -m netaegis.ml.train --source cic --csv-dir data/raw/GeneratedLabelledFlows/TrafficLabelling

# 7. Expériences et explications
python -m src.experiments.run e1 e2 e3 e4 e5 e6 e7 --source real
python -m src.explain.shap_analysis ; python -m src.explain.gnn_explainer ; python -m src.eval.robustness

# 8. Bilan
python -m scripts.predictions_leaderboard
pytest
```

Les arguments exacts de chaque commande sont dans `scripts/train_all.py` (liste `STEPS`).

## 4. Faire tourner la plateforme

```bash
pip install -r requirements-platform.txt
uvicorn netaegis.main:app --host 0.0.0.0 --port 8000     # http://localhost:8000
streamlit run app/streamlit_app.py                         # tableau de bord M3
```

Mode d'emploi complet (VM Kali, Windows, capteur, API) : `docs/NetAegis_Guide_Equipe.pdf`. Sur le capteur, le dossier à surveiller se passe ainsi : `--watch C:\captures --delete`.

## 5. Problèmes fréquents

| Symptôme | Cause / solution |
|---|---|
| `module 'torch.jit' has no attribute 'script'` | `pip install "torch==2.8.0"` |
| `XGBoostError` au chargement d'un modèle (Windows) | modèles de démo ré-exportés au format portable ; réentraîner avec `netaegis.ml.train` si besoin |
| `AttributeError: 'float' object has no attribute 'encode'` | corrigé dans `netaegis/ingest/csvio.py` (IP manquantes) |
| Dates très lentes à lire | corrigé (`_parse_ts`) |
| Étape en échec | lire `logs/train_all/<étape>.log`, corriger, relancer (`--from <étape>`) |
| `Aucune prédiction trouvée` | copier les `.parquet` dans `predictions/<dossier>/` (voir README) |
