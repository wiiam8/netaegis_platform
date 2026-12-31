# Comparaison des prédictions (test V3)

Moyenne ± écart-type sur les graines, calculées sur `score` (les seuils de `y_pred` diffèrent d'une graine à l'autre).
Prédictions hors ligne sur CIC-IDS2017 : ni temps réel, ni validation en conditions réelles. XGBoost reste le meilleur modèle global (voir `reports/xgboost_v3.md`).

| Modèle | Graines | Flux | PR-AUC | ROC-AUC | TPR à FPR ≤ 1 % |
|---|---:|---:|---:|---:|---:|
| `sage_gat_gcn/gcn_det_v3` | 5 | 631 557 | 0.9896 ± 0.0020 | 0.9950 | 0.9831 ± 0.0031 |
| `sage_gat_gcn/gat_det_v3` | 5 | 631 557 | 0.9852 ± 0.0048 | 0.9934 | 0.9653 ± 0.0182 |
| `e_graphsage/mlp_feat_det_v3` | 5 | 631 557 | 0.9671 ± 0.0059 | 0.9953 | 0.9356 ± 0.0041 |
| `sage_gat_gcn/sage_det_v3` | 5 | 631 557 | 0.9665 ± 0.0143 | 0.9919 | 0.9349 ± 0.0828 |
| `e_graphsage/e6_B1_det_v3` | 5 | 631 557 | 0.9137 ± 0.0420 | 0.9896 | 0.7558 ± 0.1473 |
| `e_graphsage/mlp_only_det_v3` | 5 | 631 557 | 0.7145 ± 0.0414 | 0.9534 | 0.4109 ± 0.0592 |
