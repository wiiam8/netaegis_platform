# Seuil choisi sur la validation (FPR ≤ 1 % sur la validation), appliqué au test

| Modèle | TPR test | FPR test |
|---|---|---|
| Graphe hôtes (principal) | 0.951 (0.898–0.994) | 0.013 (0.006–0.021) |
| Graphe IP+port | 0.730 (0.551–0.945) | 0.007 (0.007–0.008) |
| MLP sans graphe | 0.409 (0.358–0.512) | 0.009 (0.008–0.010) |

La validation V3 ne contient ni DDoS, ni DoS Hulk, ni PortScan : le FPR visé (1 %) n'est pas forcément atteint sur le test.
