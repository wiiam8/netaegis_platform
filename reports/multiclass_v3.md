# Évaluation multiclasse V3

## Protocole

- Split V3, labels d'origine; 11 classes retenues (seuil 50 en train et test): BENIGN, Bot, DDoS, DoS Hulk, DoS Slowhttptest, DoS slowloris, FTP-Patator, PortScan, SSH-Patator, Web Attack - Brute Force, Web Attack - XSS.
- XGBoost: essai 24, 199 rounds fixes, `multi:softprob`, poids équilibrés calculés sur le train complet.
- Random Forest: 100 arbres, `max_samples=0,5`, `min_samples_leaf=5`, `class_weight=balanced_subsample`.
- Cinq graines: 42–46. Aucun fit hors-pli ni seuil; décision par argmax.
- Le Macro-F1 exclut les flux dont la vraie classe est hors des 11; le MCC et la précision par classe les conservent comme erreurs possibles.
- Le test strict correspond à `seen_in_train == False`.

## Poids de classes XGBoost

Formule équilibrée: `N / (K × n_classe)`, avec N=1,642,910 flux retenus et K=11 classes.

| Classe | Effectif train complet | Poids |
|---|---:|---:|
| BENIGN | 1,314,771 | 0.1136 |
| Bot | 1,174 | 127.2193 |
| DDoS | 76,815 | 1.9444 |
| DoS Hulk | 138,074 | 1.0817 |
| DoS Slowhttptest | 3,300 | 45.2592 |
| DoS slowloris | 3,478 | 42.9429 |
| FTP-Patator | 4,764 | 31.3509 |
| PortScan | 95,698 | 1.5607 |
| SSH-Patator | 3,539 | 42.2027 |
| Web Attack - Brute Force | 905 | 165.0337 |
| Web Attack - XSS | 392 | 381.0088 |
| Maximum | 392 | 381.0088 (Web Attack - XSS) |

Le Random Forest utilise `class_weight=balanced_subsample`.

## Comparaison globale

| Vue | Modèle | Macro-F1 avec Bot | Macro-F1 sans Bot | MCC |
|---|---|---:|---:|---:|
| test_complet | rf | 0.7343 ± 0.0028 / 0.7335 | 0.8078 ± 0.0030 / 0.8068 | 0.9126 ± 0.0036 / 0.9116 |
| test_complet | xgboost | 0.7542 ± 0.0009 / 0.7542 | 0.8296 ± 0.0010 / 0.8296 | 0.9631 ± 0.0011 / 0.9633 |
| test_strict | rf | 0.6699 ± 0.0042 / 0.6699 | 0.7369 ± 0.0046 / 0.7369 | 0.8888 ± 0.0037 / 0.8894 |
| test_strict | xgboost | 0.6914 ± 0.0023 / 0.6917 | 0.7606 ± 0.0025 / 0.7608 | 0.9360 ± 0.0019 / 0.9364 |

## Précision, rappel et F1 par classe — Test complet

| Modèle | Classe | Effectif vrai | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|
| rf | BENIGN | 579,357 | 0.9956 ± 0.0004 / 0.9956 | 0.9915 ± 0.0007 / 0.9913 | 0.9935 ± 0.0003 / 0.9934 |
| rf | Bot | 476 | 0.0000 ± 0.0000 / 0.0000 | 0.0000 ± 0.0000 / 0.0000 | 0.0000 ± 0.0000 / 0.0000 |
| rf | DDoS | 12,501 | 0.9976 ± 0.0004 / 0.9975 | 0.9953 ± 0.0001 / 0.9953 | 0.9965 ± 0.0002 / 0.9964 |
| rf | DoS Hulk | 14,152 | 0.9169 ± 0.0107 / 0.9183 | 0.8193 ± 0.0021 / 0.8194 | 0.8653 ± 0.0036 / 0.8655 |
| rf | DoS Slowhttptest | 1,205 | 0.9136 ± 0.0026 / 0.9141 | 0.8828 ± 0.0004 / 0.8830 | 0.8980 ± 0.0012 / 0.8983 |
| rf | DoS slowloris | 714 | 0.9755 ± 0.0016 / 0.9752 | 0.4683 ± 0.0186 / 0.4762 | 0.6327 ± 0.0172 / 0.6403 |
| rf | FTP-Patator | 1,579 | 0.9934 ± 0.0006 / 0.9930 | 0.9943 ± 0.0004 / 0.9943 | 0.9939 ± 0.0004 / 0.9937 |
| rf | PortScan | 20,046 | 0.9429 ± 0.0099 / 0.9459 | 0.9966 ± 0.0000 / 0.9967 | 0.9690 ± 0.0053 / 0.9706 |
| rf | SSH-Patator | 1,192 | 0.9819 ± 0.0167 / 0.9895 | 0.9505 ± 0.0021 / 0.9505 | 0.9659 ± 0.0073 / 0.9696 |
| rf | Web Attack - Brute Force | 260 | 0.7432 ± 0.0186 / 0.7444 | 0.5177 ± 0.0052 / 0.5154 | 0.6102 ± 0.0080 / 0.6091 |
| rf | Web Attack - XSS | 66 | 0.1051 ± 0.0039 / 0.1040 | 0.2788 ± 0.0173 / 0.2727 | 0.1526 ± 0.0065 / 0.1506 |
| xgboost | BENIGN | 579,357 | 0.9976 ± 0.0002 / 0.9976 | 0.9987 ± 0.0000 / 0.9987 | 0.9981 ± 0.0001 / 0.9982 |
| xgboost | Bot | 476 | 0.0000 ± 0.0000 / 0.0000 | 0.0000 ± 0.0000 / 0.0000 | 0.0000 ± 0.0000 / 0.0000 |
| xgboost | DDoS | 12,501 | 0.9927 ± 0.0002 / 0.9927 | 0.9977 ± 0.0000 / 0.9977 | 0.9952 ± 0.0001 / 0.9952 |
| xgboost | DoS Hulk | 14,152 | 0.9874 ± 0.0003 / 0.9875 | 0.8724 ± 0.0072 / 0.8737 | 0.9263 ± 0.0041 / 0.9272 |
| xgboost | DoS Slowhttptest | 1,205 | 0.8014 ± 0.0007 / 0.8015 | 0.8846 ± 0.0000 / 0.8846 | 0.8410 ± 0.0004 / 0.8410 |
| xgboost | DoS slowloris | 714 | 0.8726 ± 0.0324 / 0.8592 | 0.7608 ± 0.0006 / 0.7605 | 0.8126 ± 0.0137 / 0.8068 |
| xgboost | FTP-Patator | 1,579 | 0.9812 ± 0.0005 / 0.9813 | 0.9956 ± 0.0000 / 0.9956 | 0.9883 ± 0.0003 / 0.9884 |
| xgboost | PortScan | 20,046 | 0.9498 ± 0.0048 / 0.9502 | 0.9966 ± 0.0000 / 0.9966 | 0.9726 ± 0.0025 / 0.9729 |
| xgboost | SSH-Patator | 1,192 | 0.9745 ± 0.0016 / 0.9747 | 0.9678 ± 0.0005 / 0.9681 | 0.9711 ± 0.0008 / 0.9714 |
| xgboost | Web Attack - Brute Force | 260 | 0.5984 ± 0.0369 / 0.6000 | 0.6692 ± 0.0086 / 0.6692 | 0.6314 ± 0.0232 / 0.6327 |
| xgboost | Web Attack - XSS | 66 | 0.1146 ± 0.0086 / 0.1139 | 0.2636 ± 0.0203 / 0.2727 | 0.1598 ± 0.0119 / 0.1607 |

## Précision, rappel et F1 par classe — Test strict

| Modèle | Classe | Effectif vrai | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|
| rf | BENIGN | 448,521 | 0.9944 ± 0.0005 / 0.9943 | 0.9951 ± 0.0005 / 0.9952 | 0.9947 ± 0.0003 / 0.9948 |
| rf | Bot | 476 | 0.0000 ± 0.0000 / 0.0000 | 0.0000 ± 0.0000 / 0.0000 | 0.0000 ± 0.0000 / 0.0000 |
| rf | DDoS | 12,494 | 0.9976 ± 0.0004 / 0.9975 | 0.9953 ± 0.0001 / 0.9953 | 0.9965 ± 0.0002 / 0.9964 |
| rf | DoS Hulk | 11,601 | 0.9517 ± 0.0059 / 0.9532 | 0.7796 ± 0.0026 / 0.7797 | 0.8571 ± 0.0010 / 0.8574 |
| rf | DoS Slowhttptest | 1,205 | 0.9136 ± 0.0026 / 0.9141 | 0.8828 ± 0.0004 / 0.8830 | 0.8980 ± 0.0012 / 0.8983 |
| rf | DoS slowloris | 714 | 0.9755 ± 0.0016 / 0.9752 | 0.4683 ± 0.0186 / 0.4762 | 0.6327 ± 0.0172 / 0.6403 |
| rf | FTP-Patator | 1,093 | 0.9932 ± 0.0008 / 0.9927 | 0.9918 ± 0.0006 / 0.9918 | 0.9925 ± 0.0006 / 0.9922 |
| rf | PortScan | 348 | 0.1913 ± 0.0254 / 0.1973 | 0.8069 ± 0.0013 / 0.8075 | 0.3086 ± 0.0338 / 0.3172 |
| rf | SSH-Patator | 651 | 0.9741 ± 0.0194 / 0.9801 | 0.9094 ± 0.0039 / 0.9094 | 0.9405 ± 0.0075 / 0.9434 |
| rf | Web Attack - Brute Force | 252 | 0.7313 ± 0.0192 / 0.7326 | 0.5024 ± 0.0053 / 0.5000 | 0.5955 ± 0.0082 / 0.5943 |
| rf | Web Attack - XSS | 66 | 0.1051 ± 0.0039 / 0.1040 | 0.2788 ± 0.0173 / 0.2727 | 0.1526 ± 0.0065 / 0.1506 |
| xgboost | BENIGN | 448,521 | 0.9969 ± 0.0003 / 0.9970 | 0.9986 ± 0.0000 / 0.9986 | 0.9977 ± 0.0001 / 0.9978 |
| xgboost | Bot | 476 | 0.0000 ± 0.0000 / 0.0000 | 0.0000 ± 0.0000 / 0.0000 | 0.0000 ± 0.0000 / 0.0000 |
| xgboost | DDoS | 12,494 | 0.9928 ± 0.0002 / 0.9928 | 0.9977 ± 0.0000 / 0.9977 | 0.9953 ± 0.0001 / 0.9952 |
| xgboost | DoS Hulk | 11,601 | 0.9868 ± 0.0003 / 0.9869 | 0.8443 ± 0.0088 / 0.8459 | 0.9100 ± 0.0052 / 0.9111 |
| xgboost | DoS Slowhttptest | 1,205 | 0.8014 ± 0.0007 / 0.8015 | 0.8846 ± 0.0000 / 0.8846 | 0.8410 ± 0.0004 / 0.8410 |
| xgboost | DoS slowloris | 714 | 0.8726 ± 0.0324 / 0.8592 | 0.7608 ± 0.0006 / 0.7605 | 0.8126 ± 0.0137 / 0.8068 |
| xgboost | FTP-Patator | 1,093 | 0.9733 ± 0.0007 / 0.9731 | 0.9936 ± 0.0000 / 0.9936 | 0.9833 ± 0.0004 / 0.9833 |
| xgboost | PortScan | 348 | 0.2099 ± 0.0163 / 0.2106 | 0.8017 ± 0.0000 / 0.8017 | 0.3324 ± 0.0206 / 0.3335 |
| xgboost | SSH-Patator | 651 | 0.9614 ± 0.0017 / 0.9608 | 0.9410 ± 0.0008 / 0.9416 | 0.9511 ± 0.0009 / 0.9510 |
| xgboost | Web Attack - Brute Force | 252 | 0.5871 ± 0.0373 / 0.5887 | 0.6587 ± 0.0089 / 0.6587 | 0.6204 ± 0.0235 / 0.6217 |
| xgboost | Web Attack - XSS | 66 | 0.1169 ± 0.0086 / 0.1154 | 0.2636 ± 0.0203 / 0.2727 | 0.1620 ± 0.0119 / 0.1622 |

## Confusion — graine 42, normalisée par ligne

### rf

| Vraie classe | BENIGN | Bot | DDoS | DoS Hulk | DoS Slowhttptest | DoS slowloris | FTP-Patator | PortScan | SSH-Patator | Web Attack - Brute Force | Web Attack - XSS | HORS_11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BENIGN | 99.1% | 0.7% | 0.0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Bot | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| DDoS | 0.5% | 0.0% | 99.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| DoS Hulk | 10.3% | 0.0% | 0.0% | 81.6% | 0.0% | 0.0% | 0.0% | 8.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| DoS Slowhttptest | 11.0% | 0.0% | 0.0% | 0.0% | 88.3% | 0.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.2% | 0.0% |
| DoS slowloris | 46.6% | 0.0% | 0.0% | 0.0% | 4.6% | 48.7% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| FTP-Patator | 0.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 99.4% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% |
| PortScan | 0.3% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 99.7% | 0.0% | 0.0% | 0.0% | 0.0% |
| SSH-Patator | 4.9% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 95.1% | 0.0% | 0.0% | 0.0% |
| Web Attack - Brute Force | 1.9% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 52.3% | 45.8% | 0.0% |
| Web Attack - XSS | 16.7% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 53.0% | 30.3% | 0.0% |
| HORS_11 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
### xgboost

| Vraie classe | BENIGN | Bot | DDoS | DoS Hulk | DoS Slowhttptest | DoS slowloris | FTP-Patator | PortScan | SSH-Patator | Web Attack - Brute Force | Web Attack - XSS | HORS_11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BENIGN | 99.9% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Bot | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| DDoS | 0.2% | 0.0% | 99.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| DoS Hulk | 5.7% | 0.0% | 0.0% | 86.2% | 0.0% | 0.1% | 0.0% | 7.3% | 0.0% | 0.6% | 0.0% | 0.0% |
| DoS Slowhttptest | 10.7% | 0.0% | 0.0% | 0.0% | 88.5% | 0.7% | 0.0% | 0.0% | 0.0% | 0.1% | 0.1% | 0.0% |
| DoS slowloris | 1.8% | 0.0% | 0.0% | 0.0% | 22.1% | 76.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| FTP-Patator | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 99.6% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% |
| PortScan | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 99.7% | 0.0% | 0.0% | 0.0% | 0.0% |
| SSH-Patator | 2.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.6% | 0.0% | 96.8% | 0.0% | 0.0% | 0.0% |
| Web Attack - Brute Force | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 66.5% | 33.5% | 0.0% |
| Web Attack - XSS | 10.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 60.6% | 28.8% | 0.0% |
| HORS_11 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Cinq paires les plus confondues

Comptages agrégés sur cinq graines; les directions sont distinctes.

| Modèle | Vraie classe | Classe prédite | Confusions |
|---|---|---|---:|
| rf | BENIGN | Bot | 18,665 |
| rf | DoS Hulk | BENIGN | 6,736 |
| rf | DoS Hulk | PortScan | 6,049 |
| rf | BENIGN | DoS Hulk | 5,265 |
| rf | Bot | BENIGN | 2,380 |
| xgboost | DoS Hulk | PortScan | 5,220 |
| xgboost | DoS Hulk | BENIGN | 3,275 |
| xgboost | Bot | BENIGN | 2,380 |
| xgboost | BENIGN | Bot | 1,396 |
| xgboost | DoS slowloris | DoS Slowhttptest | 793 |

## Classes hors des 11 — graine 42

Ces flux restent dans le test; ils sont exclus du Macro-F1.

| Modèle | Classe vraie | Flux | Répartition des classes prédites |
|---|---|---:|---|
| rf | Infiltration | 9 | BENIGN=9 |
| xgboost | Infiltration | 9 | BENIGN=9 |

## Plis non utilisés et classes absentes

Les plis purgés ne servent ni à entraîner ni à sélectionner un seuil: des classes y sont absentes du train restant.

| Pli V3 | Classe absente | Flux hors pli avant purge | Flux tenus dans le pli | Cause |
|---:|---|---:|---:|---|
| 0 | PortScan | 76,558 | 19,140 | purge complète des flux hors pli |
| 0 | Web Attack - Brute Force | 724 | 181 | purge complète des flux hors pli |
| 2 | DoS Slowhttptest | 2,640 | 660 | purge complète des flux hors pli |
| 3 | DoS Hulk | 110,459 | 27,615 | purge complète des flux hors pli |
| 3 | PortScan | 76,559 | 19,139 | purge complète des flux hors pli |
| 4 | DDoS | 61,452 | 15,363 | purge complète des flux hors pli |
| 4 | SSH-Patator | 2,832 | 707 | purge complète des flux hors pli |

## Limites

- Résultats provisoires : version des labels et traitement de Bot à confirmer à quatre.
- Bot n'est pas mesurable de manière fiable en raison de la contradiction connue entre labels.
- Classes ayant moins de 100 flux en test strict : Web Attack - XSS (66).
- Une seule configuration RF; aucune recherche d'hyperparamètres multiclasse.
- Les plis sont inutilisés car des classes sont absentes après purge; aucun seuil n'est calibré.
- Le poids équilibré maximal est 381.01 (>100); un plafond à 100 ou une racine carrée peuvent être testés plus tard, sans modification du présent protocole.
