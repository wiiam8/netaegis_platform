# Synthèse Évaluation M2 — Variantes V3

> Note méthodologique : Tags déterministes actifs : e6_B1_det_v3, gat_det_v3, gcn_det_v3, mlp_feat_det_v3, mlp_only_det_v3, sage_det_v3.

## 1. Tableau comparatif multi-graines (test complet et test strict)

   model_dir             tag  n_seeds  pr_auc_mean  pr_auc_std  roc_auc_mean  roc_auc_std  tpr_at_fpr_0.01_mean  tpr_at_fpr_0.01_std  fpr_at_tpr_0.95_mean  fpr_at_tpr_0.95_std  f1_mean  f1_std  strict_pr_auc_mean  strict_pr_auc_std  strict_tpr_at_fpr_0.01_mean  strict_tpr_at_fpr_0.01_std
 e_graphsage    e6_B1_det_v3        5       0.9137      0.0420        0.9896       0.0040                0.7558               0.1473                0.0314               0.0152   0.7130  0.1548              0.9405             0.0457                       0.8857                      0.0510
 e_graphsage mlp_feat_det_v3        5       0.9671      0.0059        0.9953       0.0011                0.9356               0.0041                0.0219               0.0126   0.8945  0.0381              0.9590             0.0069                       0.9240                      0.0473
 e_graphsage mlp_only_det_v3        5       0.7145      0.0414        0.9534       0.0077                0.4109               0.0592                0.1632               0.0230   0.5230  0.0705              0.7650             0.0183                       0.5971                      0.0173
       rf_v3   rf_bin_b0__rf       10       0.9885      0.0002        0.9940       0.0001                0.9818               0.0013                0.0005               0.0000   0.9355  0.0076              0.9790             0.0003                       0.9759                      0.0015
sage_gat_gcn      gat_det_v3        5       0.9852      0.0048        0.9934       0.0018                0.9653               0.0182                0.0041               0.0080   0.9224  0.0657              0.9817             0.0049                       0.9748                      0.0069
sage_gat_gcn      gcn_det_v3        5       0.9896      0.0020        0.9950       0.0014                0.9831               0.0031                0.0009               0.0011   0.9475  0.0746              0.9849             0.0030                       0.9761                      0.0036
sage_gat_gcn     sage_det_v3        5       0.9665      0.0143        0.9919       0.0034                0.9349               0.0828                0.0180               0.0261   0.7944  0.1336              0.9743             0.0163                       0.9518                      0.0482
  xgboost_v3  xgb_bin_b0__v3       10       0.9936      0.0004        0.9987       0.0002                0.9881               0.0003                0.0002               0.0000   0.9711  0.0006              0.9872             0.0006                       0.9784                      0.0005
  xgboost_v3 xgb_bin_v2a__v3       10       0.9986      0.0001        0.9997       0.0000                0.9967               0.0002                0.0003               0.0000   0.9642  0.0010              0.9958             0.0002                       0.9926                      0.0005
  xgboost_v3 xgb_bin_v2b__v3       10       0.9828      0.0013        0.9956       0.0006                0.9386               0.0033                0.0172               0.0035   0.9357  0.0018              0.9546             0.0033                       0.8971                      0.0035

## 2. Recall moyen et écart-type par type d'attaque

   model_dir             tag  Bot_mean  Bot_std  DDoS_mean  DDoS_std  DoS Hulk_mean  DoS Hulk_std  DoS Slowhttptest_mean  DoS Slowhttptest_std  DoS slowloris_mean  DoS slowloris_std  FTP-Patator_mean  FTP-Patator_std  Infiltration_mean  Infiltration_std  PortScan_mean  PortScan_std  SSH-Patator_mean  SSH-Patator_std  Web Attack - Brute Force_mean  Web Attack - Brute Force_std  Web Attack - XSS_mean  Web Attack - XSS_std
 e_graphsage    e6_B1_det_v3    0.0000   0.0000     0.8295    0.2520         0.6612        0.3099                 0.6032                0.3434              0.8599             0.1205            0.9992           0.0003             0.0222            0.0497         0.3733        0.3603            0.9951           0.0062                         0.9269                        0.0438                 0.9121                0.0873
 e_graphsage mlp_feat_det_v3    0.1172   0.0054     0.7891    0.0072         0.6688        0.2459                 0.8936                0.0004              0.9955             0.0023            0.9995           0.0003             0.4000            0.2558         0.9958        0.0091            0.9951           0.0100                         0.9423                        0.0293                 0.8273                0.0083
 e_graphsage mlp_only_det_v3    0.0000   0.0000     0.7692    0.0491         0.3213        0.0293                 0.4536                0.3882              0.7255             0.0586            0.7672           0.2033             0.2000            0.0497         0.2387        0.4179            0.4881           0.0058                         0.3923                        0.4566                 0.3667                0.4675
       rf_v3   rf_bin_b0__rf    0.0000   0.0000     0.9967    0.0004         0.9863        0.0010                 0.9161                0.0019              0.9817             0.0010            0.9968           0.0006             0.7778            0.0000         0.9983        0.0004            0.9747           0.0017                         1.0000                        0.0000                 0.9061                0.0096
sage_gat_gcn      gat_det_v3    0.0000   0.0000     1.0000    0.0000         0.9920        0.0045                 0.8835                0.0056              0.8555             0.1507            0.9994           0.0000             0.0667            0.0609         0.9798        0.0447            0.6555           0.1463                         0.9323                        0.0034                 0.8212                0.0068
sage_gat_gcn      gcn_det_v3    0.0000   0.0000     1.0000    0.0000         0.9975        0.0044                 0.8828                0.0058              0.8826             0.1473            0.9929           0.0102             0.0000            0.0000         0.8286        0.3302            0.7233           0.1244                         0.9408                        0.0356                 0.8576                0.0799
sage_gat_gcn     sage_det_v3    0.0000   0.0000     0.9039    0.1316         0.8965        0.0870                 0.8850                0.0073              0.7207             0.2044            0.9985           0.0020             0.0444            0.0609         0.3599        0.4928            0.7430           0.2491                         0.9377                        0.0400                 0.8576                0.0799
  xgboost_v3  xgb_bin_b0__v3    0.0000   0.0000     0.9978    0.0001         0.9911        0.0001                 0.9976                0.0003              0.9902             0.0007            0.9962           0.0000             0.9222            0.0537         0.9997        0.0000            0.9901           0.0018                         1.0000                        0.0000                 0.9697                0.0000
  xgboost_v3 xgb_bin_v2a__v3    0.9958   0.0000     0.9978    0.0000         0.9954        0.0011                 0.9991                0.0003              0.9887             0.0008            0.9962           0.0000             1.0000            0.0000         0.9999        0.0000            0.9992           0.0000                         1.0000                        0.0000                 0.9545                0.0000
  xgboost_v3 xgb_bin_v2b__v3    0.9958   0.0000     0.9978    0.0000         0.8262        0.0074                 0.3324                0.0007              0.8839             0.0008            0.6187           0.1340             1.0000            0.0000         0.9998        0.0000            0.7212           0.1227                         0.7981                        0.2579                 0.7500                0.2741

## 3. Bootstrap en blocs temporels (graines 42–46)

   model_dir             tag  seed  pr_auc_est  pr_auc_ci95_low  pr_auc_ci95_high  f1_est  f1_ci95_low  f1_ci95_high
  xgboost_v3  xgb_bin_b0__v3    42      0.9929           0.9701            0.9993  0.9713       0.9412        0.9801
  xgboost_v3  xgb_bin_b0__v3    43      0.9940           0.9791            0.9995  0.9711       0.9503        0.9816
  xgboost_v3  xgb_bin_b0__v3    44      0.9934           0.9831            0.9995  0.9705       0.9555        0.9813
  xgboost_v3  xgb_bin_b0__v3    45      0.9941           0.9753            0.9995  0.9719       0.9262        0.9823
  xgboost_v3  xgb_bin_b0__v3    46      0.9939           0.9813            0.9993  0.9716       0.9523        0.9834
       rf_v3   rf_bin_b0__rf    42      0.9881           0.9548            0.9981  0.9302       0.8685        0.9502
       rf_v3   rf_bin_b0__rf    43      0.9887           0.9643            0.9984  0.9329       0.8980        0.9554
       rf_v3   rf_bin_b0__rf    44      0.9884           0.9724            0.9985  0.9319       0.8992        0.9506
       rf_v3   rf_bin_b0__rf    45      0.9888           0.9618            0.9985  0.9361       0.8537        0.9583
       rf_v3   rf_bin_b0__rf    46      0.9886           0.9660            0.9984  0.9373       0.8983        0.9597
 e_graphsage    e6_B1_det_v3    42      0.8725           0.8054            0.9266  0.6980       0.6019        0.8065
 e_graphsage    e6_B1_det_v3    43      0.8941           0.8271            0.9418  0.5110       0.4000        0.5918
 e_graphsage    e6_B1_det_v3    44      0.9398           0.8871            0.9684  0.7701       0.6086        0.8553
 e_graphsage    e6_B1_det_v3    45      0.8883           0.7577            0.9394  0.6539       0.4880        0.7785
 e_graphsage    e6_B1_det_v3    46      0.9741           0.9521            0.9885  0.9322       0.8663        0.9762
 e_graphsage mlp_feat_det_v3    42      0.9756           0.9379            0.9899  0.9242       0.8330        0.9805
 e_graphsage mlp_feat_det_v3    43      0.9635           0.9225            0.9880  0.8412       0.6954        0.9605
 e_graphsage mlp_feat_det_v3    44      0.9661           0.9356            0.9788  0.9155       0.8413        0.9647
 e_graphsage mlp_feat_det_v3    45      0.9604           0.8951            0.9832  0.9247       0.8234        0.9707
 e_graphsage mlp_feat_det_v3    46      0.9699           0.9447            0.9909  0.8672       0.7683        0.9587
 e_graphsage mlp_only_det_v3    42      0.7806           0.6879            0.8663  0.6486       0.5221        0.7661
 e_graphsage mlp_only_det_v3    43      0.7235           0.5812            0.8240  0.5019       0.2935        0.6759
 e_graphsage mlp_only_det_v3    44      0.7080           0.5604            0.8110  0.4878       0.2978        0.6479
 e_graphsage mlp_only_det_v3    45      0.6836           0.4771            0.7742  0.4893       0.3591        0.6455
 e_graphsage mlp_only_det_v3    46      0.6768           0.5748            0.8089  0.4874       0.3311        0.6613
sage_gat_gcn      gat_det_v3    42      0.9799           0.9517            0.9919  0.8624       0.7459        0.9605
sage_gat_gcn      gat_det_v3    43      0.9838           0.9604            0.9948  0.8447       0.7167        0.9280
sage_gat_gcn      gat_det_v3    44      0.9899           0.9758            0.9982  0.9839       0.9679        0.9921
sage_gat_gcn      gat_det_v3    45      0.9820           0.9455            0.9963  0.9390       0.8345        0.9912
sage_gat_gcn      gat_det_v3    46      0.9906           0.9735            0.9989  0.9822       0.9636        0.9925
sage_gat_gcn      gcn_det_v3    42      0.9880           0.9679            0.9956  0.9848       0.9600        0.9940
sage_gat_gcn      gcn_det_v3    43      0.9891           0.9722            0.9971  0.9575       0.9166        0.9858
sage_gat_gcn      gcn_det_v3    44      0.9875           0.9702            0.9968  0.8163       0.6142        0.9308
sage_gat_gcn      gcn_det_v3    45      0.9914           0.9715            0.9970  0.9889       0.9655        0.9958
sage_gat_gcn      gcn_det_v3    46      0.9919           0.9773            0.9995  0.9903       0.9734        0.9971
sage_gat_gcn     sage_det_v3    42      0.9586           0.8869            0.9910  0.9089       0.8075        0.9732
sage_gat_gcn     sage_det_v3    43      0.9660           0.9471            0.9856  0.6915       0.4465        0.8557
sage_gat_gcn     sage_det_v3    44      0.9882           0.9769            0.9957  0.9638       0.9156        0.9861
sage_gat_gcn     sage_det_v3    45      0.9499           0.8787            0.9803  0.7401       0.5619        0.9144
sage_gat_gcn     sage_det_v3    46      0.9697           0.9389            0.9882  0.6676       0.4899        0.8668

## 4. Tests statistiques appariés et corrections Holm / BH

                        comparison                        test    statistic  p_value_raw                                      detail  p_value_holm  p_value_bh
mlp_feat_det_v3 vs mlp_only_det_v3 wilcoxon_pr_auc_seeds_42_46     0.000000       0.0625             median_diff=0.258145, n_pairs=5           1.0    0.093750
mlp_feat_det_v3 vs mlp_only_det_v3     wilcoxon_f1_seeds_42_46     0.000000       0.0625             median_diff=0.379822, n_pairs=5           1.0    0.093750
mlp_feat_det_v3 vs mlp_only_det_v3              mcnemar_seed42 28284.018904       0.0000 n01=3751, n10=38197, method=chi2_continuity           0.0    0.000000
 mlp_feat_det_v3 vs xgb_bin_b0__v3 wilcoxon_pr_auc_seeds_42_46     0.000000       0.0625            median_diff=-0.027307, n_pairs=5           1.0    0.093750
 mlp_feat_det_v3 vs xgb_bin_b0__v3     wilcoxon_f1_seeds_42_46     0.000000       0.0625            median_diff=-0.054962, n_pairs=5           1.0    0.093750
 mlp_feat_det_v3 vs xgb_bin_b0__v3              mcnemar_seed42  2232.384004       0.0000  n01=7171, n10=2519, method=chi2_continuity           0.0    0.000000
      gat_det_v3 vs xgb_bin_b0__v3 wilcoxon_pr_auc_seeds_42_46     0.000000       0.0625            median_diff=-0.010208, n_pairs=5           1.0    0.093750
      gat_det_v3 vs xgb_bin_b0__v3     wilcoxon_f1_seeds_42_46     3.000000       0.3125            median_diff=-0.032954, n_pairs=5           1.0    0.383523
      gat_det_v3 vs xgb_bin_b0__v3              mcnemar_seed42  9427.207307       0.0000 n01=15558, n10=2507, method=chi2_continuity           0.0    0.000000
      gcn_det_v3 vs xgb_bin_b0__v3 wilcoxon_pr_auc_seeds_42_46     0.000000       0.0625            median_diff=-0.004859, n_pairs=5           1.0    0.093750
      gcn_det_v3 vs xgb_bin_b0__v3     wilcoxon_f1_seeds_42_46     7.000000       1.0000             median_diff=0.013517, n_pairs=5           1.0    1.000000
      gcn_det_v3 vs xgb_bin_b0__v3              mcnemar_seed42   605.287891       0.0000  n01=1065, n10=2544, method=chi2_continuity           0.0    0.000000
     sage_det_v3 vs xgb_bin_b0__v3 wilcoxon_pr_auc_seeds_42_46     0.000000       0.0625            median_diff=-0.028005, n_pairs=5           1.0    0.093750
     sage_det_v3 vs xgb_bin_b0__v3     wilcoxon_f1_seeds_42_46     0.000000       0.0625            median_diff=-0.231759, n_pairs=5           1.0    0.093750
     sage_det_v3 vs xgb_bin_b0__v3              mcnemar_seed42  3030.636050       0.0000  n01=8206, n10=2507, method=chi2_continuity           0.0    0.000000
       gat_det_v3 vs rf_bin_b0__rf wilcoxon_pr_auc_seeds_42_46     3.000000       0.3125            median_diff=-0.004968, n_pairs=5           1.0    0.383523
       gat_det_v3 vs rf_bin_b0__rf     wilcoxon_f1_seeds_42_46     6.000000       0.8125             median_diff=0.002897, n_pairs=5           1.0    0.843750
       gat_det_v3 vs rf_bin_b0__rf              mcnemar_seed42  3136.896114       0.0000 n01=15460, n10=7055, method=chi2_continuity           0.0    0.000000
       gcn_det_v3 vs rf_bin_b0__rf wilcoxon_pr_auc_seeds_42_46     4.000000       0.4375             median_diff=0.000381, n_pairs=5           1.0    0.513587
       gcn_det_v3 vs rf_bin_b0__rf     wilcoxon_f1_seeds_42_46     5.000000       0.6250             median_diff=0.052806, n_pairs=5           1.0    0.675000
       gcn_det_v3 vs rf_bin_b0__rf              mcnemar_seed42  4667.501680       0.0000   n01=955, n10=7080, method=chi2_continuity           0.0    0.000000
     gat_det_v3 vs mlp_feat_det_v3 wilcoxon_pr_auc_seeds_42_46     0.000000       0.0625             median_diff=0.020695, n_pairs=5           1.0    0.093750
     gat_det_v3 vs mlp_feat_det_v3     wilcoxon_f1_seeds_42_46     3.000000       0.3125             median_diff=0.014300, n_pairs=5           1.0    0.383523
     gat_det_v3 vs mlp_feat_det_v3              mcnemar_seed42  3162.760841       0.0000 n01=15349, n10=6950, method=chi2_continuity           0.0    0.000000
          gat_det_v3 vs gcn_det_v3 wilcoxon_pr_auc_seeds_42_46     2.000000       0.1875            median_diff=-0.005349, n_pairs=5           1.0    0.266447
          gat_det_v3 vs gcn_det_v3     wilcoxon_f1_seeds_42_46     5.000000       0.6250            median_diff=-0.049909, n_pairs=5           1.0    0.675000
          gat_det_v3 vs gcn_det_v3              mcnemar_seed42 13940.816339       0.0000  n01=14836, n10=306, method=chi2_continuity           0.0    0.000000
